// Phase 9.2 StereoDepthAdapter focused test：真实 SGBM 计算、入口拒绝矩阵、
// 单槽覆盖和完整 DepthFrame lineage。无需外部数据集。

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

#include <opencv2/core.hpp>

#include "ace_unav/sensor/stereo_depth_adapter.hpp"
#include "uav_nav/framework/application/uav_application.hpp"

namespace {

std::atomic<int> failures{0};

#define CHECK(condition, message)                                                                  \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::cout << "FAIL: " << (message) << '\n';                                            \
            ++failures;                                                                            \
        }                                                                                          \
    } while (false)

ace_unav::sensor::ImmutableImage immutable_image(const cv::Mat &image) {

    auto pixels = std::make_shared<std::vector<std::uint8_t>>(static_cast<std::size_t>(image.rows) *
                                                              static_cast<std::size_t>(image.cols));
    for (int row = 0; row < image.rows; ++row) {
        std::copy_n(image.ptr<std::uint8_t>(row), image.cols,
                    pixels->data() + static_cast<std::size_t>(row) * image.cols);
    }
    ace_unav::sensor::ImmutableImage result;
    result.width = static_cast<std::uint32_t>(image.cols);
    result.height = static_cast<std::uint32_t>(image.rows);
    result.row_stride = static_cast<std::size_t>(image.cols);
    result.pixels = std::move(pixels);
    return result;
}

unav_vio::data::CalibrationSnapshot calibration() {

    unav_vio::data::CalibrationSnapshot result;
    result.version = 7;
    result.camera0.frame = unav_vio::data::FrameId::Camera0;
    result.camera1.frame = unav_vio::data::FrameId::Camera1;
    result.camera0.image_width = result.camera1.image_width = 320;
    result.camera0.image_height = result.camera1.image_height = 240;
    result.camera0.fx = result.camera1.fx = 200.0;
    result.camera0.fy = result.camera1.fy = 200.0;
    result.camera0.cx = result.camera1.cx = 160.0;
    result.camera0.cy = result.camera1.cy = 120.0;
    result.p_BC1 = Eigen::Vector3d{0.10, 0.0, 0.0};
    result.imu_noise.sigma_a = 0.01;
    result.imu_noise.sigma_g = 0.001;
    result.imu_noise.sigma_ba = 0.0001;
    result.imu_noise.sigma_bg = 0.00001;
    result.imu_noise.g = 9.81;
    return result;
}

ace_unav::sensor::StereoImagePair pair_from(const cv::Mat &left, const cv::Mat &right,
                                            std::uint64_t sequence, uav_nav::TimePoint stamp) {

    ace_unav::sensor::StereoImagePair pair;
    pair.frame_sequence = sequence;
    pair.camera0_image_sequence = sequence + 100;
    pair.camera1_image_sequence = sequence + 200;
    pair.camera0_exposure_time = stamp;
    pair.camera1_exposure_time = stamp;
    pair.calibration_version = 7;
    pair.camera0 = immutable_image(left);
    pair.camera1 = immutable_image(right);
    return pair;
}

} // namespace

int main() {

    constexpr int kWidth = 320;
    constexpr int kHeight = 240;
    constexpr int kDisparity = 8;
    cv::Mat left(kHeight, kWidth, CV_8UC1);
    cv::RNG random{0x9A21D00D};
    random.fill(left, cv::RNG::UNIFORM, 0, 256);
    cv::Mat right = cv::Mat::zeros(kHeight, kWidth, CV_8UC1);
    left(cv::Rect{kDisparity, 0, kWidth - kDisparity, kHeight})
        .copyTo(right(cv::Rect{0, 0, kWidth - kDisparity, kHeight}));

    uav_nav::MockClock clock{uav_nav::TimePoint::from_nanoseconds(1'000'000'000)};
    uav_nav::framework::UavApplication application{clock};
    std::vector<ace_unav::navigation::DepthFrame> outputs;
    std::atomic<bool> trigger_enabled{true};
    const auto trigger = [&application, &trigger_enabled](uav_nav::TaskId task_id) {
        if (!trigger_enabled.load()) {
            return false;
        }
        return application.trigger(task_id);
    };
    const auto consumer = [&outputs](ace_unav::navigation::DepthFrame frame) {
        outputs.push_back(std::move(frame));
        return true;
    };
    ace_unav::sensor::StereoDepthAdapterConfig config;
    config.minimum_depth_m = 0.5;
    config.maximum_depth_m = 5.0;
    config.number_of_disparities = 64;
    config.sample_step = 4;
    auto &adapter = application.add<ace_unav::sensor::StereoDepthAdapter>(
        ace_unav::navigation::kModuleStereoDepthAdapter, clock, calibration(), config, trigger,
        consumer);
    CHECK(application.start(), "application starts");

    const auto wait = [&]() {
        return application.scheduler()
            .notify_clock_changed_and_wait(std::chrono::milliseconds{2000})
            .completed();
    };

    // 已知 8 px 视差、fx=200、baseline=0.1，应得到约 2.5 m。
    auto valid = pair_from(left, right, 1, clock.now());
    const auto accepted = adapter.submit(valid);
    CHECK(accepted.accepted() && accepted.task_scheduled, "valid pair accepted and scheduled");
    CHECK(wait(), "valid pair drained");
    CHECK(outputs.size() == 1, "one complete frame produced");
    if (!outputs.empty()) {
        CHECK(outputs.front().frame_sequence == 1 && outputs.front().calibration_version == 7,
              "lineage preserved");
        CHECK(outputs.front().sampled_pixels > 0 && outputs.front().matched_pixels > 0 &&
                  outputs.front().valid_returns > 0,
              "matching statistics populated");
        std::vector<float> depths;
        depths.reserve(outputs.front().hit_points_c0.size());
        for (const auto &point : outputs.front().hit_points_c0) {
            depths.push_back(point.z());
        }
        std::nth_element(depths.begin(), depths.begin() + depths.size() / 2, depths.end());
        const float median_depth = depths[depths.size() / 2];
        CHECK(std::abs(median_depth - 2.5F) < 0.30F, "known disparity reconstructs expected depth");
    }

    // 外部入口拒绝矩阵：每项都整对拒绝，不调度任务、不产生输出。
    auto missing = pair_from(left, right, 2, clock.now());
    missing.camera1.pixels.reset();
    CHECK(adapter.submit(std::move(missing)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::MissingImage,
          "missing right image rejected");

    auto layout = pair_from(left, right, 3, clock.now());
    layout.camera0.row_stride = 1;
    CHECK(adapter.submit(std::move(layout)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::InvalidImageLayout,
          "bad row stride rejected");

    auto mismatch = pair_from(left, right, 4, clock.now());
    mismatch.camera1.width -= 1;
    CHECK(adapter.submit(std::move(mismatch)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::ImageMismatch,
          "dimension mismatch rejected");

    auto unsynchronized = pair_from(left, right, 5, clock.now());
    unsynchronized.camera1_exposure_time += uav_nav::Duration::from_nanoseconds(1);
    CHECK(adapter.submit(std::move(unsynchronized)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::NotSynchronized,
          "non-identical exposure times rejected");

    auto lineage = pair_from(left, right, 6, clock.now());
    lineage.camera0_image_sequence = 0;
    CHECK(adapter.submit(std::move(lineage)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::InvalidLineage,
          "zero image sequence rejected");

    auto future = pair_from(left, right, 7, clock.now() + uav_nav::Duration::from_nanoseconds(1));
    CHECK(adapter.submit(std::move(future)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::InvalidTime,
          "future exposure rejected");

    auto wrong_calibration = pair_from(left, right, 8, clock.now());
    wrong_calibration.calibration_version = 8;
    CHECK(adapter.submit(std::move(wrong_calibration)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::CalibrationMismatch,
          "calibration mismatch rejected");

    auto regression = pair_from(left, right, 1, clock.now());
    CHECK(adapter.submit(std::move(regression)).status ==
              ace_unav::sensor::StereoDepthSubmitStatus::SequenceRegression,
          "accepted lineage cannot regress");

    CHECK(wait(), "rejection matrix drained");
    CHECK(outputs.size() == 1, "rejected pairs produce no depth frame");

    // 调度器暂不接收唤醒时，pending 仍保持单槽最新胜；恢复调度后只能看到
    // 最后一幅完整图像对，不得发布被覆盖的旧帧或左右半帧。
    trigger_enabled.store(false);
    const auto queued9 = adapter.submit(pair_from(left, right, 9, clock.now()));
    const auto queued10 = adapter.submit(pair_from(left, right, 10, clock.now()));
    CHECK(queued9.accepted() && !queued9.task_scheduled && queued10.accepted() &&
              !queued10.task_scheduled,
          "pairs remain accepted while wake delivery is unavailable");
    trigger_enabled.store(true);
    const auto queued11 = adapter.submit(pair_from(left, right, 11, clock.now()));
    CHECK(queued11.accepted() && queued11.task_scheduled,
          "latest pair schedules after wake delivery recovers");
    CHECK(wait(), "latest-wins pair drained");
    CHECK(outputs.size() == 2 && outputs.back().frame_sequence == 11,
          "single pending slot publishes only the newest complete pair");

    const auto stats = adapter.stats();
    CHECK(stats.submitted_pairs == 12 && stats.accepted_pairs == 4 && stats.rejected_pairs == 8 &&
              stats.overwritten_pairs == 2 && stats.trigger_failures == 2 &&
              stats.produced_frames == 2 && stats.processing_failures == 0,
          "adapter stats account for all accepted/rejected inputs");

    application.stop();
    if (failures.load() != 0) {
        std::cout << "stereo_depth_adapter_test: failures=" << failures.load() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "stereo_depth_adapter_test: ok\n";
    return EXIT_SUCCESS;
}
