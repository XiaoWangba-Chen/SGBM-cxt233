#include "ace_unav/sensor/stereo_depth_adapter.hpp"
#include "custom_sgbm.hpp"
#include "dual_options.hpp"
#include "custom_sgbm_options.hpp"
#include "fixed_worker.hpp"
#include "single_frame_pipeline.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include <Eigen/Core>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "ace_unav/diagnostics/trace.hpp"

namespace ace_unav::sensor {
namespace {

[[nodiscard]] bool valid_image_layout(const ImmutableImage &image) noexcept {

    if (image.width == 0 || image.height == 0 || image.row_stride < image.width ||
        image.encoding != ImageEncoding::Gray8 || image.pixels == nullptr) {

        return false;
    }
    // width/height/stride 属外部设备输入；用除法界避免乘法溢出，并允许行尾
    // padding。
    return image.row_stride <= image.pixels->size() / image.height;
}

[[nodiscard]] cv::Mat camera_matrix(const unav_vio::data::CameraCalibration &camera) {

    return (cv::Mat_<double>(3, 3) << camera.fx, 0.0, camera.cx, 0.0, camera.fy, camera.cy, 0.0,
            0.0, 1.0);
}

[[nodiscard]] cv::Mat distortion(const unav_vio::data::CameraCalibration &camera) {

    return (cv::Mat_<double>(1, 4) << camera.distortion[0], camera.distortion[1],
            camera.distortion[2], camera.distortion[3]);
}

[[nodiscard]] cv::Mat eigen_rotation(const Eigen::Matrix3d &rotation) {

    cv::Mat result(3, 3, CV_64F);
    for (int row = 0; row < 3; ++row) {

        for (int column = 0; column < 3; ++column) {

            result.at<double>(row, column) = rotation(row, column);
        }
    }
    return result;
}

[[nodiscard]] cv::Mat eigen_translation(const Eigen::Vector3d &translation) {

    return (cv::Mat_<double>(3, 1) << translation.x(), translation.y(), translation.z());
}

void trace_rejection(StereoDepthSubmitStatus status, std::uint64_t sequence) {
    std::ostringstream line;
    line << "stereo_depth_trace result=rejected reason=" << stereo_depth_submit_status_name(status)
         << " seq=" << sequence << '\n';
    diagnostics::trace_line(line.str());
}

} // namespace

struct StereoDepthAdapter::Implementation {
        cv::Mat map0_x;
        cv::Mat map0_y;
        cv::Mat map1_x;
        cv::Mat map1_y;
        cv::Mat rectification0;
        cv::Rect valid_roi;
        cv::Ptr<cv::StereoSGBM> matcher;
        cv::Ptr<cv::StereoSGBM> right_matcher;
        std::unique_ptr<CustomSgbm> custom_left, custom_right;
        std::unique_ptr<CustomSgbm> shared_opencl;
        SgmFeatures custom_features_left, custom_features_right;
        double rectified_fx{0.0};
        double rectified_fy{0.0};
        double rectified_cx{0.0};
        double rectified_cy{0.0};
        double baseline_m{0.0};
        bool configured{false};
        struct MatchedSample { int u; int v; double disparity; };
        std::vector<MatchedSample> matched_samples;
        StereoDepthProfile profile;
        std::unique_ptr<FixedWorker> right_worker, left_worker;
        bool overlap{false}, speckle_opt{false};
        detail::SpeckleWorkspace post_workspace;
        std::unique_ptr<detail::SpeckleWorkspace> right_workspace;
        std::unique_ptr<FixedWorker> post_worker; // Destroy/join before workspace.

};

#ifndef SGBM_V14_SHARE_WORKSPACE
#define SGBM_V14_SHARE_WORKSPACE 0
#endif

StereoDepthAdapter::StereoDepthAdapter(uav_nav::ModuleId id, uav_nav::Clock &clock,
                                       unav_vio::data::CalibrationSnapshot calibration,
                                       StereoDepthAdapterConfig config, Trigger trigger,
                                       Consumer consumer)
    : uav_nav::framework::Component(id, "StereoDepthAdapter"), clock_(clock),
      calibration_(std::move(calibration)), config_(config), trigger_(std::move(trigger)),
      consumer_(std::move(consumer)), implementation_(std::make_unique<Implementation>()) {}

StereoDepthAdapter::~StereoDepthAdapter() = default;

uav_nav::framework::ComponentDescriptor StereoDepthAdapter::describe() const {

    uav_nav::framework::ComponentDescriptor descriptor;
    descriptor.name = std::string{name()};
    uav_nav::framework::TaskDescriptor task;
    task.id = kTaskId;
    task.name = "stereo_depth_adapter";
    task.trigger = uav_nav::TriggerType::Manual;
    task.priority = uav_nav::PriorityClass::Background;
    descriptor.tasks.push_back(std::move(task));
    return descriptor;
}

bool StereoDepthAdapter::configure(uav_nav::framework::ComponentContext &context) {

    const auto calibration_validation = unav_vio::data::validate_calibration(calibration_);
    const std::uint64_t image_pixels =
        static_cast<std::uint64_t>(calibration_.camera0.image_width) *
        calibration_.camera0.image_height;
    const bool valid_config =
        (config_.backend == StereoDepthBackend::OpenCvSgbm ||
         config_.backend == StereoDepthBackend::CustomSgbm) &&
        (config_.backend != StereoDepthBackend::CustomSgbm ||
         ((config_.custom_paths == 3 || config_.custom_paths == 5) &&
          image_pixels <= static_cast<std::uint64_t>(std::numeric_limits<int>::max()) &&
          config_.number_of_disparities > 0 && config_.number_of_disparities <= 256 &&
          config_.block_size <= 15 && config_.minimum_disparity >= 0 &&
          config_.minimum_disparity <= 256 - config_.number_of_disparities &&
          calibration_.camera0.image_width >
              static_cast<std::uint32_t>(config_.minimum_disparity +
                                         config_.number_of_disparities) &&
          config_.uniqueness_ratio <= 100 && config_.speckle_range <= 256 &&
          (!config_.custom_neon || CustomSgbm::neon_available()))) &&
        config_.custom_parallel >= 0 && config_.custom_parallel <= 2 &&
        (!config_.opencv_parallel || (config_.backend == StereoDepthBackend::OpenCvSgbm &&
          config_.custom_parallel == 1)) &&
        config_.custom_split >= 0 && config_.custom_split <= 2 &&
        (!config_.custom_split || (config_.backend == StereoDepthBackend::CustomSgbm &&
          config_.custom_kernel == 7 && config_.custom_parallel == 1 && config_.custom_paths == 3)) &&
        calibration_validation.ok() &&
        calibration_.version <= std::numeric_limits<std::uint32_t>::max() &&
        calibration_.camera0.image_width <=
            static_cast<std::uint32_t>(std::numeric_limits<int>::max()) &&
        calibration_.camera0.image_height <=
            static_cast<std::uint32_t>(std::numeric_limits<int>::max()) &&
        calibration_.camera1.image_width <=
            static_cast<std::uint32_t>(std::numeric_limits<int>::max()) &&
        calibration_.camera1.image_height <=
            static_cast<std::uint32_t>(std::numeric_limits<int>::max()) &&
        image_pixels <= std::numeric_limits<std::uint32_t>::max() &&
        std::isfinite(config_.minimum_depth_m) && std::isfinite(config_.maximum_depth_m) &&
        config_.minimum_depth_m > 0.0 && config_.maximum_depth_m > config_.minimum_depth_m &&
        config_.minimum_disparity >= 0 && config_.number_of_disparities > 0 &&
        config_.minimum_disparity <= std::numeric_limits<int>::max() / 16 &&
        config_.number_of_disparities <=
            std::numeric_limits<int>::max() - config_.minimum_disparity &&
        config_.number_of_disparities % 16 == 0 && config_.block_size >= 3 &&
        config_.block_size <= std::numeric_limits<int>::max() / config_.block_size / 32 &&
        config_.block_size % 2 == 1 && config_.uniqueness_ratio >= 0 &&
        config_.speckle_window_size >= 0 && config_.speckle_range >= 0 &&
        std::isfinite(config_.left_right_max_difference_px) &&
        config_.left_right_max_difference_px >= 0.0 && config_.sample_step > 0 && trigger_ &&
        consumer_;
    if (!valid_config) {

        diagnostics::error_line("stereo_depth_trace result=invalid_config calibration_error=" +
                                std::to_string(static_cast<int>(calibration_validation.error)) +
                                "\n");
        return false;
    }

    try {
        const auto &camera0 = calibration_.camera0;
        const auto &camera1 = calibration_.camera1;
        const cv::Size image_size{static_cast<int>(camera0.image_width),
                                  static_cast<int>(camera0.image_height)};
        const cv::Mat k0 = camera_matrix(camera0);
        const cv::Mat k1 = camera_matrix(camera1);
        const cv::Mat d0 = distortion(camera0);
        const cv::Mat d1 = distortion(camera1);

        // T_C1_C0 = inverse(T_B_C1) * T_B_C0；OpenCV stereoRectify 的 R/T
        // 正是把 C0 中点变换到 C1。
        const Eigen::Matrix3d r_c1_c0 = calibration_.R_BC1.transpose() * calibration_.R_BC0;
        const Eigen::Vector3d p_c1_c0 =
            calibration_.R_BC1.transpose() * (calibration_.p_BC0 - calibration_.p_BC1);
        cv::Mat rectification1;
        cv::Mat projection0;
        cv::Mat projection1;
        cv::Mat reprojection;
        cv::Rect roi0;
        cv::Rect roi1;
        cv::stereoRectify(k0, d0, k1, d1, image_size, eigen_rotation(r_c1_c0),
                          eigen_translation(p_c1_c0), implementation_->rectification0,
                          rectification1, projection0, projection1, reprojection,
                          cv::CALIB_ZERO_DISPARITY, 0.0, image_size, &roi0, &roi1);
        implementation_->valid_roi = roi0 & roi1;
        if (implementation_->valid_roi.empty()) {

            diagnostics::error_line(
                "stereo_depth_trace result=invalid_rectification reason=empty_roi\n");
            return false;
        }
        cv::initUndistortRectifyMap(k0, d0, implementation_->rectification0, projection0,
                                    image_size, CV_32FC1, implementation_->map0_x,
                                    implementation_->map0_y);
        cv::initUndistortRectifyMap(k1, d1, rectification1, projection1, image_size, CV_32FC1,
                                    implementation_->map1_x, implementation_->map1_y);
        implementation_->rectified_fx = projection0.at<double>(0, 0);
        implementation_->rectified_fy = projection0.at<double>(1, 1);
        implementation_->rectified_cx = projection0.at<double>(0, 2);
        implementation_->rectified_cy = projection0.at<double>(1, 2);
        implementation_->baseline_m =
            std::abs(projection1.at<double>(0, 3) / projection1.at<double>(0, 0));
        if (!(implementation_->rectified_fx > 0.0) || !(implementation_->rectified_fy > 0.0) ||
            !(implementation_->baseline_m > 0.0) || !std::isfinite(implementation_->baseline_m)) {

            diagnostics::error_line(
                "stereo_depth_trace result=invalid_rectification reason=projection\n");
            return false;
        }

        if (config_.backend == StereoDepthBackend::OpenCvSgbm) {
            implementation_->matcher = cv::StereoSGBM::create(
                config_.minimum_disparity, config_.number_of_disparities, config_.block_size,
                8 * config_.block_size * config_.block_size,
                32 * config_.block_size * config_.block_size, 1, 63, config_.uniqueness_ratio,
                config_.speckle_window_size, config_.speckle_range, cv::StereoSGBM::MODE_SGBM_3WAY);
            // 反向匹配的视差为 x_C1 - x_C0 = -d；显式 LR 一致性用于拒绝遮挡、
            // 重复纹理与无纹理区的单向伪匹配。OpenCV 的 disp12MaxDiff 并不暴露
            // 反向结果，不能作为本阶段可审计的匹配计数。
            const int right_minimum_disparity =
                -config_.minimum_disparity - config_.number_of_disparities;
            implementation_->right_matcher = cv::StereoSGBM::create(
                right_minimum_disparity, config_.number_of_disparities, config_.block_size,
                8 * config_.block_size * config_.block_size,
                32 * config_.block_size * config_.block_size, 1, 63, config_.uniqueness_ratio,
                config_.speckle_window_size, config_.speckle_range, cv::StereoSGBM::MODE_SGBM_3WAY);
        } else {
            CustomSgbmConfig custom;
            custom.minimum_disparity = config_.minimum_disparity;
            custom.disparities = config_.number_of_disparities;
            custom.block_size = config_.block_size;
            custom.p1 = 8 * custom.block_size * custom.block_size;
            custom.p2 = 32 * custom.block_size * custom.block_size;
            custom.uniqueness = config_.uniqueness_ratio;
            custom.speckle_size = config_.speckle_window_size;
            custom.speckle_range = config_.speckle_range;
            custom.paths = config_.custom_paths;
            custom.kernel = config_.custom_kernel==1 ? SgmKernel::Avx2 : config_.custom_kernel==2 ? SgmKernel::OpenClBt : config_.custom_kernel==3 ? SgmKernel::OpenClBlock : config_.custom_kernel==4 ? SgmKernel::OpenClSgm : config_.custom_kernel==7 ? SgmKernel::OpenClSgmStreaming : config_.custom_kernel==6 ? SgmKernel::OpenClSgmWtaGpuFeatures : config_.custom_kernel==5 ? SgmKernel::OpenClSgmWta : config_.custom_neon ? SgmKernel::Neon : SgmKernel::Scalar;
            if (!config_.custom_split && config_.custom_kernel >= 4 && config_.custom_parallel)
                throw std::invalid_argument("V1.4 OpenCL workspace requires serial left/right execution");
            const char* overlap_env=std::getenv("V24_CPU_GPU_OVERLAP");
            implementation_->overlap=overlap_env && std::string(overlap_env)=="1";
            implementation_->speckle_opt=detail::speckle_optimized();
            if(implementation_->overlap && (!SGM_V14_SHARE_WORKSPACE || config_.custom_kernel!=7 || config_.custom_parallel!=0))
                throw std::invalid_argument("V24 overlap requires shared serial GPU streaming backend");
            if(DualOptions{}.paired() && !implementation_->overlap)
                throw std::invalid_argument("pair requires V24_CPU_GPU_OVERLAP=1");
            if (config_.custom_split && (implementation_->overlap || DualOptions{}.paired() || DualOptions{}.v2))
                throw std::invalid_argument("split requires independent single-direction GPU matching");
            custom.defer_speckle=implementation_->overlap || config_.custom_split;
            if(implementation_->overlap) implementation_->post_worker=std::make_unique<FixedWorker>();
            custom.share_opencl_workspace=SGM_V14_SHARE_WORKSPACE!=0;
            custom.streaming_tile=config_.custom_stream_tile;
            custom.streaming_ring=config_.custom_stream_ring;
            custom.profile_cpu_stages=config_.profile_stages;
            custom.cl_sgm_wg=config_.cl_sgm_wg;custom.cl_sgm_tile=config_.cl_sgm_tile;custom.cl_wta_layout=config_.cl_wta_layout;custom.cl_tile=config_.cl_tile;custom.cl_layout=config_.cl_layout;custom.cl_work_group=config_.cl_work_group;custom.cl_prefetch=config_.cl_prefetch;custom.cl_compact=config_.cl_compact;
            if (!config_.custom_split) std::cerr<<"actual_custom_kernel="<<int(custom.kernel)<<" avx2_cpu="<<(custom.kernel==SgmKernel::Avx2)<<"\n";
            if (config_.custom_split) {
                auto left = custom, right = custom;
                right.minimum_disparity = -config_.minimum_disparity - config_.number_of_disparities;
                auto cpu = config_.custom_neon ? SgmKernel::Neon : SgmKernel::Avx2;
                (config_.custom_split == 1 ? right : left).kernel = cpu;
                left.share_opencl_workspace = right.share_opencl_workspace = false;
                implementation_->custom_left = std::make_unique<CustomSgbm>(left);
                implementation_->custom_right = std::make_unique<CustomSgbm>(right);
                implementation_->right_workspace = std::make_unique<detail::SpeckleWorkspace>();
                std::cerr << "split_dispatch left_kernel=" << int(left.kernel)
                          << " right_kernel=" << int(right.kernel) << " separate_workspaces=1\n";
            } else if(SGM_V14_SHARE_WORKSPACE && (!config_.custom_parallel || config_.custom_kernel >= 2)){implementation_->shared_opencl=std::make_unique<CustomSgbm>(custom);implementation_->custom_left.reset();implementation_->custom_right.reset();}
            else {implementation_->custom_left = std::make_unique<CustomSgbm>(custom);custom.minimum_disparity = -config_.minimum_disparity - config_.number_of_disparities;implementation_->custom_right = std::make_unique<CustomSgbm>(custom);}
        }

        if ((config_.backend == StereoDepthBackend::CustomSgbm && config_.custom_parallel) ||
            config_.opencv_parallel) {
            implementation_->right_worker = std::make_unique<FixedWorker>();
            if (config_.custom_parallel == 2)
                implementation_->left_worker = std::make_unique<FixedWorker>();
        }
        std::cerr << "geometry fx=" << implementation_->rectified_fx
                  << " baseline_m=" << implementation_->baseline_m
                  << " search_near_m=" << implementation_->rectified_fx*implementation_->baseline_m/
                         (config_.minimum_disparity+config_.number_of_disparities-1)
                  << " ROI=" << implementation_->valid_roi << '\n';
        std::cerr<<"v24_active_config overlap="<<implementation_->overlap
                 <<" speckle_opt="<<detail::speckle_optimized()<<" shared="<<bool(implementation_->shared_opencl)<<'\n';
        implementation_->configured = true;
    } catch (const cv::Exception &error) {
        diagnostics::error_line(std::string{"stereo_depth_trace result=opencv_config_failure "
                                            "detail="} +
                                error.what() + "\n");
        return false;
    } catch (const std::exception &error) {
        diagnostics::error_line(
            std::string{"stereo_depth_trace result=custom_config_failure detail="} + error.what() +
            "\n");
        return false;
    }
    return context.validate();
}

bool StereoDepthAdapter::register_tasks(uav_nav::framework::TaskRegistrar &registrar) {

    const auto registered =
        registrar.manual(kTaskId, "stereo_depth_adapter", uav_nav::PriorityClass::Background,
                         [this](const uav_nav::TaskContext &) { process_pending(); });
    return registered && registrar.finalize();
}

StereoDepthSubmitStatus StereoDepthAdapter::validate_pair(const StereoImagePair &pair) const {

    if (pair.camera0.pixels == nullptr || pair.camera1.pixels == nullptr ||
        pair.camera0.pixels->empty() || pair.camera1.pixels->empty()) {

        return StereoDepthSubmitStatus::MissingImage;
    }
    if (!valid_image_layout(pair.camera0) || !valid_image_layout(pair.camera1)) {

        return StereoDepthSubmitStatus::InvalidImageLayout;
    }
    if (pair.camera0.width != pair.camera1.width || pair.camera0.height != pair.camera1.height ||
        pair.camera0.encoding != pair.camera1.encoding ||
        pair.camera0.width != calibration_.camera0.image_width ||
        pair.camera0.height != calibration_.camera0.image_height ||
        pair.camera1.width != calibration_.camera1.image_width ||
        pair.camera1.height != calibration_.camera1.image_height) {

        return StereoDepthSubmitStatus::ImageMismatch;
    }
    if (pair.camera0_exposure_time != pair.camera1_exposure_time) {

        return StereoDepthSubmitStatus::NotSynchronized;
    }
    if (pair.frame_sequence == 0 || pair.camera0_image_sequence == 0 ||
        pair.camera1_image_sequence == 0) {

        return StereoDepthSubmitStatus::InvalidLineage;
    }
    if (pair.camera0_exposure_time.ns < 0 || pair.camera0_exposure_time > clock_.now()) {

        return StereoDepthSubmitStatus::InvalidTime;
    }
    if (pair.calibration_version != calibration_.version) {

        return StereoDepthSubmitStatus::CalibrationMismatch;
    }
    return StereoDepthSubmitStatus::Accepted;
}

StereoDepthSubmitResult StereoDepthAdapter::submit(StereoImagePair pair) {

    assert(implementation_->configured && "submit requires a configured StereoDepthAdapter");
    submitted_pairs_.fetch_add(1, std::memory_order_relaxed);
    const StereoDepthSubmitStatus validation = validate_pair(pair);
    if (validation != StereoDepthSubmitStatus::Accepted) {

        rejected_pairs_.fetch_add(1, std::memory_order_relaxed);
        trace_rejection(validation, pair.frame_sequence);
        return {validation, false};
    }

    bool overwritten = false;
    {
        std::lock_guard<std::mutex> lock{mutex_};
        if (pair.frame_sequence <= last_frame_sequence_ ||
            pair.camera0_image_sequence <= last_camera0_sequence_ ||
            pair.camera1_image_sequence <= last_camera1_sequence_) {

            rejected_pairs_.fetch_add(1, std::memory_order_relaxed);
            trace_rejection(StereoDepthSubmitStatus::SequenceRegression, pair.frame_sequence);
            return {StereoDepthSubmitStatus::SequenceRegression, false};
        }
        last_frame_sequence_ = pair.frame_sequence;
        last_camera0_sequence_ = pair.camera0_image_sequence;
        last_camera1_sequence_ = pair.camera1_image_sequence;
        overwritten = pending_.has_value();
        pending_.emplace(std::move(pair));
    }
    accepted_pairs_.fetch_add(1, std::memory_order_relaxed);
    if (overwritten) {

        overwritten_pairs_.fetch_add(1, std::memory_order_relaxed);
    }
    const bool scheduled = trigger_(kTaskId);
    if (!scheduled) {

        trigger_failures_.fetch_add(1, std::memory_order_relaxed);
        diagnostics::trace_line("stereo_depth_trace result=trigger_failed\n");
    }
    return {StereoDepthSubmitStatus::Accepted, scheduled};
}

/**
 * @brief 处理待处理的 StereoImagePair
 * @note 处理待处理的 StereoImagePair，并生成 DepthFrame
 */
void StereoDepthAdapter::process_pending() {

    std::optional<StereoImagePair> pair;
    {
        std::lock_guard<std::mutex> lock{mutex_};
        if (!pending_.has_value()) {

            return;
        }
        // 获取待处理的 StereoImagePair
        pair = std::move(*pending_);
        pending_.reset();
    }
    assert(pair.has_value());

    // 生成 DepthFrame
    navigation::DepthFrame frame;
    frame.frame_sequence = pair->frame_sequence;
    frame.stamp = pair->camera0_exposure_time;
    frame.calibration_version = static_cast<std::uint32_t>(pair->calibration_version);
    frame.source = navigation::DepthSource::StereoDepth;

    implementation_->profile = {};
    auto &profile = implementation_->profile;
    using ProfileClock = std::chrono::steady_clock;
    auto ms = [](ProfileClock::time_point t) {
        return std::chrono::duration<double, std::milli>(ProfileClock::now()-t).count();
    };
    const auto started = ProfileClock::now();
    try {
        // OpenCV InputArray API 非 const-correct；remap/compute 只读源图。所有权由
        // pair 在整个任务期间持有，输出写入独立 Mat，不会修改共享缓冲。
        const cv::Mat camera0(
            static_cast<int>(pair->camera0.height), static_cast<int>(pair->camera0.width), CV_8UC1,
            const_cast<std::uint8_t *>(pair->camera0.pixels->data()), pair->camera0.row_stride);
        const cv::Mat camera1(
            static_cast<int>(pair->camera1.height), static_cast<int>(pair->camera1.width), CV_8UC1,
            const_cast<std::uint8_t *>(pair->camera1.pixels->data()), pair->camera1.row_stride);
        // 用标定（内参K，畸变D，左右外参）算出一套 rectification（矫正矩阵R），再对每张图remap
        cv::Mat rectified0;
        cv::Mat rectified1;
        cv::remap(camera0, rectified0, implementation_->map0_x, implementation_->map0_y,
                  cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        cv::remap(camera1, rectified1, implementation_->map1_x, implementation_->map1_y,
                  cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        // 计算视差
        // 视差是左右相机图像中对应点的像素坐标之差
        cv::Mat disparity_fixed;
        cv::Mat right_disparity_fixed;
        profile.remap_ms = ms(started);
        const auto pair_start = ProfileClock::now();
        if (config_.backend == StereoDepthBackend::OpenCvSgbm) {
            ProfileClock::time_point left_begin, left_end, right_begin, right_end;
            auto left = [&] {
                left_begin = ProfileClock::now();
                implementation_->matcher->compute(rectified0, rectified1, disparity_fixed);
                left_end = ProfileClock::now();
                profile.left_ms = ms(left_begin);
            };
            auto right = [&] {
                right_begin = ProfileClock::now();
                implementation_->right_matcher->compute(rectified1, rectified0, right_disparity_fixed);
                right_end = ProfileClock::now();
                profile.right_ms = ms(right_begin);
            };
            run_pair(implementation_->right_worker.get(), nullptr, left, right);
            if (config_.opencv_parallel)
                profile.match_overlap_ms = std::max(0., std::chrono::duration<double, std::milli>(
                    std::min(left_end, right_end) - std::max(left_begin, right_begin)).count());
        } else if (config_.custom_split) {
            // Each matcher owns its state. The scheduler thread submits OpenCL work,
            // while the persistent CPU worker computes the opposite disparity.
            ProfileClock::time_point left_begin, left_end, right_begin, right_end;
            auto left = [&] {
                left_begin = ProfileClock::now();
                implementation_->custom_left->compute(rectified0, rectified1, disparity_fixed, &profile.left);
                left_end = ProfileClock::now();
                profile.left_ms = ms(left_begin);
            };
            auto right = [&] {
                right_begin = ProfileClock::now();
                implementation_->custom_right->compute(rectified1, rectified0, right_disparity_fixed, &profile.right);
                right_end = ProfileClock::now();
                profile.right_ms = ms(right_begin);
            };
            if (config_.custom_split == 1)
                run_pair(implementation_->right_worker.get(), nullptr, left, right);
            else
                run_pair(implementation_->right_worker.get(), nullptr, right, left);
            const auto match_end = ProfileClock::now();
            profile.match_overlap_ms = std::max(0., std::chrono::duration<double, std::milli>(
                std::min(left_end, right_end) - std::max(left_begin, right_begin)).count());
            const auto gpu_end = config_.custom_split == 1 ? left_end : right_end;
            profile.worker_wait_ms = std::chrono::duration<double, std::milli>(match_end - gpu_end).count();

            // Neither speckle pass starts until both raw Q4 maps are ready.
            const auto post_begin = ProfileClock::now();
            auto post = [&](cv::Mat& disparity, int min_d, SgmTiming& timing,
                            detail::SpeckleWorkspace& workspace) {
                const auto begin = ProfileClock::now();
                workspace.prepare(disparity.total(), implementation_->speckle_opt);
                workspace.apply(disparity, short((min_d - 1) * 16),
                                config_.speckle_window_size, config_.speckle_range,
                                implementation_->speckle_opt);
                timing.speckle_ms = ms(begin);
            };
            run_pair(implementation_->right_worker.get(), nullptr,
                [&] { post(disparity_fixed, config_.minimum_disparity, profile.left,
                           implementation_->post_workspace); },
                [&] { post(right_disparity_fixed, -config_.minimum_disparity-config_.number_of_disparities,
                           profile.right, *implementation_->right_workspace); });
            profile.post_tail_ms = ms(post_begin);
            profile.speckle_workspace_bytes = implementation_->post_workspace.bytes() +
                                               implementation_->right_workspace->bytes();
        } else {
            if ((SGM_OPT_SHARED_FEATURES || implementation_->shared_opencl) && config_.custom_kernel != 6 && config_.custom_kernel != 7) {
                implementation_->custom_features_left.prepare(rectified0, 63);
                implementation_->custom_features_right.prepare(rectified1, 63);
            }
            ProfileClock::time_point left_begin, left_end, right_begin, right_end;
            auto left = [&] {
                const auto t = left_begin = ProfileClock::now();
                auto *timing = &profile.left;
                if(implementation_->shared_opencl){implementation_->shared_opencl->mutable_config_for_experiment().minimum_disparity=config_.minimum_disparity;implementation_->shared_opencl->mutable_config_for_experiment().gpu_feature_frame_token=pair->frame_sequence;if(config_.custom_kernel>=6){SgmDebug d;implementation_->shared_opencl->compute(rectified0,rectified1,disparity_fixed,timing,std::getenv("SGBM_FEATURE_DEBUG")?&d:nullptr);}else implementation_->shared_opencl->compute_prepared(implementation_->custom_features_left,implementation_->custom_features_right,disparity_fixed,timing);}
                else
                if(config_.custom_kernel>=6){SgmDebug d;implementation_->custom_left->compute(rectified0,rectified1,disparity_fixed,timing,std::getenv("SGBM_FEATURE_DEBUG")?&d:nullptr);}
                else if (SGM_OPT_SHARED_FEATURES)
                    implementation_->custom_left->compute_prepared(
                        implementation_->custom_features_left, implementation_->custom_features_right,
                        disparity_fixed, timing);
                else implementation_->custom_left->compute(rectified0, rectified1, disparity_fixed, timing);
                left_end = ProfileClock::now();
                profile.left_ms = ms(t);
            };
            auto right = [&] {
                const auto t = right_begin = ProfileClock::now();
                auto *timing = &profile.right;
                if(implementation_->shared_opencl){implementation_->shared_opencl->mutable_config_for_experiment().minimum_disparity=-config_.minimum_disparity-config_.number_of_disparities;implementation_->shared_opencl->mutable_config_for_experiment().gpu_feature_frame_token=pair->frame_sequence;if(config_.custom_kernel>=6){SgmDebug d;implementation_->shared_opencl->compute(rectified1,rectified0,right_disparity_fixed,timing,std::getenv("SGBM_FEATURE_DEBUG")?&d:nullptr);}else implementation_->shared_opencl->compute_prepared(implementation_->custom_features_right,implementation_->custom_features_left,right_disparity_fixed,timing);}
                else
                if(config_.custom_kernel>=6){SgmDebug d;implementation_->custom_right->compute(rectified1,rectified0,right_disparity_fixed,timing,std::getenv("SGBM_FEATURE_DEBUG")?&d:nullptr);}
                else if (SGM_OPT_SHARED_FEATURES)
                    implementation_->custom_right->compute_prepared(
                        implementation_->custom_features_right, implementation_->custom_features_left,
                        right_disparity_fixed, timing);
                else implementation_->custom_right->compute(rectified1, rectified0, right_disparity_fixed, timing);
                right_end = ProfileClock::now();
                profile.right_ms = ms(t);
            };
            if(implementation_->overlap) {
                // Both GPU calls remain on this thread; read/wait completes before compute returns.
                const bool optimized=implementation_->speckle_opt;
                const int size=config_.speckle_window_size, range=config_.speckle_range;
                const int left_min=config_.minimum_disparity, right_min=-left_min-config_.number_of_disparities;
                const DualOptions options;
                auto& extra=implementation_->right_workspace;
                if(options.parallel_post && !optimized)
                    throw std::invalid_argument("A3 requires V24_SPECKLE_OPT=1");
                if(options.parallel_post && !extra)extra=std::make_unique<detail::SpeckleWorkspace>();
                if(!options.parallel_post)extra.reset();
                int left_calls=0,right_calls=0;
                auto post=[&](cv::Mat& disparity, int min_d, SgmTiming& timing) {
                    const auto begin=ProfileClock::now();
                    auto& workspace=(extra && min_d==right_min)?*extra:implementation_->post_workspace;
                    workspace.prepare(disparity.total(), optimized);
                    workspace.apply(disparity, short((min_d-1)*16), size, range, optimized);
                    timing.speckle_ms=ms(begin);
                };
                // Worker touches only the left Mat and its own post workspace; all are drained before scope exit.
                auto submit_left_post=[&] {
#ifdef SGBM_AI1_SAFETY_TEST
                    extern void ai1_before_left_post();
                    ai1_before_left_post();
#endif
                    ++left_calls;
                    auto owned=disparity_fixed;
                    post(owned,left_min,profile.left);
#ifdef SGBM_AI1_SAFETY_TEST
                    extern void ai1_after_left_post();
                    ai1_after_left_post();
#endif
                };
                auto right_post=[&] {
#ifdef SGBM_AI1_SAFETY_TEST
                    extern void ai1_before_right_post();
                    ai1_before_right_post();
#endif
                    ++right_calls;
                    post(right_disparity_fixed,right_min,profile.right);
                };
                PipelineTiming measured;
                if(options.paired()){
                    auto& matcher=*implementation_->shared_opencl;
                    auto& cfg=matcher.mutable_config_for_experiment();
                    cfg.minimum_disparity=left_min;
                    cfg.gpu_feature_frame_token=pair->frame_sequence;
                    PairOutput output{right_disparity_fixed,profile.right.gpu};
                    const auto start=ProfileClock::now();
                    output.overlap=[&](auto finish_right){
                        profile.left_ms=ms(start); // Includes all earlier right tiles.
                        auto last=[&]{
                            const auto begin=ProfileClock::now();
                            finish_right();
                            profile.right_ms=ms(begin);
                        };
                        measured=run_single_frame_pipeline(*implementation_->post_worker,[]{},last,submit_left_post,right_post,options.parallel_post);
                    };
                    matcher.compute_pair(rectified0,rectified1,disparity_fixed,profile.left.gpu,output);
                }else measured=run_single_frame_pipeline(*implementation_->post_worker,left,right,submit_left_post,right_post);
                if(left_calls!=1 || right_calls!=1)throw std::logic_error("invalid speckle call count");
                profile.post_overlap_ms=measured.post_overlap_ms;
                profile.post_tail_ms=measured.post_tail_ms;
                if(std::getenv("SGBM_CONFIG_TRACE"))
                    std::cerr<<"post A3_req="<<options.parallel_post<<" A3_eff="<<bool(extra)
                             <<" reason="<<(extra?"supported":"off")<<" left_calls="<<left_calls<<" right_calls="<<right_calls<<"\n";
                profile.worker_wait_ms=measured.worker_wait_ms;
                profile.host_overlap_ms=measured.host_overlap_ms;
                profile.speckle_workspace_bytes=implementation_->post_workspace.bytes()+(extra?extra->bytes():0);
            }
            else if(implementation_->shared_opencl){left();right();}

            else {
                run_pair(implementation_->right_worker.get(), implementation_->left_worker.get(), left, right);
                profile.match_overlap_ms = std::max(0., std::chrono::duration<double, std::milli>(
                    std::min(left_end, right_end) - std::max(left_begin, right_begin)).count());
            }
        }
        if(implementation_->shared_opencl) {
            profile.cpu_workspace_bytes=implementation_->shared_opencl->workspace_bytes();
            if(!implementation_->overlap) profile.speckle_workspace_bytes=implementation_->shared_opencl->speckle_workspace_bytes();
        } else if (implementation_->custom_left && implementation_->custom_right) {
            profile.cpu_workspace_bytes = implementation_->custom_left->workspace_bytes() +
                                          implementation_->custom_right->workspace_bytes();
            if (!config_.custom_split)
                profile.speckle_workspace_bytes = implementation_->custom_left->speckle_workspace_bytes() +
                                                  implementation_->custom_right->speckle_workspace_bytes();
        }
        profile.pair_ms = ms(pair_start);
        if (config_.retain_debug_images) {
            profile.rectified0 = rectified0; profile.rectified1 = rectified1;
            profile.disparity = disparity_fixed; profile.right_disparity = right_disparity_fixed;
        }
        const auto post_start = ProfileClock::now();

        // 获取 ROI 区域
        const cv::Rect roi = implementation_->valid_roi;
        // 获取最小有效视差
        const int minimum_valid_fixed = (config_.minimum_disparity * 16);
        // 获取焦距和基线
        const double focal_baseline = implementation_->rectified_fx * implementation_->baseline_m;
        // 获取矫正矩阵
        const Eigen::Matrix3d rectified_to_camera0 = [&]() {
            Eigen::Matrix3d rotation;
            for (int row = 0; row < 3; ++row) {

                for (int column = 0; column < 3; ++column) {

                    rotation(row, column) = implementation_->rectification0.at<double>(row, column);
                }
            }
            // 返回 Eigen 表达式会引用已销毁的局部 rotation；在边界内显式求值。
            return rotation.transpose().eval();
        }();

        const std::size_t approximate_samples =
            (static_cast<std::size_t>(roi.width) + config_.sample_step - 1) / config_.sample_step *
            ((static_cast<std::size_t>(roi.height) + config_.sample_step - 1) /
             config_.sample_step);
        frame.hit_points_c0.reserve(approximate_samples / 2);
        implementation_->matched_samples.clear();
        implementation_->matched_samples.reserve(approximate_samples / 2);
        std::uint64_t sampled = 0;
        std::uint64_t matched = 0;
        const std::size_t roi_end_y = static_cast<std::size_t>(roi.y + roi.height);
        const std::size_t roi_end_x = static_cast<std::size_t>(roi.x + roi.width);
        if(config_.retain_debug_images)profile.lr_decisions=cv::Mat::zeros(disparity_fixed.size(),CV_8U);
        const auto lr_start = ProfileClock::now();
        // 遍历 ROI 区域，计算左右一致性筛选
        for (std::size_t v = static_cast<std::size_t>(roi.y); v < roi_end_y;
             v += config_.sample_step) {

            const auto *row = disparity_fixed.ptr<std::int16_t>(static_cast<int>(v));
            for (std::size_t u = static_cast<std::size_t>(roi.x); u < roi_end_x;
                 u += config_.sample_step) {

                ++sampled;
                const int disparity_value = row[u];
                if (disparity_value <= minimum_valid_fixed) {

                    continue;
                }
                if(config_.retain_debug_images)profile.lr_decisions.at<uchar>(v,u)=1;
                ++profile.left_positive;
                // 计算左视差
                const double disparity = static_cast<double>(disparity_value) / 16.0;
                const int right_u =
                    static_cast<int>(std::lround(static_cast<double>(u) - disparity));
                if (right_u < roi.x || right_u >= roi.x + roi.width) {
                    ++profile.right_outside;

                    continue;
                }
                // 计算右视差
                const double right_disparity =
                    static_cast<double>(
                        right_disparity_fixed.at<std::int16_t>(static_cast<int>(v), right_u)) /
                    16.0;
                // 计算左右视差差值，若差值大于阈值，则认为匹配失败
                if(config_.retain_debug_images)profile.lr_decisions.at<uchar>(v,u)=2;
                ++profile.lr_candidates;
                if (std::abs(disparity + right_disparity) > config_.left_right_max_difference_px) {
                    ++profile.lr_rejected;

                    continue;
                }
                if(config_.retain_debug_images)profile.lr_decisions.at<uchar>(v,u)=3;
                ++matched;
                implementation_->matched_samples.push_back(
                    {static_cast<int>(u), static_cast<int>(v), disparity});
            }
        }
        profile.lr_ms = ms(lr_start);
        const auto depth_start = ProfileClock::now();
        for (const auto &s : implementation_->matched_samples) {
            // 计算深度
            const double z = focal_baseline / s.disparity;
            // 若深度小于最小深度或大于最大深度，则认为深度无效
            if (z < config_.minimum_depth_m || z > config_.maximum_depth_m) {
                continue;
            }
            const Eigen::Vector3d point_rectified{
                (static_cast<double>(s.u) - implementation_->rectified_cx) * z /
                    implementation_->rectified_fx,
                (static_cast<double>(s.v) - implementation_->rectified_cy) * z /
                    implementation_->rectified_fy,
                z};
            const Eigen::Vector3d point_camera0 = rectified_to_camera0 * point_rectified;
            frame.hit_points_c0.emplace_back(point_camera0.cast<float>());
        }
        profile.depth_ms = ms(depth_start);
        frame.sampled_pixels = static_cast<std::uint32_t>(sampled);
        frame.matched_pixels = static_cast<std::uint32_t>(matched);
        frame.valid_returns = static_cast<std::uint32_t>(frame.hit_points_c0.size());
        profile.post_ms = ms(post_start);
    } catch (const cv::Exception &error) {
        processing_failures_.fetch_add(1, std::memory_order_relaxed);
        diagnostics::error_line("stereo_depth_trace result=opencv_processing_failure seq=" +
                                std::to_string(pair->frame_sequence) + " detail=" + error.what() +
                                "\n");
        return;
    } catch (const std::exception &error) {
        processing_failures_.fetch_add(1, std::memory_order_relaxed);
        diagnostics::error_line(
            std::string{"stereo_depth_trace result=custom_processing_failure detail="} +
            error.what() + "\n");
        return;
    }

    // 计算处理时间
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started);
    frame.processing_time_ns = static_cast<std::uint64_t>(elapsed.count());
    last_processing_ns_.store(frame.processing_time_ns, std::memory_order_relaxed);
    total_processing_ns_.fetch_add(frame.processing_time_ns, std::memory_order_relaxed);
    sampled_pixels_.fetch_add(frame.sampled_pixels, std::memory_order_relaxed);
    matched_pixels_.fetch_add(frame.matched_pixels, std::memory_order_relaxed);
    valid_returns_.fetch_add(frame.valid_returns, std::memory_order_relaxed);
    produced_frames_.fetch_add(1, std::memory_order_relaxed);

    const std::uint64_t sequence = frame.frame_sequence;
    const std::uint32_t sampled = frame.sampled_pixels;
    const std::uint32_t matched = frame.matched_pixels;
    const std::uint32_t valid = frame.valid_returns;
    const std::uint64_t processing_ns = frame.processing_time_ns;
    const bool output_accepted = consumer_(std::move(frame));
    if (!output_accepted) {

        output_failures_.fetch_add(1, std::memory_order_relaxed);
    }
    std::ostringstream line;
    line << "stereo_depth_trace result=produced seq=" << sequence << " sampled=" << sampled
         << " matched=" << matched << " valid=" << valid << " processing_ns=" << processing_ns
         << " output_accepted=" << (output_accepted ? 1 : 0) << '\n';
    diagnostics::trace_line(line.str());
}

const StereoDepthProfile &StereoDepthAdapter::last_profile() const noexcept {
    return implementation_->profile;
}
StereoDepthAdapterStats StereoDepthAdapter::stats() const noexcept {

    StereoDepthAdapterStats result;
    result.submitted_pairs = submitted_pairs_.load(std::memory_order_relaxed);
    result.accepted_pairs = accepted_pairs_.load(std::memory_order_relaxed);
    result.rejected_pairs = rejected_pairs_.load(std::memory_order_relaxed);
    result.overwritten_pairs = overwritten_pairs_.load(std::memory_order_relaxed);
    result.trigger_failures = trigger_failures_.load(std::memory_order_relaxed);
    result.produced_frames = produced_frames_.load(std::memory_order_relaxed);
    result.processing_failures = processing_failures_.load(std::memory_order_relaxed);
    result.output_failures = output_failures_.load(std::memory_order_relaxed);
    result.sampled_pixels = sampled_pixels_.load(std::memory_order_relaxed);
    result.matched_pixels = matched_pixels_.load(std::memory_order_relaxed);
    result.valid_returns = valid_returns_.load(std::memory_order_relaxed);
    result.total_processing_ns = total_processing_ns_.load(std::memory_order_relaxed);
    result.last_processing_ns = last_processing_ns_.load(std::memory_order_relaxed);
    return result;
}

const char *stereo_depth_submit_status_name(StereoDepthSubmitStatus status) noexcept {

    switch (status) {
    case StereoDepthSubmitStatus::Accepted:
        return "accepted";
    case StereoDepthSubmitStatus::MissingImage:
        return "missing_image";
    case StereoDepthSubmitStatus::InvalidImageLayout:
        return "invalid_image_layout";
    case StereoDepthSubmitStatus::ImageMismatch:
        return "image_mismatch";
    case StereoDepthSubmitStatus::NotSynchronized:
        return "not_synchronized";
    case StereoDepthSubmitStatus::InvalidLineage:
        return "invalid_lineage";
    case StereoDepthSubmitStatus::InvalidTime:
        return "invalid_time";
    case StereoDepthSubmitStatus::CalibrationMismatch:
        return "calibration_mismatch";
    case StereoDepthSubmitStatus::SequenceRegression:
        return "sequence_regression";
    }
    return "unknown";
}

} // namespace ace_unav::sensor
