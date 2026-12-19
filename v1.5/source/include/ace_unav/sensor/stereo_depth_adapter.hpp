#pragma once

// Phase 9.2 原始双目边界与深度适配器（ADR-0010）。图像缓冲由不可变
// shared_ptr 持有，不进入公共 Channel；OpenCV 只存在于 .cpp 实现中。

#include "custom_sgbm.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "ace_unav/navigation/depth_contracts.hpp"
#include "ace_unav/navigation/id_registry.hpp"
#include "uav_nav/core/time/time.hpp"
#include "uav_nav/framework/component/component.hpp"
#include "unav_vio/data/data_contracts.hpp"

namespace ace_unav::sensor {

enum class ImageEncoding : std::uint8_t {
    Gray8 = 0,
};

// 一幅不可变图像的拥有型视图。pixels 可由采集器跨 Manual/Background 调度持有；
// row_stride 允许设备行对齐，缓冲至少应覆盖 row_stride * height 字节。
struct ImmutableImage {
        std::uint32_t width{0};
        std::uint32_t height{0};
        std::size_t row_stride{0};
        ImageEncoding encoding{ImageEncoding::Gray8};
        std::shared_ptr<const std::vector<std::uint8_t>> pixels;
};

// 左右曝光时刻分别保留，入口据此证明硬同步；不能由调用方先合并成一个时间戳
// 而隐藏不同步。frame_sequence 是两条消费者链共享的 lineage。
struct StereoImagePair {
        std::uint64_t frame_sequence{0};
        std::uint64_t camera0_image_sequence{0};
        std::uint64_t camera1_image_sequence{0};
        uav_nav::TimePoint camera0_exposure_time{};
        uav_nav::TimePoint camera1_exposure_time{};
        std::uint64_t calibration_version{0};
        ImmutableImage camera0;
        ImmutableImage camera1;
};

enum class StereoDepthBackend : std::uint8_t { OpenCvSgbm, CustomSgbm };

struct StereoDepthAdapterConfig {
        double minimum_depth_m{0.40};
        double maximum_depth_m{8.0};
        int minimum_disparity{0};
        int number_of_disparities{128}; // OpenCV 要求为 16 的倍数
        int block_size{5};              // 正奇数
        int uniqueness_ratio{10};
        int speckle_window_size{100};
        int speckle_range{2};
        double left_right_max_difference_px{1.5};
        std::uint32_t sample_step{4};
        StereoDepthBackend backend{StereoDepthBackend::OpenCvSgbm};
        int custom_paths{3};
        bool custom_neon{false};
        int custom_kernel{0}; // V1.4/V1.5 experiment backends are explicit and opt-in
        int cl_sgm_wg{128}, cl_sgm_tile{0}, cl_wta_layout{0};
        int custom_stream_tile{128};
        bool custom_stream_ring{false};
        int cl_tile{32}, cl_layout{1}, cl_work_group{128}; bool cl_prefetch{true}, cl_compact{false};
        // Benchmark snapshot only: 0 serial, 1 caller + right worker, 2 two dedicated workers.
        int custom_parallel{0};
        bool profile_stages{false};
        bool retain_debug_images{false};
        // 1: GPU left / CPU right; 2: CPU left / GPU right. CPU is explicit NEON or AVX2.
        int custom_split{0};
        bool opencv_parallel{false}; // Independent left/right OpenCV matchers.
};

enum class StereoDepthSubmitStatus : std::uint8_t {
    Accepted = 0,
    MissingImage,
    InvalidImageLayout,
    ImageMismatch,
    NotSynchronized,
    InvalidLineage,
    InvalidTime,
    CalibrationMismatch,
    SequenceRegression,
};

struct StereoDepthSubmitResult {
        StereoDepthSubmitStatus status{StereoDepthSubmitStatus::Accepted};
        bool task_scheduled{false};

        [[nodiscard]] bool accepted() const noexcept {
            return status == StereoDepthSubmitStatus::Accepted;
        }
};

struct StereoDepthProfile {
        SgmTiming left, right;
        double worker_wait_ms{}, host_overlap_ms{}, post_overlap_ms{}, post_tail_ms{}; // Host intervals, not hardware GPU timestamps.
        std::size_t cpu_workspace_bytes{}, speckle_workspace_bytes{};
        double remap_ms{}, left_ms{}, right_ms{}, pair_ms{}, lr_ms{}, depth_ms{}, post_ms{};
        double match_overlap_ms{}; // Intersection of the two host matcher intervals.
        std::uint64_t left_positive{}, right_outside{}, lr_rejected{}, lr_candidates{};
        cv::Mat rectified0, rectified1, disparity, right_disparity, lr_decisions;
};
struct StereoDepthAdapterStats {
        std::uint64_t submitted_pairs{0};
        std::uint64_t accepted_pairs{0};
        std::uint64_t rejected_pairs{0};
        std::uint64_t overwritten_pairs{0};
        std::uint64_t trigger_failures{0};
        std::uint64_t produced_frames{0};
        std::uint64_t processing_failures{0};
        std::uint64_t output_failures{0};
        std::uint64_t sampled_pixels{0};
        std::uint64_t matched_pixels{0};
        std::uint64_t valid_returns{0};
        std::uint64_t total_processing_ns{0};
        std::uint64_t last_processing_ns{0};
};

// 默认在 Manual/Background 执行；实验 custom_parallel 模式使用固定工作线程。
// configure/process_pending/destruction must not run concurrently; stop/join the
// scheduler before destruction. Shape/configuration changes require reconstruction.
// pending 是单槽最新胜交接。覆盖只丢弃尚未开始处理的完整旧帧，绝不暴露半帧。
class StereoDepthAdapter final : public uav_nav::framework::Component {
    public:
        using Trigger = std::function<bool(uav_nav::TaskId)>;
        using Consumer = std::function<bool(navigation::DepthFrame)>;

        static constexpr uav_nav::TaskId kTaskId = navigation::kTaskStereoDepthAdapter;

        StereoDepthAdapter(uav_nav::ModuleId id, uav_nav::Clock &clock,
                           unav_vio::data::CalibrationSnapshot calibration,
                           StereoDepthAdapterConfig config, Trigger trigger, Consumer consumer);
        ~StereoDepthAdapter() override;

        StereoDepthAdapter(const StereoDepthAdapter &) = delete;
        StereoDepthAdapter &operator=(const StereoDepthAdapter &) = delete;

        [[nodiscard]] uav_nav::framework::ComponentDescriptor describe() const override;
        bool configure(uav_nav::framework::ComponentContext &context) override;
        bool register_tasks(uav_nav::framework::TaskRegistrar &registrar) override;

        [[nodiscard]] StereoDepthSubmitResult submit(StereoImagePair pair);
        [[nodiscard]] StereoDepthAdapterStats stats() const noexcept;
        // Read only after scheduler has completed the frame.
        const StereoDepthProfile &last_profile() const noexcept;

    private:
        struct Implementation;

        [[nodiscard]] StereoDepthSubmitStatus validate_pair(const StereoImagePair &pair) const;
        void process_pending();

        uav_nav::Clock &clock_;
        unav_vio::data::CalibrationSnapshot calibration_;
        StereoDepthAdapterConfig config_;
        Trigger trigger_;
        Consumer consumer_;
        std::unique_ptr<Implementation> implementation_;

        mutable std::mutex mutex_;
        std::optional<StereoImagePair> pending_;
        std::uint64_t last_frame_sequence_{0};
        std::uint64_t last_camera0_sequence_{0};
        std::uint64_t last_camera1_sequence_{0};

        std::atomic<std::uint64_t> submitted_pairs_{0};
        std::atomic<std::uint64_t> accepted_pairs_{0};
        std::atomic<std::uint64_t> rejected_pairs_{0};
        std::atomic<std::uint64_t> overwritten_pairs_{0};
        std::atomic<std::uint64_t> trigger_failures_{0};
        std::atomic<std::uint64_t> produced_frames_{0};
        std::atomic<std::uint64_t> processing_failures_{0};
        std::atomic<std::uint64_t> output_failures_{0};
        std::atomic<std::uint64_t> sampled_pixels_{0};
        std::atomic<std::uint64_t> matched_pixels_{0};
        std::atomic<std::uint64_t> valid_returns_{0};
        std::atomic<std::uint64_t> total_processing_ns_{0};
        std::atomic<std::uint64_t> last_processing_ns_{0};
};

[[nodiscard]] const char *stereo_depth_submit_status_name(StereoDepthSubmitStatus status) noexcept;

} // namespace ace_unav::sensor
