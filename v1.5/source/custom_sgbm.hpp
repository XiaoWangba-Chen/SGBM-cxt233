#pragma once
#include "custom_sgbm_buffer.hpp"
#include "opencl_cost.hpp"
#include "speckle_filter.hpp"
#include <memory>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

namespace ace_unav::sensor {
// Explicit kernels fail if unavailable; Auto selects AVX2, NEON, then portable.
enum class SgmKernel { Scalar, Neon, Reference, Avx2, Auto, OpenClBt, OpenClBlock, OpenClSgm, OpenClSgmWta, OpenClSgmWtaGpuFeatures, OpenClSgmStreaming };
class OpenClSgm;
struct CustomSgbmConfig {
        int minimum_disparity{0}, disparities{128}, block_size{5};
        int p1{200}, p2{800}, prefilter_cap{63}, uniqueness{10};
        int speckle_size{100}, speckle_range{2}, paths{3};
        SgmKernel kernel{SgmKernel::Scalar};
        int cl_sgm_wg{128}, cl_sgm_tile{0}, cl_wta_layout{0};
        int cl_tile{32}, cl_layout{1}, cl_work_group{128}; bool cl_prefetch{true}, cl_compact{false};
        bool share_opencl_workspace{false};
        int streaming_tile{};
        bool streaming_ring{};
        bool profile_cpu_stages{true};
        bool defer_speckle{false}; // Adapter owns the sole postprocessing workspace when true.
        std::uint64_t gpu_feature_frame_token{};
};
struct SgmTiming {
        ClMetrics gpu;
        double preprocess_ms{}, bt_ms{}, window_ms{}, aggregate_ms{}, select_ms{}, speckle_ms{}, convert_ms{};
};
struct SgmDebug {
        // Row-major (y, x, disparity); direction order L, R, U, UL, UR.
        std::vector<std::int32_t> cost, sum, minima;
        std::vector<std::vector<std::int32_t>> directions;
};
// Prepared features own both x layouts; immutable while a matcher consumes them.
struct PairOutput {
    cv::Mat& disparity;
    ClMetrics& gpu;
    SgmDebug* debug{};
    // Runs synchronously after left readback. Must execute finish_right once.
    std::function<void(std::function<void()>)> overlap{};
};
class SgmFeatures {
    public:
        void prepare(const cv::Mat &image, int prefilter_cap);
        void prepare_match(const cv::Mat &image,int cap,bool reverse){prepare_layouts(image,cap,reverse,false);}
        const std::vector<std::uint8_t>& planes() const { return planes_; }
        std::size_t workspace_bytes() const noexcept { return planes_.capacity(); }

    private:
        friend class CustomSgbm;
        void prepare_layouts(const cv::Mat &image, int cap, bool reverse_only, bool both);
        int width_{}, height_{}, cap_{};
        std::size_t reverse_offset_{};
        const std::uint8_t *raw_image_{};
        bool natural_{}, reversed_{};
        std::vector<std::uint8_t> planes_;
};
struct SgmDiagnostics {
        cv::Mat wta, unique; // Q4 maps; invalid=(minimum_disparity-1)*16, including right maps.
};
class CustomSgbm {
    public:
        explicit CustomSgbm(CustomSgbmConfig config = {});
        void compute(const cv::Mat &first, const cv::Mat &second, cv::Mat &disparity,
                     SgmTiming *timing = nullptr, SgmDebug *debug = nullptr,
                     cv::Mat *selected = nullptr, SgmDiagnostics *diagnostics = nullptr);
        void compute_pair(const cv::Mat&,const cv::Mat&,cv::Mat&,ClMetrics&,PairOutput&,SgmDebug* = nullptr);
        void compute_debug(const cv::Mat &first,const cv::Mat &second,cv::Mat&disparity,SgmDebug&debug){compute(first,second,disparity,nullptr,&debug);}
        void compute_prepared(const SgmFeatures &first, const SgmFeatures &second,
                              cv::Mat &disparity, SgmTiming *timing = nullptr,
                              SgmDebug *debug = nullptr, cv::Mat *selected = nullptr,
                              SgmDiagnostics *diagnostics = nullptr);
        std::size_t workspace_bytes() const noexcept { return workspace_bytes_; }
        std::size_t speckle_workspace_bytes() const noexcept { return speckle_.bytes(); }
        static bool neon_available() noexcept;
        static bool avx2_available() noexcept;
        static bool debug_gpu_features(const cv::Mat&,int,SgmDebug*);

    private:
        friend class StereoDepthAdapter;
        CustomSgbmConfig& mutable_config_for_experiment() noexcept { return config_; }
        CustomSgbmConfig config_;
        std::shared_ptr<OpenClCost> opencl_;
        std::shared_ptr<OpenClSgm> opencl_sgm_;
        // Persistent workspace, excluding caller-owned images, disparity and optional debug.
        SgmFeatures owned_first_, owned_second_;
        std::vector<int> previous_min_, current_min_;
        std::vector<int> row_argmin_;
        detail::StateBuffer<std::int16_t> ring16_;
        detail::StateBuffer<std::int16_t> previous16_, current16_, horizontal16_, cost16_, sum16_;
        detail::StateBuffer<std::uint8_t> raw8_;
        detail::StateBuffer<std::int32_t> ring_, vertical_, sum_, previous_, current_, horizontal_,
            raw_;
        detail::SpeckleWorkspace speckle_;
        std::size_t workspace_bytes_{};
};
void cpu_bt_volume(const SgmFeatures&, const SgmFeatures&, int,int,int,int,std::vector<std::uint8_t>&);
// Independent full-volume mathematical implementation; does not call optimized kernels.
void reference_sgm(const cv::Mat &, const cv::Mat &, const CustomSgbmConfig &, cv::Mat &,
                   SgmDebug * = nullptr, std::size_t *workspace = nullptr,
                   cv::Mat *selected = nullptr, cv::Mat *three_path_output = nullptr,
                   cv::Mat *three_path_selected = nullptr);
} // namespace ace_unav::sensor
