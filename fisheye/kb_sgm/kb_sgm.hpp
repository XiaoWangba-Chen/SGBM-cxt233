#pragma once
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace kb_sgm {
struct RayRangeM {
        double value;
}; // Never a disparity or optical-axis depth.
struct Camera {
        int width{}, height{};
        double fx{}, fy{}, cx{}, cy{};
        std::array<double, 4> k{};
        double max_theta{1.5707963267948966};
        void validate() const;
        Camera scaled(int w, int h) const;
        bool project(const Eigen::Vector3d &, Eigen::Vector2d &) const;
        bool unproject(double u, double v, Eigen::Vector3d &) const;
};
struct Options {
        int labels{128}, tile_rows{16}, window_radius{2};
        double min_range{.4}, max_range{4.5};
        double texture_std{4}, max_cost{.35}, uniqueness{.015};
        float p1{.025f}, p2{.10f};
        double min_angle_deg{1}, lr_original_px{1.5};
        std::vector<RayRangeM> candidates() const;
        void validate() const;
};
enum class WindowModel { Sphere, TangentPlane, OraclePlane };
enum class LrSampling { Nearest, SurfaceBilinear, StrictSurface };
enum class Reject : unsigned char {
    Accepted,
    SourceWindow,
    TargetProjection,
    TargetSample,
    LeftTexture,
    RightTexture,
    Ncc,
    Uniqueness,
    GlobalBoundary,
    LocalBoundary,
    Triangulation,
    OtherUnreliable,
    LeftReprojection,
    RightReprojection,
    PlaneDegenerate,
    NoCandidate,
    Discontinuity,
    RangeCompetition,
    Count
};
const char *reject_name(Reject);
// Experimental controls are separate from the fixed physical/reliability parameters.
enum class HypothesisKind { NearOutside, FarOutside, Infinity };
struct RejectionHypothesis {
        HypothesisKind kind;
        double inverse_range; // zero only for Infinity; never an output label
};
enum class CompetitionStage { Disabled, Raw, Aggregated };
// Project the exact directional limit R*b + rho*t (rho=0 is infinity).
bool project_hypothesis(const Camera &, const Eigen::Vector3d &rotated_ray,
                        const Eigen::Vector3d &translation, double inverse_range,
                        Eigen::Vector2d &);
struct Experiment {
        WindowModel window{WindowModel::Sphere};
        CompetitionStage competition{CompetitionStage::Disabled};
        std::vector<RejectionHypothesis> rejection_hypotheses;
        bool aggregate{true}, filter_cost{true}, filter_uniqueness{true}, filter_texture{true};
        bool geometry_before_cost{false}, guard_local_boundary{false}, defer_texture{false},
            cubic_samples{false};
        LrSampling lr_sampling{LrSampling::Nearest};
        // Diagnostic oracle only; production dataset entry never supplies these maps.
        cv::Mat normal_left, normal_right;
        bool allow_oracle{false};
};
struct Probe {
        int x{}, y{};
        std::vector<float> cost, left, right, vertical;
        std::vector<float> competitor_cost, competitor_left, competitor_right, competitor_vertical;
};
struct Diagnostics {
        cv::Mat competition_raw_margin, competition_aggregate_margin; // min reject - min output
        cv::Mat competition_raw_index, competition_aggregate_index; // separate hypothesis index
        cv::Mat first_reject; // CV_8U, one final pixel classification
        cv::Mat evaluated;    // bitset: tests for which a result is available
        cv::Mat flags;        // CV_32S bitset of independently evaluated selected-candidate tests
        cv::Mat candidate_counts;      // CV_32SC(Reject::Count): rejection counts per pixel, across
                                       // candidates
        cv::Mat raw_winner, winner;    // CV_16S label before/after SGM, -1 if none
        cv::Mat oneway_range;          // pre-LR float range, including subsequently rejected pixels
        cv::Mat selected_cost, margin; // CV_32F; no artificial values for unexamined points
        cv::Mat left_error, right_error; // original-equivalent pixels, NaN if unavailable
        std::vector<Probe> probes;
        std::vector<std::uint64_t> candidate_totals, candidate_first_totals;
};
struct StereoDiagnostics {
        Diagnostics left, right;
};
struct RangeImage {
        cv::Mat meters;     // CV_32F, NaN for unknown
        cv::Mat valid;      // CV_8U
        cv::Mat confidence; // CV_32F, zero for unknown
        cv::Mat lr_error;   // original-pixel equivalent; NaN if not checked
        cv::Mat pre_lr;     // reliable one-way matching, before LR
};
struct StereoResult {
        RangeImage left, right;
        cv::Mat points_c0;
};
// T_target_source maps source camera coordinates to target camera coordinates.
RangeImage one_way(const cv::Mat &, const cv::Mat &, const cv::Mat &, const cv::Mat &,
                   const Camera &, const Camera &, const Eigen::Isometry3d &, const Options &,
                   bool scalar = false, const Experiment &experiment = {},
                   Diagnostics *diagnostics = nullptr);
StereoResult compute(const cv::Mat &, const cv::Mat &, const cv::Mat &, const cv::Mat &,
                     const Camera &, const Camera &, const Eigen::Isometry3d &, const Options &,
                     double original_scale_x = 1, double original_scale_y = 1, bool scalar = false,
                     const Experiment &experiment = {}, StereoDiagnostics *diagnostics = nullptr);
// Reusable spatial LR audit, including oracle-range injection in independent tests.
void check_consistency(RangeImage &, const RangeImage &, const Camera &, const Camera &,
                       const Eigen::Isometry3d &, const Options &, double sx, double sy,
                       LrSampling = LrSampling::Nearest, Diagnostics * = nullptr);
// Standalone recurrence for known-cost tests (same implementation used in matching).
std::vector<float> sgm_path_step(const std::vector<float> &cost, const std::vector<float> &previous,
                                 const Options &, int output_labels = -1);
// Strictly all four bilinear taps must belong to the valid mask.
bool sample(const cv::Mat &, const cv::Mat &, double, double, double &);
bool sample_cubic(const cv::Mat &, const cv::Mat &, double, double, double &);
}
