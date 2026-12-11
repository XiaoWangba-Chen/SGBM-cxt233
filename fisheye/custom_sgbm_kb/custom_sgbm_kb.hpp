#pragma once
#include "custom_sgbm.hpp"
#include "kb_sgm.hpp"
#include <array>
#include <opencv2/calib3d.hpp>
#include <memory>

namespace ace_unav::sensor {
// 柱面横坐标为 f*X/hypot(Y,Z)，纵坐标为 f*atan2(Y,Z)，不属于针孔深度。
enum class KbSgbmBackend { CustomV24, OpenCv };
struct KbCylinderOptions {
        KbSgbmBackend backend{KbSgbmBackend::CustomV24};
        // Current raw-image pixels / original recorded-image pixels; default preserves API.
        double original_scale_x{1.0}, original_scale_y{1.0};
        double focal_px{64.0}, max_slope{14.0};
        double min_range_m{0.4}, max_range_m{4.5};
        double min_angle_deg{1.0}, lr_original_px{1.5}, interpolation_spread_px{2.0};
        double min_texture_std{4.0};
        CustomSgbmConfig matcher;
        KbCylinderOptions();
        void validate() const;
};

class KbCylinderRig {
    public:
        KbCylinderRig(const kb_sgm::Camera &, const kb_sgm::Camera &,
                      const Eigen::Isometry3d &right_from_left, const KbCylinderOptions &);
        // 下标0/1分别表示原始C0/C1；投影仅约束几何域，采样支持由适配器另检。
        bool to_cylinder(int side, const Eigen::Vector3d &ray, Eigen::Vector2d &pixel) const;
        Eigen::Vector3d point_from_disparity(int side, const Eigen::Vector2d &pixel,
                                             double positive_disparity) const;
        Eigen::Vector3d cylinder_ray(int side, double x, double y) const;
        const cv::Mat &map_x(int side) const { return map_x_.at(side); }
        const cv::Mat &map_y(int side) const { return map_y_.at(side); }
        const cv::Mat &model_mask(int side) const { return model_mask_.at(side); }
        int width() const { return width_; }
        int height() const { return height_; }
        double baseline_m() const { return baseline_; }

    private:
        KbCylinderOptions options_;
        std::array<Eigen::Matrix3d, 2> rectified_from_camera_;
        std::array<cv::Mat, 2> map_x_, map_y_, model_mask_;
        int width_{}, height_{};
        double cx_{}, cy_{}, baseline_{};
};

struct KbCustomResult {
        kb_sgm::StereoResult depth;
        std::array<cv::Mat, 2> cylinder_gray, cylinder_support, cylinder_disparity;
        double matching_ms{}, total_ms{};
};

// 原生KB输入 -> 柱面双目 -> 未修改的V2.4 BT/SGM -> 原KB射线距离及空间LR。
// 无线程、无产品调度；结果仅作独立深度输出，不能伪装成针孔视差。
class CustomSgbmKb {
    public:
        CustomSgbmKb(kb_sgm::Camera left, kb_sgm::Camera right, Eigen::Isometry3d right_from_left,
                     KbCylinderOptions options = {});
        KbCustomResult compute(const cv::Mat &left, const cv::Mat &right,
                               const cv::Mat &left_mask = {}, const cv::Mat &right_mask = {});
        const KbCylinderRig &rig() const { return rig_; }
        const char *matcher_name() const { return options_.backend == KbSgbmBackend::OpenCv ? "opencv_sgbm_3way_kb_cylinder" : "custom_sgbm_v24_kb_cylinder"; }

    private:
        std::array<kb_sgm::Camera, 2> cameras_;
        Eigen::Isometry3d right_from_left_;
        KbCylinderOptions options_;
        KbCylinderRig rig_;
        std::array<std::unique_ptr<CustomSgbm>, 2> matchers_;
        std::array<cv::Ptr<cv::StereoSGBM>, 2> opencv_matchers_;
        std::array<cv::Mat, 2> raw_model_support_;
};
}
