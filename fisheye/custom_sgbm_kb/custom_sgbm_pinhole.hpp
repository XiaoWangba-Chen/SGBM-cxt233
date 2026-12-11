#pragma once
#include "custom_sgbm_kb.hpp"

namespace ace_unav::sensor {
// 离线受控路线A：同一鱼眼标定生成816×608、110°虚拟针孔双目，再调用自研V2.4。
class CustomSgbmPinhole {
    public:
        CustomSgbmPinhole(kb_sgm::Camera left, kb_sgm::Camera right,
                          Eigen::Isometry3d right_from_left, KbCylinderOptions options);
        kb_sgm::StereoResult compute(const cv::Mat &left, const cv::Mat &right);

    private:
        std::array<kb_sgm::Camera, 2> cameras_;
        Eigen::Isometry3d right_from_left_;
        KbCylinderOptions options_;
        std::array<cv::Mat, 2> map_x_, map_y_, support_;
        std::array<Eigen::Matrix3d, 2> rectified_from_camera_;
        std::array<std::unique_ptr<CustomSgbm>, 2> matchers_;
        double focal_{}, baseline_{};
        int width_{816}, height_{608};
};
}
