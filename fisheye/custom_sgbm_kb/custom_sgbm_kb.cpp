#include "custom_sgbm_kb.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace ace_unav::sensor {
namespace {
constexpr double pi = 3.14159265358979323846;
double elapsed(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}
bool sample_disparity(const cv::Mat &d, const cv::Mat &support, Eigen::Vector2d uv, int sign,
                      const KbCylinderOptions &options, double &value) {
    if (!uv.allFinite() || uv.x() < 0 || uv.y() < 0 || uv.x() >= d.cols - 1 || uv.y() >= d.rows - 1)
        return false;
    const int x = int(uv.x()), y = int(uv.y());
    double v[4];
    for (int j = 0; j < 4; ++j) {
        const int xx = x + j % 2, yy = y + j / 2;
        if (!support.at<unsigned char>(yy, xx))
            return false;
        v[j] = sign * d.at<short>(yy, xx) / 16.0;
        if (v[j] <= 0 || v[j] >= options.matcher.disparities - 1)
            return false;
    }
    if (*std::max_element(v, v + 4) - *std::min_element(v, v + 4) > options.interpolation_spread_px)
        return false;
    const double u = uv.x() - x, w = uv.y() - y;
    value = (1 - w) * ((1 - u) * v[0] + u * v[1]) + w * ((1 - u) * v[2] + u * v[3]);
    return true;
}
kb_sgm::RangeImage empty_range(const kb_sgm::Camera &c) {
    const cv::Size size(c.width, c.height);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return {cv::Mat(size, CV_32F, cv::Scalar(nan)),
            cv::Mat::zeros(size, CV_8U),
            cv::Mat::zeros(size, CV_32F),
            cv::Mat(size, CV_32F, cv::Scalar(nan)),
            {}};
}
}

KbCylinderOptions::KbCylinderOptions() {
    matcher.disparities = 256;
    matcher.kernel = SgmKernel::Auto;
    matcher.paths = 3;
}
void KbCylinderOptions::validate() const {
    if ((backend != KbSgbmBackend::CustomV24 && backend != KbSgbmBackend::OpenCv) ||
        !std::isfinite(original_scale_x) || original_scale_x<=0 ||
        !std::isfinite(original_scale_y) || original_scale_y<=0 ||
        !std::isfinite(focal_px) || focal_px < 8 || focal_px > 512 || !std::isfinite(max_slope) ||
        max_slope < 1 || max_slope > 32 || !std::isfinite(min_range_m) || min_range_m <= 0 ||
        !std::isfinite(max_range_m) || max_range_m <= min_range_m ||
        !std::isfinite(min_angle_deg) || min_angle_deg <= 0 || min_angle_deg >= 90 ||
        !std::isfinite(lr_original_px) || lr_original_px <= 0 ||
        !std::isfinite(interpolation_spread_px) || interpolation_spread_px <= 0 ||
        !std::isfinite(min_texture_std) || min_texture_std < 0 || min_texture_std > 255 ||
        matcher.minimum_disparity != 0 || matcher.disparities < 16 || matcher.disparities > 256 ||
        matcher.paths != 3 || matcher.block_size < 3 || matcher.block_size > 15 ||
        matcher.block_size % 2 == 0 || matcher.p1 < 0 || matcher.p2 < matcher.p1 ||
        matcher.p2 > 100000 || matcher.uniqueness < 0 || matcher.uniqueness > 100 ||
        matcher.speckle_size < 0 || matcher.speckle_range < 0 || matcher.speckle_range > 256 ||
        matcher.prefilter_cap < 1 || matcher.prefilter_cap > 63)
        throw std::invalid_argument("Invalid KB cylindrical SGBM options");
    // 限制分配规模；超界明确拒绝，不静默缩图或缩视野。
    const double w =
        2 * (std::ceil(focal_px * max_slope) + matcher.disparities + matcher.block_size) + 1;
    const double h = 2 * std::ceil(pi * focal_px) + 2 * matcher.block_size + 1;
    if (w * h > 8e6)
        throw std::invalid_argument("Cylindrical grid exceeds 8 million pixels");
}

KbCylinderRig::KbCylinderRig(const kb_sgm::Camera &left, const kb_sgm::Camera &right,
                             const Eigen::Isometry3d &t, const KbCylinderOptions &o)
    : options_(o) {
    o.validate();
    left.validate();
    right.validate();
    if (double(left.width) * left.height > 8e6 || double(right.width) * right.height > 8e6)
        throw std::invalid_argument("Raw KB image exceeds 8 million pixels");
    if (!t.matrix().allFinite() || !t.linear().isUnitary(1e-8) ||
        std::abs(t.linear().determinant() - 1) > 1e-8 ||
        (t.matrix().row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-10)
        throw std::invalid_argument("Expected finite rigid right-from-left transform");
    const Eigen::Vector3d center = -t.linear().transpose() * t.translation();
    baseline_ = center.norm();
    if (baseline_ < 1e-6)
        throw std::invalid_argument("Nonzero stereo baseline required");
    const Eigen::Vector3d x = center / baseline_;
    Eigen::Vector3d seed = Eigen::Vector3d::UnitZ();
    if (std::abs(seed.dot(x)) > 0.95)
        seed = Eigen::Vector3d::UnitY();
    const Eigen::Vector3d z = (seed - x * seed.dot(x)).normalized(), y = z.cross(x);
    auto &r = rectified_from_camera_[0];
    r.row(0) = x.transpose();
    r.row(1) = y.transpose();
    r.row(2) = z.transpose();
    rectified_from_camera_[1] = r * t.linear().transpose();
    cx_ = std::ceil(o.focal_px * o.max_slope) + o.matcher.disparities + o.matcher.block_size;
    cy_ = std::ceil(pi * o.focal_px) + o.matcher.block_size;
    width_ = int(2 * cx_ + 1);
    height_ = int(2 * cy_ + 1);
    const std::array<kb_sgm::Camera, 2> cams{left, right};
    for (int side = 0; side < 2; ++side) {
        map_x_[side] = cv::Mat(height_, width_, CV_32F, cv::Scalar(-1));
        map_y_[side] = map_x_[side].clone();
        model_mask_[side] = cv::Mat::zeros(height_, width_, CV_8U);
        for (int row = 0; row < height_; ++row)
            for (int col = 0; col < width_; ++col) {
                Eigen::Vector2d uv;
                if (!cams[side].project(cylinder_ray(side, col, row), uv) || uv.x() < 0 ||
                    uv.y() < 0 || uv.x() >= cams[side].width - 1 || uv.y() >= cams[side].height - 1)
                    continue;
                // float映射取整可能把最后一个亚像素推到边界，四点支持仍须成立。
                if (float(uv.x()) >= cams[side].width - 1 || float(uv.y()) >= cams[side].height - 1)
                    continue;
                map_x_[side].at<float>(row, col) = float(uv.x());
                map_y_[side].at<float>(row, col) = float(uv.y());
                model_mask_[side].at<unsigned char>(row, col) = 255;
            }
    }
}
Eigen::Vector3d KbCylinderRig::cylinder_ray(int side, double x, double y) const {
    const double u = (x - cx_) / options_.focal_px, phi = (y - cy_) / options_.focal_px;
    return rectified_from_camera_.at(side).transpose() *
           Eigen::Vector3d(u, std::sin(phi), std::cos(phi));
}
bool KbCylinderRig::to_cylinder(int side, const Eigen::Vector3d &ray,
                                Eigen::Vector2d &pixel) const {
    if (!ray.allFinite() || ray.norm() < 1e-12)
        return false;
    const Eigen::Vector3d p = rectified_from_camera_.at(side) * ray;
    const double rho = std::hypot(p.y(), p.z());
    if (rho < 1e-12 || std::abs(p.x() / rho) > options_.max_slope)
        return false;
    pixel = {cx_ + options_.focal_px * p.x() / rho,
             cy_ + options_.focal_px * std::atan2(p.y(), p.z())};
    return true;
}
Eigen::Vector3d KbCylinderRig::point_from_disparity(int side, const Eigen::Vector2d &pixel,
                                                    double d) const {
    if (!pixel.allFinite() || !std::isfinite(d) || d <= 0)
        throw std::invalid_argument("Expected finite pixel and positive cylindrical disparity");
    return cylinder_ray(side, pixel.x(), pixel.y()) * (options_.focal_px * baseline_ / d);
}

CustomSgbmKb::CustomSgbmKb(kb_sgm::Camera left, kb_sgm::Camera right, Eigen::Isometry3d t,
                           KbCylinderOptions o)
    : cameras_{left, right}, right_from_left_(t), options_(o), rig_(left, right, t, o) {
    for (int side = 0; side < 2; ++side) {
        auto config = o.matcher;
        if (side)
            config.minimum_disparity = -config.disparities;
        if(o.backend==KbSgbmBackend::CustomV24)
            matchers_[side] = std::make_unique<CustomSgbm>(config);
        else
            opencv_matchers_[side]=cv::StereoSGBM::create(config.minimum_disparity,
                config.disparities,config.block_size,config.p1,config.p2,1,
                config.prefilter_cap,config.uniqueness,config.speckle_size,
                config.speckle_range,cv::StereoSGBM::MODE_SGBM_3WAY);
        const auto &c = cameras_[side];
        raw_model_support_[side] = cv::Mat::zeros(c.height, c.width, CV_8U);
        const double t2 = c.max_theta * c.max_theta;
        const double max_radius =
            c.max_theta * (1 + t2 * (c.k[0] + t2 * (c.k[1] + t2 * (c.k[2] + t2 * c.k[3]))));
        // Camera已证明该角域严格单调，原图模型域可直接用半径检查而无需逐点求逆。
        for (int y = 0; y < c.height; ++y)
            for (int x = 0; x < c.width; ++x)
                if (std::hypot((x - c.cx) / c.fx, (y - c.cy) / c.fy) <= max_radius)
                    raw_model_support_[side].at<unsigned char>(y, x) = 255;
    }
}
KbCustomResult CustomSgbmKb::compute(const cv::Mat &left, const cv::Mat &right, const cv::Mat &lm,
                                     const cv::Mat &rm) {
    const auto start = std::chrono::steady_clock::now();
    KbCustomResult result;
    const std::array<cv::Mat, 2> inputs{left, right}, masks{lm, rm};
    std::array<cv::Mat, 2> texture_support;
    for (int side = 0; side < 2; ++side) {
        const auto &camera = cameras_[side];
        const auto size = cv::Size(camera.width, camera.height);
        if (inputs[side].size() != size || inputs[side].type() != CV_8UC1 ||
            (!masks[side].empty() && (masks[side].size() != size || masks[side].type() != CV_8UC1)))
            throw std::invalid_argument("Expected calibrated Gray8 input and optional Gray8 mask");
        cv::Mat raw_support = raw_model_support_[side].clone();
        if (!masks[side].empty()) {
            cv::Mat valid;
            cv::compare(masks[side], 0, valid, cv::CMP_GT);
            raw_support &= valid;
        }
        const cv::Size block(options_.matcher.block_size, options_.matcher.block_size);
        cv::erode(raw_support, raw_support, cv::Mat::ones(block, CV_8U), cv::Point(-1, -1), 1,
                  cv::BORDER_CONSTANT, 0);
        cv::Mat mean, square_mean, variance;
        cv::boxFilter(inputs[side], mean, CV_64F, block, cv::Point(-1, -1), true,
                      cv::BORDER_REFLECT_101);
        cv::sqrBoxFilter(inputs[side], square_mean, CV_64F, block, cv::Point(-1, -1), true,
                         cv::BORDER_REFLECT_101);
        variance = square_mean - mean.mul(mean);
        cv::compare(variance, options_.min_texture_std * options_.min_texture_std,
                    texture_support[side], cv::CMP_GE);
        texture_support[side] &= raw_support;
        // 按映射坐标的floor核对四个采样点，不能用最近邻mask代替双线性支持。
        result.cylinder_support[side] = rig_.model_mask(side).clone();
        if (!masks[side].empty())
            for (int y = 0; y < rig_.height(); ++y)
                for (int x = 0; x < rig_.width(); ++x) {
                    auto &valid = result.cylinder_support[side].at<unsigned char>(y, x);
                    if (!valid)
                        continue;
                    const int u = int(std::floor(rig_.map_x(side).at<float>(y, x)));
                    const int v = int(std::floor(rig_.map_y(side).at<float>(y, x)));
                    for (int j = 0; j < 4; ++j)
                        if (!masks[side].at<unsigned char>(v + j / 2, u + j % 2))
                            valid = 0;
                }
        cv::remap(inputs[side], result.cylinder_gray[side], rig_.map_x(side), rig_.map_y(side),
                  cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
        result.cylinder_gray[side].setTo(0, result.cylinder_support[side] == 0);
        cv::erode(
            result.cylinder_support[side], result.cylinder_support[side],
            // BT梯度及半像素区间比块窗口额外需要横向2、纵向1像素。
            cv::Mat::ones(options_.matcher.block_size + 2, options_.matcher.block_size + 4, CV_8U),
            cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, 0);
    }
    const auto match_start = std::chrono::steady_clock::now();
    for (int side = 0; side < 2; ++side) {
        if(options_.backend==KbSgbmBackend::CustomV24)
            matchers_[side]->compute(result.cylinder_gray[side],result.cylinder_gray[1-side],result.cylinder_disparity[side]);
        else
            opencv_matchers_[side]->compute(result.cylinder_gray[side],result.cylinder_gray[1-side],result.cylinder_disparity[side]);
    }
    result.matching_ms = elapsed(match_start);
    std::array<kb_sgm::RangeImage *, 2> depth{&result.depth.left, &result.depth.right};
    const double min_sine = std::sin(options_.min_angle_deg * pi / 180);
    for (int side = 0; side < 2; ++side) {
        auto &r = *depth[side];
        r = empty_range(cameras_[side]);
        const Eigen::Isometry3d t = side ? right_from_left_.inverse() : right_from_left_;
        for (int y = 0; y < cameras_[side].height; ++y)
            for (int x = 0; x < cameras_[side].width; ++x) {
                if (!texture_support[side].at<unsigned char>(y, x))
                    continue;
                Eigen::Vector3d ray;
                Eigen::Vector2d uv;
                double d;
                if (!cameras_[side].unproject(x, y, ray) || !rig_.to_cylinder(side, ray, uv) ||
                    !sample_disparity(result.cylinder_disparity[side],
                                      result.cylinder_support[side], uv, side ? -1 : 1, options_,
                                      d))
                    continue;
                // 目标完整窗口也必须有效；无效黑边不能被解释成可靠深度。
                const Eigen::Vector2d other(uv.x() + (side ? d : -d), uv.y());
                const int ox = int(std::floor(other.x())), oy = int(std::floor(other.y()));
                if (ox < 0 || oy < 0 || ox >= rig_.width() - 1 || oy >= rig_.height() - 1)
                    continue;
                bool supported = true;
                for (int j = 0; j < 4; ++j)
                    supported &= result.cylinder_support[1 - side].at<unsigned char>(
                                     oy + j / 2, ox + j % 2) != 0;
                if (!supported)
                    continue;
                const Eigen::Vector3d p = rig_.point_from_disparity(side, uv, d);
                const double range = p.norm();
                const Eigen::Vector3d rotated = t.linear() * p, target = rotated + t.translation();
                const double sine = rotated.cross(target).norm() / (rotated.norm() * target.norm());
                if (!std::isfinite(range) || range < options_.min_range_m ||
                    range > options_.max_range_m || !std::isfinite(sine) || sine < min_sine)
                    continue;
                // 原图低纹理必须拒绝，不能用柱面黑边造成的虚假纹理代替。
                Eigen::Vector2d target_uv;
                if (!cameras_[1 - side].project(target, target_uv))
                    continue;
                const int tx = int(std::floor(target_uv.x())), ty = int(std::floor(target_uv.y()));
                if (tx < 0 || ty < 0 || tx >= cameras_[1 - side].width - 1 ||
                    ty >= cameras_[1 - side].height - 1)
                    continue;
                bool textured = true;
                for (int j = 0; j < 4; ++j)
                    textured &=
                        texture_support[1 - side].at<unsigned char>(ty + j / 2, tx + j % 2) != 0;
                if (!textured)
                    continue;
                r.meters.at<float>(y, x) = float(range);
                r.valid.at<unsigned char>(y, x) = 255;
            }
        r.pre_lr = r.valid.clone();
    }
    kb_sgm::Options lr;
    lr.lr_original_px = options_.lr_original_px;
    kb_sgm::check_consistency(result.depth.left, result.depth.right, cameras_[0], cameras_[1],
                              right_from_left_, lr, options_.original_scale_x, options_.original_scale_y);
    kb_sgm::check_consistency(result.depth.right, result.depth.left, cameras_[1], cameras_[0],
                              right_from_left_.inverse(), lr, options_.original_scale_x, options_.original_scale_y);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    result.depth.points_c0 = cv::Mat(left.size(), CV_32FC3, cv::Scalar::all(nan));
    for (int side = 0; side < 2; ++side)
        depth[side]->meters.setTo(nan, depth[side]->valid == 0);
    for (int y = 0; y < left.rows; ++y)
        for (int x = 0; x < left.cols; ++x)
            if (result.depth.left.valid.at<unsigned char>(y, x)) {
                Eigen::Vector3d ray;
                cameras_[0].unproject(x, y, ray);
                const Eigen::Vector3d p = ray * result.depth.left.meters.at<float>(y, x);
                result.depth.points_c0.at<cv::Vec3f>(y, x) = {float(p.x()), float(p.y()),
                                                              float(p.z())};
            }
    result.total_ms = elapsed(start);
    return result;
}
}
