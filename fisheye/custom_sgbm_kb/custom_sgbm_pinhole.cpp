#include "custom_sgbm_pinhole.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace ace_unav::sensor {
namespace {
cv::Mat matrix(const Eigen::Matrix3d &m) {
    cv::Mat out(3, 3, CV_64F);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
            out.at<double>(y, x) = m(y, x);
    return out;
}
cv::Mat texture(const cv::Mat &im, int block, double threshold) {
    cv::Mat mean, square, v, valid;
    cv::boxFilter(im, mean, CV_64F, {block, block}, {-1, -1}, true, cv::BORDER_REFLECT_101);
    cv::sqrBoxFilter(im, square, CV_64F, {block, block}, {-1, -1}, true, cv::BORDER_REFLECT_101);
    v = square - mean.mul(mean);
    cv::compare(v, threshold * threshold, valid, cv::CMP_GE);
    const int r = block / 2;
    valid.rowRange(0, r).setTo(0);
    valid.rowRange(im.rows - r, im.rows).setTo(0);
    valid.colRange(0, r).setTo(0);
    valid.colRange(im.cols - r, im.cols).setTo(0);
    return valid;
}
bool disparity(const cv::Mat &d, const cv::Mat &mask, Eigen::Vector2d uv, int sign,
               const KbCylinderOptions &o, double &value) {
    if (!uv.allFinite() || uv.x() < 0 || uv.y() < 0 || uv.x() >= d.cols - 1 || uv.y() >= d.rows - 1)
        return false;
    const int x = int(uv.x()), y = int(uv.y());
    double a[4];
    for (int j = 0; j < 4; ++j) {
        if (!mask.at<unsigned char>(y + j / 2, x + j % 2))
            return false;
        a[j] = sign * d.at<short>(y + j / 2, x + j % 2) / 16.;
        if (a[j] <= 0 || a[j] >= o.matcher.disparities - 1)
            return false;
    }
    if (*std::max_element(a, a + 4) - *std::min_element(a, a + 4) > o.interpolation_spread_px)
        return false;
    const double u = uv.x() - x, v = uv.y() - y;
    value = (1 - v) * ((1 - u) * a[0] + u * a[1]) + v * ((1 - u) * a[2] + u * a[3]);
    return true;
}
bool supported(const cv::Mat &mask, double u, double v) {
    if (!std::isfinite(u) || !std::isfinite(v) || u < 0 || v < 0 || u >= mask.cols - 1 ||
        v >= mask.rows - 1)
        return false;
    const int x = int(u), y = int(v);
    for (int j = 0; j < 4; ++j)
        if (!mask.at<unsigned char>(y + j / 2, x + j % 2))
            return false;
    return true;
}
}
CustomSgbmPinhole::CustomSgbmPinhole(kb_sgm::Camera left, kb_sgm::Camera right, Eigen::Isometry3d t,
                                     KbCylinderOptions o)
    : cameras_{left, right}, right_from_left_(t), options_(o) {
    o.validate();
    left.validate();
    right.validate();
    if (left.width != right.width || left.height != right.height || !t.matrix().allFinite() ||
        !t.linear().isUnitary(1e-8) || std::abs(t.linear().determinant() - 1) > 1e-8 ||
        t.translation().norm() < 1e-6)
        throw std::invalid_argument("Invalid pinhole reference stereo rig");
    focal_ = width_ / (2 * std::tan(55 * 3.14159265358979323846 / 180));
    std::array<cv::Mat, 2> k, d, r, p;
    for (int i = 0; i < 2; ++i) {
        const auto &c = cameras_[i];
        k[i] = (cv::Mat_<double>(3, 3) << c.fx, 0, c.cx, 0, c.fy, c.cy, 0, 0, 1);
        d[i] = (cv::Mat_<double>(1, 4) << c.k[0], c.k[1], c.k[2], c.k[3]);
    }
    cv::Mat tr = (cv::Mat_<double>(3, 1) << t.translation().x(), t.translation().y(),
                  t.translation().z()),
            q;
    cv::fisheye::stereoRectify(k[0], d[0], k[1], d[1], {left.width, left.height},
                               matrix(t.linear()), tr, r[0], r[1], p[0], p[1], q,
                               cv::CALIB_ZERO_DISPARITY);
    const cv::Mat projection = (cv::Mat_<double>(3, 3) << focal_, 0, (width_ - 1) / 2., 0, focal_,
                                (height_ - 1) / 2., 0, 0, 1);
    cv::Mat rect_t = r[1] * tr;
    baseline_ = -rect_t.at<double>(0);
    if (baseline_ <= 0)
        throw std::invalid_argument("Reference requires positive horizontal baseline");
    for (int side = 0; side < 2; ++side) {
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                rectified_from_camera_[side](y, x) = r[side].at<double>(y, x);
        cv::fisheye::initUndistortRectifyMap(k[side], d[side], r[side], projection,
                                             {width_, height_}, CV_32FC1, map_x_[side],
                                             map_y_[side]);
        support_[side] = cv::Mat::zeros(height_, width_, CV_8U);
        for (int y = 0; y < height_; ++y)
            for (int x = 0; x < width_; ++x) {
                const float u = map_x_[side].at<float>(y, x), v = map_y_[side].at<float>(y, x);
                if (std::isfinite(u) && std::isfinite(v) && u >= 0 && v >= 0 &&
                    u < cameras_[side].width - 1 && v < cameras_[side].height - 1)
                    support_[side].at<unsigned char>(y, x) = 255;
            }
        cv::erode(support_[side], support_[side],
                  cv::Mat::ones(o.matcher.block_size + 2, o.matcher.block_size + 4, CV_8U),
                  {-1, -1}, 1, cv::BORDER_CONSTANT, 0);
        auto config = o.matcher;
        if (side)
            config.minimum_disparity = -config.disparities;
        matchers_[side] = std::make_unique<CustomSgbm>(config);
    }
}
kb_sgm::StereoResult CustomSgbmPinhole::compute(const cv::Mat &left, const cv::Mat &right) {
    const std::array<cv::Mat, 2> images{left, right};
    std::array<cv::Mat, 2> rectified, disp, tex;
    for (int side = 0; side < 2; ++side) {
        if (images[side].type() != CV_8UC1 ||
            images[side].size() != cv::Size(cameras_[side].width, cameras_[side].height))
            throw std::invalid_argument("Reference expects calibrated Gray8 inputs");
        cv::remap(images[side], rectified[side], map_x_[side], map_y_[side], cv::INTER_LINEAR,
                  cv::BORDER_CONSTANT, 0);
        tex[side] = texture(images[side], options_.matcher.block_size, options_.min_texture_std);
    }
    for (int side = 0; side < 2; ++side)
        matchers_[side]->compute(rectified[side], rectified[1 - side], disp[side]);
    kb_sgm::StereoResult result;
    std::array<kb_sgm::RangeImage *, 2> output{&result.left, &result.right};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int side = 0; side < 2; ++side) {
        auto &o = *output[side];
        const auto &c = cameras_[side];
        const cv::Size size(c.width, c.height);
        o = {cv::Mat(size, CV_32F, cv::Scalar(nan)),
             cv::Mat::zeros(size, CV_8U),
             cv::Mat::zeros(size, CV_32F),
             cv::Mat(size, CV_32F, cv::Scalar(nan)),
             {}};
        const Eigen::Isometry3d t = side ? right_from_left_.inverse() : right_from_left_;
        for (int y = 0; y < c.height; ++y)
            for (int x = 0; x < c.width; ++x) {
                if (!tex[side].at<unsigned char>(y, x))
                    continue;
                Eigen::Vector3d ray;
                if (!c.unproject(x, y, ray))
                    continue;
                const Eigen::Vector3d qr = rectified_from_camera_[side] * ray;
                if (qr.z() <= 0)
                    continue;
                Eigen::Vector2d uv(focal_ * qr.x() / qr.z() + (width_ - 1) / 2.,
                                   focal_ * qr.y() / qr.z() + (height_ - 1) / 2.);
                double d;
                if (!disparity(disp[side], support_[side], uv, side ? -1 : 1, options_, d) ||
                    !supported(support_[1 - side], uv.x() + (side ? d : -d), uv.y()))
                    continue;
                const double z = focal_ * baseline_ / d;
                const Eigen::Vector3d p =
                    rectified_from_camera_[side].transpose() *
                    Eigen::Vector3d((uv.x() - (width_ - 1) / 2.) * z / focal_,
                                    (uv.y() - (height_ - 1) / 2.) * z / focal_, z);
                const double range = p.norm();
                const Eigen::Vector3d rotated = t.linear() * p, target = rotated + t.translation();
                const double sine = rotated.cross(target).norm() / (rotated.norm() * target.norm());
                if (!std::isfinite(range) || range < options_.min_range_m ||
                    range > options_.max_range_m || !std::isfinite(sine) ||
                    sine < std::sin(options_.min_angle_deg * 3.14159265358979323846 / 180))
                    continue;
                Eigen::Vector2d target_uv;
                if (!cameras_[1 - side].project(target, target_uv) ||
                    !supported(tex[1 - side], target_uv.x(), target_uv.y()))
                    continue;
                o.valid.at<unsigned char>(y, x) = 255;
                o.meters.at<float>(y, x) = float(range);
            }
        o.pre_lr = o.valid.clone();
    }
    kb_sgm::Options lr;
    lr.lr_original_px = options_.lr_original_px;
    kb_sgm::check_consistency(result.left, result.right, cameras_[0], cameras_[1], right_from_left_,
                              lr, 1, 1);
    kb_sgm::check_consistency(result.right, result.left, cameras_[1], cameras_[0],
                              right_from_left_.inverse(), lr, 1, 1);
    result.left.meters.setTo(nan, result.left.valid == 0);
    result.right.meters.setTo(nan, result.right.valid == 0);
    result.points_c0 = cv::Mat(left.size(), CV_32FC3, cv::Scalar::all(nan));
    for (int y = 0; y < left.rows; ++y)
        for (int x = 0; x < left.cols; ++x)
            if (result.left.valid.at<unsigned char>(y, x)) {
                Eigen::Vector3d ray;
                cameras_[0].unproject(x, y, ray);
                const Eigen::Vector3d p = ray * result.left.meters.at<float>(y, x);
                result.points_c0.at<cv::Vec3f>(y, x) = {float(p.x()), float(p.y()), float(p.z())};
            }
    return result;
}
}
