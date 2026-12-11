#include "custom_sgbm_kb.hpp"
#include "custom_sgbm_pinhole.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ace_unav::sensor;
namespace {
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Expected explicit invalid-argument rejection");
}
kb_sgm::Camera camera() { return {256, 256, 96, 96, 127.5, 127.5, {}, 2.0}; }
// 独立等距逆投影与解析房间求交；不调用被测Camera::unproject生成真值。
void render(const kb_sgm::Camera &c, Eigen::Vector3d center, cv::Mat &gray, cv::Mat &truth) {
    gray = cv::Mat::zeros(c.height, c.width, CV_8U);
    truth = cv::Mat(c.height, c.width, CV_32F, cv::Scalar(NAN));
    for (int y = 0; y < c.height; ++y)
        for (int x = 0; x < c.width; ++x) {
            const double a = (x - c.cx) / c.fx, b = (y - c.cy) / c.fy, theta = std::hypot(a, b);
            if (theta > 2)
                continue;
            const double scale = theta < 1e-10 ? 1 : std::sin(theta) / theta;
            const Eigen::Vector3d ray(a * scale, b * scale, std::cos(theta));
            double range = 100;
            int face = -1;
            for (int axis = 0; axis < 3; ++axis)
                for (double wall : {-2., 2.}) {
                    const double t = (wall - center[axis]) / ray[axis];
                    if (std::isfinite(t) && t > 0 && t < range) {
                        range = t;
                        face = axis;
                    }
                }
            const auto p = center + range * ray;
            const double u = p[(face + 1) % 3], v = p[(face + 2) % 3];
            const double texture = 128 + 34 * std::sin(17 * u + 7 * v) +
                                   30 * std::sin(9 * u - 21 * v) + 22 * std::cos(31 * u + 25 * v);
            gray.at<unsigned char>(y, x) =
                static_cast<unsigned char>(std::clamp(texture, 0., 255.));
            truth.at<float>(y, x) = float(range);
        }
}
void geometry() {
    auto c = camera();
    KbCylinderOptions o;
    o.focal_px = 32;
    o.max_slope = 6;
    o.matcher.disparities = 128;
    Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
    t.linear() =
        Eigen::AngleAxisd(.12, Eigen::Vector3d(.2, .7, .3).normalized()).toRotationMatrix();
    t.translation() = Eigen::Vector3d(-0.15, .007, -.004);
    KbCylinderRig rig(c, c, t, o);
    int checked = 0, negative_z = 0;
    for (int y = 3; y < c.height; y += 7)
        for (int x = 3; x < c.width; x += 7) {
            Eigen::Vector3d ray;
            if (!c.unproject(x, y, ray))
                continue;
            const Eigen::Vector3d p = ray * 2.1, q = t * p;
            Eigen::Vector2d a, b;
            if (!rig.to_cylinder(0, p, a) || !rig.to_cylinder(1, q, b))
                continue;
            require(std::abs(a.y() - b.y()) < 1e-9, "Cylindrical epipolar rows differ");
            require(a.x() > b.x(), "Expected positive left disparity");
            const auto recovered = rig.point_from_disparity(0, a, a.x() - b.x());
            require((recovered - p).norm() < 1e-9, "Cylindrical range recovery incorrect");
            require((rig.point_from_disparity(1, b, a.x() - b.x()) - q).norm() < 1e-9,
                    "Right range recovery incorrect");
            ++checked;
            negative_z += p.z() < 0;
        }
    require(checked > 500 && negative_z > 20, "Wide-angle negative-Z geometry untested");
    rejects([&] {
        auto bad = o;
        bad.focal_px = NAN;
        bad.validate();
    });
    rejects([&] {
        auto bad = o;
        bad.matcher.minimum_disparity = -1;
        bad.validate();
    });
    rejects([&] {
        auto bad = t;
        bad.linear()(0, 0) += .1;
        KbCylinderRig r(c, c, bad, o);
    });
    rejects([&] { KbCylinderRig r(c, c, Eigen::Isometry3d::Identity(), o); });
    rejects([&] { rig.point_from_disparity(0, {10, 10}, NAN); });
    std::cout << "geometry: " << checked << " points, negative-Z " << negative_z << '\n';
}
void matching() {
    auto c = camera();
    KbCylinderOptions o;
    o.focal_px = 64;
    o.max_slope = 6;
    o.matcher.disparities = 128;
    o.matcher.kernel = SgmKernel::Scalar;
    Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
    t.translation().x() = -.2;
    cv::Mat left, right, truth, unused;
    render(c, Eigen::Vector3d::Zero(), left, truth);
    render(c, {.2, 0, 0}, right, unused);
    CustomSgbmKb adapter(c, c, t, o);
    auto result = adapter.compute(left, right);
    int valid = 0, accurate = 0, outside = 0, negative_z = 0;
    for (int y = 0; y < c.height; ++y)
        for (int x = 0; x < c.width; ++x)
            if (result.depth.left.valid.at<unsigned char>(y, x)) {
                const double r = result.depth.left.meters.at<float>(y, x),
                             gt = truth.at<float>(y, x);
                require(std::isfinite(r) && r >= .4 && r <= 4.5, "Invalid output range");
                require(result.depth.left.lr_error.at<float>(y, x) <= 1.50001f, "LR gate failed");
                ++valid;
                accurate += std::abs(r - gt) / gt < .1;
                Eigen::Vector3d ray;
                c.unproject(x, y, ray);
                outside += ray.z() <= 0 ||
                           std::abs(ray.x() / ray.z()) > std::tan(55 * 3.141592653589793 / 180);
                negative_z += ray.z() < 0;
            }
    std::cout << "matching: valid=" << valid << " accurate10pct=" << accurate
              << " outside110=" << outside << " negative-Z=" << negative_z << '\n';
    require(valid > 10000 && accurate > .9 * valid && outside > 100 && negative_z > 100,
            "Synthetic wide-angle matching gate failed");
    CustomSgbmPinhole pinhole(c, c, t, o);
    auto a = pinhole.compute(left, right);
    int a_valid = 0, a_accurate = 0;
    for (int y = 0; y < c.height; ++y)
        for (int x = 0; x < c.width; ++x)
            if (a.left.valid.at<unsigned char>(y, x)) {
                ++a_valid;
                const double r = a.left.meters.at<float>(y, x), gt = truth.at<float>(y, x);
                a_accurate += std::abs(r - gt) / gt < .1;
            }
    std::cout << "pinhole A: valid=" << a_valid << " accurate10pct=" << a_accurate << '\n';
    require(a_valid > 5000 && a_accurate > .95 * a_valid,
            "Route A synthetic known-depth gate failed");
    auto again = adapter.compute(left, right);
    require(cv::countNonZero(result.depth.left.valid != again.depth.left.valid) == 0,
            "Repeated calls not deterministic");
    require(cv::norm(result.depth.left.meters, again.depth.left.meters, cv::NORM_INF,
                     result.depth.left.valid) == 0,
            "Repeated ranges differ");
    const cv::Mat zero = cv::Mat::zeros(left.size(), CV_8U);
    auto masked = adapter.compute(left, right, zero, zero);
    require(cv::countNonZero(masked.depth.left.valid) == 0 &&
                cv::countNonZero(masked.depth.right.valid) == 0,
            "Masked pixels emitted depth");
    cv::Mat partial(left.size(), CV_8U, cv::Scalar(255));
    partial(cv::Rect(0, 0, 45, partial.rows)).setTo(0);
    auto excluded = adapter.compute(left, right, partial, partial);
    require(cv::countNonZero(excluded.depth.left.valid(cv::Rect(0, 0, 45, left.rows))) == 0,
            "Excluded strip emitted depth");
    auto changed_left = left.clone(), changed_right = right.clone();
    changed_left.setTo(255, partial == 0);
    changed_right.setTo(0, partial == 0);
    auto changed = adapter.compute(changed_left, changed_right, partial, partial);
    require(cv::countNonZero(excluded.depth.left.valid != changed.depth.left.valid) == 0 &&
                cv::norm(excluded.depth.left.meters, changed.depth.left.meters, cv::NORM_INF,
                         excluded.depth.left.valid) == 0,
            "Masked source intensities influenced output");
    const cv::Mat flat(left.size(), CV_8U, cv::Scalar(128));
    auto empty = adapter.compute(flat, flat);
    require(cv::countNonZero(empty.depth.left.valid) == 0, "Textureless images emitted depth");
    rejects([&] { adapter.compute(cv::Mat(10, 10, CV_8U), right); });
}
void opencv_backend() {
    auto c=camera();KbCylinderOptions o;o.max_slope=6;o.matcher.disparities=128;
    Eigen::Isometry3d t=Eigen::Isometry3d::Identity();t.translation().x()=-.2;
    cv::Mat left,right,truth,unused;render(c,Eigen::Vector3d::Zero(),left,truth);render(c,{.2,0,0},right,unused);
    o.backend=KbSgbmBackend::OpenCv;CustomSgbmKb adapter(c,c,t,o);auto a=adapter.compute(left,right);
    int accepted=cv::countNonZero(a.depth.left.valid);require(accepted>1000,"OpenCV Route B test has no useful depth");
    for(int side=0;side<2;++side) {
        auto direct=cv::StereoSGBM::create(side?-o.matcher.disparities:0,o.matcher.disparities,
            o.matcher.block_size,o.matcher.p1,o.matcher.p2,1,o.matcher.prefilter_cap,
            o.matcher.uniqueness,o.matcher.speckle_size,o.matcher.speckle_range,cv::StereoSGBM::MODE_SGBM_3WAY);
        cv::Mat d;direct->compute(a.cylinder_gray[side],a.cylinder_gray[1-side],d);
        require(cv::countNonZero(d!=a.cylinder_disparity[side])==0,"OpenCV backend differs from explicit independent API call");
    }
    auto custom_options=o;custom_options.backend=KbSgbmBackend::CustomV24;
    CustomSgbmKb custom(c,c,t,custom_options);auto b=custom.compute(left,right);
    for(int side=0;side<2;++side) {
        require(cv::countNonZero(a.cylinder_gray[side]!=b.cylinder_gray[side])==0,"Backends used different cylinder image");
        require(cv::countNonZero(a.cylinder_support[side]!=b.cylinder_support[side])==0,"Backends used different support");
    }
    auto strict_options=o;strict_options.original_scale_x=.5;strict_options.original_scale_y=.5;
    CustomSgbmKb strict(c,c,t,strict_options);auto d=strict.compute(left,right);
    require(cv::countNonZero(a.depth.left.pre_lr!=d.depth.left.pre_lr)==0,"Original scale changed one-way matching");
    require(cv::countNonZero(d.depth.left.valid & ~a.depth.left.valid)==0,"Stricter original-pixel LR gained points");
    for(int y=0;y<c.height;++y)for(int x=0;x<c.width;++x)
        if(std::isfinite(a.depth.left.lr_error.at<float>(y,x)))
            require(std::abs(2*a.depth.left.lr_error.at<float>(y,x)-d.depth.left.lr_error.at<float>(y,x))<1e-5,"LR original pixel scaling is wrong");
    cv::Mat flat(c.height,c.width,CV_8U,cv::Scalar(128));
    require(cv::countNonZero(adapter.compute(flat,flat).depth.left.valid)==0,"OpenCV accepted constant image");
    cv::Mat mask(c.height,c.width,CV_8U,cv::Scalar(255));mask.colRange(110,140).setTo(0);
    auto masked=adapter.compute(left,right,mask,mask);auto changed=left.clone();changed.setTo(255,mask==0);
    auto isolated=adapter.compute(changed,right,mask,mask);
    require(cv::countNonZero(masked.depth.left.valid!=isolated.depth.left.valid)==0,"OpenCV mask isolation changed validity");
    require(cv::norm(masked.depth.left.meters,isolated.depth.left.meters,cv::NORM_INF,masked.depth.left.valid)==0,"OpenCV mask isolation changed distance");
    require(cv::countNonZero(masked.depth.left.valid.colRange(110,140))==0,"OpenCV mask emitted points");
    rejects([&]{auto bad=o;bad.original_scale_x=0;bad.validate();});
    rejects([&]{auto bad=o;bad.backend=static_cast<KbSgbmBackend>(255);bad.validate();});
    std::cout<<"OpenCV common-cylinder/API/masks/scaled-LR checks: valid="<<accepted<<"\n";
}

}
int main() {
    try {
        cv::setNumThreads(1);
        geometry();
        matching();
        opencv_backend();
        std::cout << "custom V2.4 KB adapter checks passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
