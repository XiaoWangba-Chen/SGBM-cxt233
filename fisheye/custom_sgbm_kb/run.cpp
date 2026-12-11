#include "custom_sgbm_kb.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

namespace fs = std::filesystem;
using namespace ace_unav::sensor;
namespace {
kb_sgm::Camera camera(const YAML::Node &n, int w, int h) {
    kb_sgm::Camera c{w,
                     h,
                     n["fx"].as<double>(),
                     n["fy"].as<double>(),
                     n["cx"].as<double>(),
                     n["cy"].as<double>(),
                     {},
                     2.0};
    for (int i = 0; i < 4; ++i)
        c.k[i] = n["k" + std::to_string(i + 1)].as<double>();
    c.validate();
    return c;
}
kb_sgm::Camera snapshot_camera(const YAML::Node &n) {
    if (n["model"].as<std::string>() != "KannalaBrandt" || n["distortion"].size() != 4)
        throw std::invalid_argument("Native Route B requires explicit KannalaBrandt calibration");
    kb_sgm::Camera c{n["image_width"].as<int>(),
                     n["image_height"].as<int>(),
                     n["fx"].as<double>(),
                     n["fy"].as<double>(),
                     n["cx"].as<double>(),
                     n["cy"].as<double>(),
                     {},
                     2.0};
    for (int i = 0; i < 4; ++i)
        c.k[i] = n["distortion"][i].as<double>();
    c.validate();
    return c;
}
Eigen::Isometry3d extrinsic(const YAML::Node &n, int side) {
    auto t = Eigen::Isometry3d::Identity();
    auto r = n["R_BC" + std::to_string(side)], p = n["p_BC" + std::to_string(side)];
    for (int j = 0; j < 3; ++j) {
        t.translation()[j] = p[j].as<double>();
        for (int k = 0; k < 3; ++k)
            t.linear()(j, k) = r[j * 3 + k].as<double>();
    }
    return t;
}
void save(const fs::path &p, const cv::Mat &image) {
    if (!cv::imwrite(p.string(), image))
        throw std::runtime_error("Failed writing " + p.string());
}
void cloud(const fs::path &p, const KbCustomResult &r, const cv::Mat &gray) {
    const auto &depth = r.depth.left;
    int count = cv::countNonZero(depth.valid);
    std::ofstream f(p, std::ios::binary);
    f << "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 "
         "1\nWIDTH "
      << count << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS " << count << "\nDATA binary\n";
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            if (depth.valid.at<unsigned char>(y, x)) {
                auto pt = r.depth.points_c0.at<cv::Vec3f>(y, x);
                const std::uint32_t g = gray.at<unsigned char>(y, x), rgb = g * 0x010101u;
                f.write(reinterpret_cast<const char *>(pt.val), 12);
                f.write(reinterpret_cast<const char *>(&rgb), 4);
            }
    if (!f)
        throw std::runtime_error("PCD write failure");
}
}
int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("Usage: custom_sgbm_kb_run JOB.yaml NEW_OUTPUT");
        cv::setNumThreads(1);
        const auto job = YAML::LoadFile(argv[1]);
        const fs::path out = fs::absolute(argv[2]);
        if (fs::exists(out))
            throw std::invalid_argument("Output exists; choose a new directory");
        const auto c = YAML::LoadFile(job["calibration"].as<std::string>());
        std::array<kb_sgm::Camera, 2> cams;
        if (c["camera0"] && c["camera1"]) {
            cams = {snapshot_camera(c["camera0"]), snapshot_camera(c["camera1"])};
        } else {
            const auto s = YAML::LoadFile(job["sensors"].as<std::string>())["stereo"];
            const int w = s["width"].as<int>(), h = s["height"].as<int>();
            cams = {camera(s["preprocessing"]["camera0"], w, h),
                    camera(s["preprocessing"]["camera1"], w, h)};
        }
        KbCylinderOptions options;
        const auto a = job["adapter"];
        if (a) {
            const std::vector<std::string> allowed{"kernel",
                                                   "focal_px",
                                                   "max_slope",
                                                   "min_range_m",
                                                   "max_range_m",
                                                   "disparities",
                                                   "min_angle_deg",
                                                   "lr_original_px",
                                                   "interpolation_spread_px",
                                                   "block_size",
                                                   "p1",
                                                   "p2",
                                                   "uniqueness",
                                                   "speckle_size",
                                                   "speckle_range",
                                                   "min_texture_std"};
            if (!a.IsMap())
                throw std::invalid_argument("adapter options must be a map");
            for (const auto &entry : a)
                if (std::find(allowed.begin(), allowed.end(), entry.first.as<std::string>()) ==
                    allowed.end())
                    throw std::invalid_argument("Unknown adapter option: " +
                                                entry.first.as<std::string>());
            if (a["focal_px"])
                options.focal_px = a["focal_px"].as<double>();
            if (a["max_slope"])
                options.max_slope = a["max_slope"].as<double>();
            if (a["min_range_m"])
                options.min_range_m = a["min_range_m"].as<double>();
            if (a["max_range_m"])
                options.max_range_m = a["max_range_m"].as<double>();
            if (a["disparities"])
                options.matcher.disparities = a["disparities"].as<int>();
            if (a["min_angle_deg"])
                options.min_angle_deg = a["min_angle_deg"].as<double>();
            if (a["lr_original_px"])
                options.lr_original_px = a["lr_original_px"].as<double>();
            if (a["interpolation_spread_px"])
                options.interpolation_spread_px = a["interpolation_spread_px"].as<double>();
            if (a["block_size"])
                options.matcher.block_size = a["block_size"].as<int>();
            if (a["p1"])
                options.matcher.p1 = a["p1"].as<int>();
            if (a["p2"])
                options.matcher.p2 = a["p2"].as<int>();
            if (a["uniqueness"])
                options.matcher.uniqueness = a["uniqueness"].as<int>();
            if (a["speckle_size"])
                options.matcher.speckle_size = a["speckle_size"].as<int>();
            if (a["speckle_range"])
                options.matcher.speckle_range = a["speckle_range"].as<int>();
            if (a["min_texture_std"])
                options.min_texture_std = a["min_texture_std"].as<double>();
        }
        const std::string kernel = a && a["kernel"] ? a["kernel"].as<std::string>() : "auto";
        if (kernel == "scalar")
            options.matcher.kernel = SgmKernel::Scalar;
        else if (kernel == "avx2")
            options.matcher.kernel = SgmKernel::Avx2;
        else if (kernel == "gpu_stream") {
            options.matcher.kernel = SgmKernel::OpenClSgmStreaming;
            options.matcher.streaming_tile = 32;
            options.matcher.streaming_ring = true;
            options.matcher.share_opencl_workspace = true;
        } else if (kernel != "auto")
            throw std::invalid_argument("Unknown adapter kernel");
        CustomSgbmKb matcher(cams[0], cams[1], extrinsic(c, 1).inverse() * extrinsic(c, 0),
                             options);
        std::array<cv::Mat, 2> gray, mask;
        for (int i = 0; i < 2; ++i) {
            gray[i] = cv::imread(job[i ? "right" : "left"].as<std::string>(), cv::IMREAD_UNCHANGED);
            const auto key = i ? "mask_right" : "mask_left";
            if (job[key]) {
                mask[i] = cv::imread(job[key].as<std::string>(), cv::IMREAD_UNCHANGED);
                if (mask[i].empty())
                    throw std::invalid_argument("Cannot read mask");
            }
        }
        auto result = matcher.compute(gray[0], gray[1], mask[0], mask[1]);
        fs::create_directories(out);
        std::ofstream(out / "job.yaml") << job;
        for (int side = 0; side < 2; ++side) {
            const std::string name = side ? "right" : "left";
            const auto &r = side ? result.depth.right : result.depth.left;
            save(out / (name + "-range.tiff"), r.meters);
            save(out / (name + "-valid.png"), r.valid);
            save(out / (name + "-pre-lr.png"), r.pre_lr);
            save(out / (name + "-lr-error.tiff"), r.lr_error);
            save(out / (name + "-cylinder.png"), result.cylinder_gray[side]);
            save(out / (name + "-cylinder-support.png"), result.cylinder_support[side]);
            cv::Mat d;
            result.cylinder_disparity[side].convertTo(d, CV_32F, side ? -1. / 16 : 1. / 16);
            save(out / (name + "-cylinder-disparity.tiff"), d);
        }
        cloud(out / "c0-gray.pcd", result, gray[0]);
        YAML::Node summary;
        summary["matcher"] = matcher.matcher_name();
        summary["kernel"] = kernel;
        summary["cpu_avx2_available"] = CustomSgbm::avx2_available();
        summary["cpu_neon_available"] = CustomSgbm::neon_available();
        summary["cylinder_width"] = matcher.rig().width();
        summary["cylinder_height"] = matcher.rig().height();
        summary["cylinder_focal_px"] = options.focal_px;
        summary["max_slope"] = options.max_slope;
        summary["disparities"] = options.matcher.disparities;
        summary["range_min_m"] = options.min_range_m;
        summary["range_max_m"] = options.max_range_m;
        summary["min_angle_deg"] = options.min_angle_deg;
        summary["min_texture_std"] = options.min_texture_std;
        summary["lr_original_px"] = options.lr_original_px;
        summary["baseline_m"] = matcher.rig().baseline_m();
        summary["left_pre_lr"] = cv::countNonZero(result.depth.left.pre_lr);
        summary["left_valid"] = cv::countNonZero(result.depth.left.valid);
        summary["right_valid"] = cv::countNonZero(result.depth.right.valid);
        summary["matching_ms"] = result.matching_ms;
        summary["total_ms"] = result.total_ms;
        summary["confidence"] =
            "not exposed: V2.4 does not provide calibrated continuous confidence";
        std::ofstream(out / "summary.yaml") << summary;
        std::cout << summary << std::endl;
    } catch (const std::exception &e) {
        std::cerr << "custom_sgbm_kb_run: " << e.what() << '\n';
        return 1;
    }
}
