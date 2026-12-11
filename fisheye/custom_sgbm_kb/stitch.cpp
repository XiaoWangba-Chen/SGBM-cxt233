#include "custom_sgbm_pinhole.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

namespace fs = std::filesystem;
using namespace ace_unav::sensor;
namespace {
kb_sgm::Camera camera(const YAML::Node &n) {
    if (n["model"].as<std::string>() != "KannalaBrandt")
        throw std::invalid_argument("KB calibration required");
    kb_sgm::Camera c{n["image_width"].as<int>(),
                     n["image_height"].as<int>(),
                     n["fx"].as<double>(),
                     n["fy"].as<double>(),
                     n["cx"].as<double>(),
                     n["cy"].as<double>(),
                     {},
                     2.};
    for (int i = 0; i < 4; ++i)
        c.k[i] = n["distortion"][i].as<double>();
    c.validate();
    return c;
}
Eigen::Isometry3d extrinsic(const YAML::Node &n, int side) {
    auto t = Eigen::Isometry3d::Identity();
    const auto r = n["R_BC" + std::to_string(side)], p = n["p_BC" + std::to_string(side)];
    for (int y = 0; y < 3; ++y) {
        t.translation()[y] = p[y].as<double>();
        for (int x = 0; x < 3; ++x)
            t.linear()(y, x) = r[y * 3 + x].as<double>();
    }
    return t;
}
std::string index_name(int i) {
    std::string s = std::to_string(i);
    return std::string(4 - s.size(), '0') + s;
}
struct Point {
        float x, y, z;
        std::uint32_t rgb, frame;
};
static_assert(sizeof(Point) == 20);
class Collector {
    public:
        Collector(fs::path out, fs::path scratch)
            : out_(std::move(out)), scratch_(std::move(scratch)) {
            fs::create_directories(out_);
            payload_.open(scratch_, std::ios::binary);
            if (!payload_)
                throw std::runtime_error("Cannot create point payload");
        }
        std::uint64_t add(int index, const kb_sgm::StereoResult &result, const cv::Mat &gray,
                          const Eigen::Isometry3d &pose) {
            const auto dir = out_ / index_name(index);
            fs::create_directory(dir);
            for (const auto &item : std::vector<std::pair<std::string, cv::Mat>>{
                     {"range.tiff", result.left.meters},
                     {"valid.png", result.left.valid},
                     {"lr-error.tiff", result.left.lr_error}})
                if (!cv::imwrite((dir / item.first).string(), item.second))
                    throw std::runtime_error("Frame output write failed");
            std::vector<Point> points;
            points.reserve(cv::countNonZero(result.left.valid));
            for (int y = 0; y < gray.rows; ++y)
                for (int x = 0; x < gray.cols; ++x)
                    if (result.left.valid.at<unsigned char>(y, x)) {
                        const auto c = result.points_c0.at<cv::Vec3f>(y, x);
                        const Eigen::Vector3d p = pose * Eigen::Vector3d(c[0], c[1], c[2]);
                        if (!p.allFinite())
                            throw std::runtime_error("Non-finite world point");
                        const std::uint32_t g = gray.at<unsigned char>(y, x);
                        points.push_back({float(p.x()), float(p.y()), float(p.z()), g * 0x010101u,
                                          std::uint32_t(index)});
                    }
            payload_.write(reinterpret_cast<const char *>(points.data()),
                           std::streamsize(points.size() * sizeof(Point)));
            if (!payload_)
                throw std::runtime_error("Point payload write failed");
            count_ += points.size();
            return points.size();
        }
        void finish() {
            payload_.close();
            std::ifstream input(scratch_, std::ios::binary);
            std::ofstream output(out_ / "world-full.pcd", std::ios::binary);
            output << "# PCD v0.7; optitrack world, meters; all accepted points from all "
                      "frames\nVERSION 0.7\nFIELDS x y z rgb frame_id\nSIZE 4 4 4 4 4\nTYPE F F F "
                      "F U\nCOUNT 1 1 1 1 1\nWIDTH "
                   << count_ << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS " << count_
                   << "\nDATA binary\n";
            output << input.rdbuf();
            if (!output)
                throw std::runtime_error("Full PCD write failed");
        }
        std::uint64_t count() const { return count_; }

    private:
        fs::path out_, scratch_;
        std::ofstream payload_;
        std::uint64_t count_{};
};
}
int main(int argc, char **argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "Usage: custom_sgbm_ab_stitch MANIFEST.yaml NEW_OUTPUT NEW_SCRATCH");
        cv::setNumThreads(1);
        const auto manifest = YAML::LoadFile(argv[1]);
        const fs::path out = fs::absolute(argv[2]), scratch = fs::absolute(argv[3]);
        if (fs::exists(out) || fs::exists(scratch))
            throw std::invalid_argument("Output and scratch must be new");
        const auto calibration = YAML::LoadFile(manifest["calibration"].as<std::string>());
        auto left = camera(calibration["camera0"]), right = camera(calibration["camera1"]);
        const Eigen::Isometry3d t = extrinsic(calibration, 1).inverse() * extrinsic(calibration, 0);
        const auto frames = manifest["frames"];
        if (!frames.IsSequence() || frames.size() != 436)
            throw std::invalid_argument("Expected all 436 stereo pairs");
        KbCylinderOptions options;
        const auto kernel = manifest["kernel"].as<std::string>();
        if (kernel == "gpu_stream") {
            options.matcher.kernel = SgmKernel::OpenClSgmStreaming;
            options.matcher.streaming_tile = 32;
            options.matcher.streaming_ring = true;
            options.matcher.share_opencl_workspace = true;
        } else if (kernel != "auto")
            throw std::invalid_argument("Expected gpu_stream or auto");
        auto a_options = options;
        a_options.matcher.disparities = 128;
        CustomSgbmPinhole route_a(left, right, t, a_options);
        CustomSgbmKb route_b(left, right, t, options);
        fs::create_directory(out);
        fs::create_directory(scratch);
        std::ofstream(out / "manifest.yaml") << manifest;
        Collector a(out / "route-a", scratch / "route-a.bin"),
            b(out / "route-b", scratch / "route-b.bin");
        std::ofstream csv(out / "frames.csv");
        csv << "index,timestamp_ns,pose_source,a_points,b_points,a_ms,b_ms\n";
        int sequence = 0, mocap = 0, pnp = 0;
        std::int64_t previous_stamp = 0;
        double total_a = 0, total_b = 0;
        for (const auto &frame : frames) {
            const int index = frame["index"].as<int>();
            const auto stamp = frame["timestamp_ns"].as<std::int64_t>();
            if (index != sequence++ || stamp <= previous_stamp)
                throw std::invalid_argument("Incomplete or unordered frame sequence");
            previous_stamp = stamp;
            const auto source = frame["pose_source"].as<std::string>();
            if (source == "calibrated_mocap_interpolation")
                ++mocap;
            else if (source == "stereo_pnp_to_frame_6")
                ++pnp;
            else
                throw std::invalid_argument("Unknown pose source");
            Eigen::Isometry3d pose;
            for (int y = 0; y < 4; ++y)
                for (int x = 0; x < 4; ++x)
                    pose.matrix()(y, x) = frame["camera_to_world"][y * 4 + x].as<double>();
            if (!pose.matrix().allFinite() || !pose.linear().isUnitary(1e-8) ||
                std::abs(pose.linear().determinant() - 1) > 1e-8 ||
                (pose.matrix().row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-9)
                throw std::invalid_argument("Invalid world pose");
            const auto l = cv::imread(frame["left"].as<std::string>(), cv::IMREAD_UNCHANGED),
                       r = cv::imread(frame["right"].as<std::string>(), cv::IMREAD_UNCHANGED);
            auto start = std::chrono::steady_clock::now();
            auto ar = route_a.compute(l, r);
            const double a_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            const auto an = a.add(index, ar, l, pose);
            start = std::chrono::steady_clock::now();
            auto br = route_b.compute(l, r);
            const double b_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            const auto bn = b.add(index, br.depth, l, pose);
            total_a += a_ms;
            total_b += b_ms;
            csv << index << ',' << stamp << ',' << source << ',' << an << ',' << bn << ',' << a_ms
                << ',' << b_ms << '\n';
            csv.flush();
            std::cout << "completed " << sequence << "/436 A=" << an << " B=" << bn << std::endl;
        }
        a.finish();
        b.finish();
        YAML::Node summary;
        summary["complete"] = true;
        summary["frames"] = sequence;
        summary["mocap_frames"] = mocap;
        summary["pnp_frames"] = pnp;
        summary["world_frame"] = manifest["world_frame"].as<std::string>();
        summary["kernel"] = kernel;
        summary["route_a_points"] = a.count();
        summary["route_b_points"] = b.count();
        summary["route_a_mean_ms"] = total_a / sequence;
        summary["route_b_mean_ms"] = total_b / sequence;
        std::ofstream(out / "summary.yaml") << summary;
        std::cout << summary << std::endl;
    } catch (const std::exception &e) {
        std::cerr << "custom_sgbm_ab_stitch: " << e.what() << '\n';
        return 1;
    }
}
