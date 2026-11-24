#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "ace_unav/sensor/stereo_depth_adapter.hpp"
#include "uav_nav/framework/application/uav_application.hpp"
#include "calibration.hpp"

using Clock = std::chrono::steady_clock;
static double cpu_ms() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static ace_unav::sensor::ImmutableImage image(const cv::Mat &src) {
    ace_unav::sensor::ImmutableImage result;
    result.width = src.cols;
    result.height = src.rows;
    result.row_stride = src.cols;
    result.pixels = std::make_shared<const std::vector<uint8_t>>(src.data, src.data + src.total());
    return result;
}
int main(int argc, char **argv) {
    if (argc != 9) {
        std::cerr << "usage: sgbm_benchmark DATA THREADS SCALE WARMUP FRAMES DISPARITIES BACKEND PATHS\n";
        return 2;
    }
    const std::string dir = argv[1];
    const int threads = std::stoi(argv[2]), warmup = std::stoi(argv[4]), frames = std::stoi(argv[5]);
    const double scale = std::stod(argv[3]);
    if (frames < 1 || warmup < 0 || scale <= 0 || threads < 1) return 2;
    cv::setNumThreads(threads);
    auto calib = calibration(scale);
    std::ifstream manifest(dir + "/pairs.txt");
    std::vector<ace_unav::sensor::StereoImagePair> pairs;
    std::string name;
    while (std::getline(manifest, name) && pairs.size() < static_cast<size_t>(frames + warmup)) {
        cv::Mat l = cv::imread(dir + "/left/" + name, cv::IMREAD_GRAYSCALE);
        cv::Mat r = cv::imread(dir + "/right/" + name, cv::IMREAD_GRAYSCALE);
        if (l.empty() || r.empty() || l.size() != r.size() || l.cols != 816 || l.rows != 608) return 3;
        if (scale != 1.0) {
            const cv::Size size(calib.camera0.image_width, calib.camera0.image_height);
            cv::resize(l, l, size, 0, 0, cv::INTER_AREA);
            cv::resize(r, r, size, 0, 0, cv::INTER_AREA);
        }
        ace_unav::sensor::StereoImagePair p;
        p.camera0 = image(l);
        p.camera1 = image(r);
        p.calibration_version = calib.version;
        pairs.push_back(std::move(p));
    }
    if (pairs.size() != static_cast<size_t>(frames + warmup)) return 4;
    uav_nav::MockClock clock{uav_nav::TimePoint::from_nanoseconds(1000000000)};
    uav_nav::framework::UavApplication app{clock};
    ace_unav::navigation::DepthFrame output;
    auto trigger = [&app](uav_nav::TaskId id) { return app.trigger(id); };
    auto consumer = [&output](ace_unav::navigation::DepthFrame f) { output = std::move(f); return true; };
    ace_unav::sensor::StereoDepthAdapterConfig config;
    config.number_of_disparities = std::stoi(argv[6]);
    const std::string backend = argv[7];
    if (backend != "opencv" && backend != "scalar" && backend != "neon") return 2;
    config.backend = backend == "opencv" ? ace_unav::sensor::StereoDepthBackend::OpenCvSgbm : ace_unav::sensor::StereoDepthBackend::CustomSgbm;
    config.custom_paths = std::stoi(argv[8]);
    config.custom_neon = backend == "neon";
    std::cerr << "backend=" << backend << " paths=" << config.custom_paths << '\n';
    auto &adapter = app.add<ace_unav::sensor::StereoDepthAdapter>(
        ace_unav::navigation::kModuleStereoDepthAdapter, clock, calib, config, trigger, consumer);
    if (!app.start()) return 5;
    std::cerr << "opencv=" << CV_VERSION << " threads=" << cv::getNumThreads()
              << " size=" << calib.camera0.image_width << 'x' << calib.camera0.image_height
              << " disparities=" << config.number_of_disparities << '\n';
    std::cout << "frame,processing_ms,submit_wait_ms,cpu_ms,sampled,matched,valid\n";
    for (size_t i = 0; i < pairs.size(); ++i) {
        auto p = pairs[i];
        p.frame_sequence = p.camera0_image_sequence = p.camera1_image_sequence = i + 1;
        p.camera0_exposure_time = p.camera1_exposure_time = clock.now();
        const double cpu_start = cpu_ms();
        const auto start = Clock::now();
        const auto accepted = adapter.submit(std::move(p));
        const bool drained = app.scheduler().notify_clock_changed_and_wait(std::chrono::seconds(30)).completed();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const double cpu = cpu_ms() - cpu_start;
        if (!accepted.accepted() || !accepted.task_scheduled || !drained || output.frame_sequence != i + 1) return 6;
        if (i >= static_cast<size_t>(warmup)) {
            std::cout << i - warmup << ',' << output.processing_time_ns / 1e6 << ',' << elapsed << ','
                      << cpu << ',' << output.sampled_pixels << ',' << output.matched_pixels << ','
                      << output.valid_returns << '\n';
        }
    }
    app.stop();
    const auto stats = adapter.stats();
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cerr << "peak_rss_kib=" << usage.ru_maxrss << " produced=" << stats.produced_frames
              << " rejected=" << stats.rejected_pairs << " processing_failures=" << stats.processing_failures
              << " output_failures=" << stats.output_failures << '\n';
    return stats.processing_failures || stats.output_failures || stats.rejected_pairs ? 7 : 0;
}
