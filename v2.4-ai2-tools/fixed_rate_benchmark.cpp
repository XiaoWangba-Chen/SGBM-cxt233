#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "ace_unav/sensor/stereo_depth_adapter.hpp"
#include "calibration.hpp"
#include "uav_nav/framework/application/uav_application.hpp"

namespace {

using Steady = std::chrono::steady_clock;

int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Steady::now().time_since_epoch())
        .count();
}

double process_cpu_ms() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

double thread_cpu_ms() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

double tv_to_ms(const timeval &tv) noexcept {
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

std::string read_proc_file(const char *path) {
    std::ifstream f(path);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::unordered_map<std::string, uint64_t> parse_kb_kv(const std::string &text) {
    std::unordered_map<std::string, uint64_t> out;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = line.substr(0, colon);
        std::istringstream rest(line.substr(colon + 1));
        uint64_t val = 0;
        std::string unit;
        if (rest >> val) {
            rest >> unit;
            out[key] = val;
        }
    }
    return out;
}

struct PhaseSnapshot {
    std::string name;
    int64_t steady_ns{};
    double cpu_proc_ms{};
    double user_ms{};
    double sys_ms{};
    long maxrss_kib{};
    long vcsw{};
    long ivcsw{};
    uint64_t vm_rss_kib{};
    uint64_t vm_hwm_kib{};
    uint64_t rss_anon_kib{};
    uint64_t rss_file_kib{};
    uint64_t rss_shmem_kib{};
    uint64_t pss_kib{};
    uint64_t pss_anon_kib{};
    uint64_t pss_file_kib{};
    uint64_t pss_shmem_kib{};
    uint64_t threads{};
};

PhaseSnapshot capture_phase(const std::string &name, const std::filesystem::path &out_dir,
                            bool dump_full_smaps) {
    PhaseSnapshot s;
    s.name = name;
    s.steady_ns = steady_now_ns();
    s.cpu_proc_ms = process_cpu_ms();
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    s.user_ms = tv_to_ms(ru.ru_utime);
    s.sys_ms = tv_to_ms(ru.ru_stime);
    s.maxrss_kib = ru.ru_maxrss;
    s.vcsw = ru.ru_nvcsw;
    s.ivcsw = ru.ru_nivcsw;

    const auto status_txt = read_proc_file("/proc/self/status");
    const auto rollup_txt = read_proc_file("/proc/self/smaps_rollup");
    const auto st_kv = parse_kb_kv(status_txt);
    const auto rl_kv = parse_kb_kv(rollup_txt);

    auto get_or = [](const std::unordered_map<std::string, uint64_t> &m, const char *k) -> uint64_t {
        const auto it = m.find(k);
        return it == m.end() ? 0ULL : it->second;
    };
    s.vm_rss_kib = get_or(st_kv, "VmRSS");
    s.vm_hwm_kib = get_or(st_kv, "VmHWM");
    s.rss_anon_kib = get_or(st_kv, "RssAnon");
    s.rss_file_kib = get_or(st_kv, "RssFile");
    s.rss_shmem_kib = get_or(st_kv, "RssShmem");
    s.threads = get_or(st_kv, "Threads");
    s.pss_kib = get_or(rl_kv, "Pss");
    s.pss_anon_kib = get_or(rl_kv, "Pss_Anon");
    s.pss_file_kib = get_or(rl_kv, "Pss_File");
    s.pss_shmem_kib = get_or(rl_kv, "Pss_Shmem");

    if (dump_full_smaps && !out_dir.empty()) {
        const auto smaps_txt = read_proc_file("/proc/self/smaps");
        std::ofstream sf(out_dir / ("smaps_" + name + ".txt"));
        sf << smaps_txt;
    }
    return s;
}

ace_unav::sensor::ImmutableImage make_immutable(const cv::Mat &src) {
    ace_unav::sensor::ImmutableImage result;
    result.width = static_cast<uint32_t>(src.cols);
    result.height = static_cast<uint32_t>(src.rows);
    result.row_stride = static_cast<size_t>(src.cols);
    result.pixels = std::make_shared<const std::vector<uint8_t>>(src.data, src.data + src.total());
    return result;
}

double percentile_linear(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double f = static_cast<double>(vals.size() - 1) * q;
    const size_t lo = static_cast<size_t>(f);
    const size_t hi = std::min(lo + 1, vals.size() - 1);
    return vals[lo] + (vals[hi] - vals[lo]) * (f - static_cast<double>(lo));
}

void write_stat_json(std::ostream &os, const std::vector<double> &vals) {
    if (vals.empty()) {
        os << "null";
        return;
    }
    double sum = 0.0;
    double mn = vals[0], mx = vals[0];
    for (double v : vals) {
        sum += v;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    os << std::setprecision(12) << "{\"count\":" << vals.size()
       << ",\"mean\":" << (sum / static_cast<double>(vals.size()))
       << ",\"p50\":" << percentile_linear(vals, 0.50)
       << ",\"p95\":" << percentile_linear(vals, 0.95)
       << ",\"p99\":" << percentile_linear(vals, 0.99) << ",\"min\":" << mn << ",\"max\":" << mx
       << "}";
}

struct SupplyRecord {
    uint64_t seq{0};
    bool is_measured{false};
    size_t pair_idx{0};
    int64_t planned_ns{0};
    int64_t exposure_ns{0};
    int64_t supply_start_ns{0};
    int64_t supply_done_ns{0};
    bool supplied{false};
    bool accepted{false};
    ace_unav::sensor::StereoDepthSubmitStatus submit_status{
        ace_unav::sensor::StereoDepthSubmitStatus::Accepted};
    bool task_scheduled{false};
    bool overwrote_prev_pending{false};
    bool overwritten_by_later{false};
};

struct OutputRecord {
    uint64_t seq{0};
    int64_t task_start_ns{0};
    int64_t est_proc_start_ns{0};
    int64_t consume_ns{0};
    uint64_t processing_ns{0};
    bool consumer_accepted{true};
    uint32_t sampled{0};
    uint32_t matched{0};
    uint32_t valid{0};
    uint64_t left_positive{0};
    uint64_t right_outside{0};
    uint64_t lr_candidates{0};
    uint64_t lr_rejected{0};
    double remap_ms{0.0};
    double left_ms{0.0};
    double right_ms{0.0};
    double pair_ms{0.0};
    double lr_ms{0.0};
    double depth_ms{0.0};
    double post_ms{0.0};
    double left_speckle_ms{0.0};
    double right_speckle_ms{0.0};
    double worker_wait_ms{0.0};
    double host_overlap_ms{0.0};
    double left_enqueue_ms{0.0};
    double right_enqueue_ms{0.0};
    double left_wait_ms{0.0};
    double right_wait_ms{0.0};
    size_t device_bytes{0};
    size_t cpu_workspace_bytes{0};
    size_t speckle_workspace_bytes{0};
    uint64_t launches{0};
    int events_profiled{0};
    int bt_scratch_allocated{0};
    int fast_queue_active{0};
    int active_fmode{0};
    int active_bt_fusion_x{0};
    int active_slide_y{0};
    int active_bidir_h{0};
    int active_ring{0};
    double cum_proc_cpu_ms{0.0};
    double cum_worker_cpu_ms{0.0};
    long cum_vcsw{0};
    long cum_ivcsw{0};
    int golden_check_rc{-1};
    std::string golden_check_status{"not_run"};
};

int verify_golden_frame_readonly(const std::string &q4dir, size_t pair_idx,
                                 const ace_unav::navigation::DepthFrame &output,
                                 const ace_unav::sensor::StereoDepthProfile &dp) {
    const std::string lrkey = q4dir + "/frame" + std::to_string(pair_idx) + "-lr.png";
    if (!std::filesystem::exists(lrkey)) return 15; // Never auto-create missing golden!
    const auto expected_lr = cv::imread(lrkey, cv::IMREAD_UNCHANGED);
    if (expected_lr.empty() || expected_lr.size() != dp.lr_decisions.size() ||
        cv::countNonZero(expected_lr != dp.lr_decisions) != 0) {
        return 14;
    }

    std::vector<float> values;
    values.reserve(7 + output.hit_points_c0.size() * 3);
    for (auto n : std::array<uint64_t, 7>{output.sampled_pixels, output.matched_pixels,
                                          output.valid_returns, dp.left_positive, dp.right_outside,
                                          dp.lr_candidates, dp.lr_rejected}) {
        values.push_back(static_cast<float>(n));
    }
    for (const auto &pt : output.hit_points_c0) {
        for (int k = 0; k < 3; ++k) values.push_back(pt[k]);
    }
    const std::string depthkey = q4dir + "/frame" + std::to_string(pair_idx) + "-depth.bin";
    if (!std::filesystem::exists(depthkey)) return 15;
    std::ifstream f(depthkey, std::ios::binary);
    std::vector<char> expected_depth((std::istreambuf_iterator<char>(f)), {});
    if (expected_depth.size() != values.size() * sizeof(float) ||
        std::memcmp(expected_depth.data(), values.data(), expected_depth.size()) != 0) {
        return 13;
    }

    for (int side = 0; side < 2; ++side) {
        const auto &actual = side ? dp.right_disparity : dp.disparity;
        const std::string key =
            q4dir + "/frame" + std::to_string(pair_idx) + "-side" + std::to_string(side) + ".png";
        if (!std::filesystem::exists(key)) return 15;
        cv::Mat encoded;
        actual.convertTo(encoded, CV_16U, 1, 32768);
        const auto expected = cv::imread(key, cv::IMREAD_UNCHANGED);
        if (expected.empty() || expected.size() != encoded.size() ||
            cv::countNonZero(encoded != expected) != 0) {
            return 11;
        }
    }
    return 0;
}

struct CliArgs {
    std::string data_dir;
    std::string out_dir;
    std::string backend{"gpu_stream"};
    std::string verify_golden_dir;
    int threads{4};
    double scale{1.0};
    int disparities{128};
    int paths{3};
    int parallel_mode{0};
    double fps{10.0};
    int warmup_inputs{10};
    int measured_inputs{60};
    int drain_timeout_ms{30000};
};

CliArgs parse_cli(int argc, char **argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + k);
            return argv[++i];
        };
        if (k == "--data") a.data_dir = next();
        else if (k == "--out-dir") a.out_dir = next();
        else if (k == "--backend") a.backend = next();
        else if (k == "--threads") a.threads = std::stoi(next());
        else if (k == "--scale") a.scale = std::stod(next());
        else if (k == "--disparities") a.disparities = std::stoi(next());
        else if (k == "--paths") a.paths = std::stoi(next());
        else if (k == "--parallel") a.parallel_mode = std::stoi(next());
        else if (k == "--fps") a.fps = std::stod(next());
        else if (k == "--warmup-inputs") a.warmup_inputs = std::stoi(next());
        else if (k == "--measured-inputs") a.measured_inputs = std::stoi(next());
        else if (k == "--drain-timeout-ms") a.drain_timeout_ms = std::stoi(next());
        else if (k == "--verify-golden-dir") a.verify_golden_dir = next();
        else throw std::invalid_argument("Unknown flag: " + k);
    }
    if (a.data_dir.empty() || a.out_dir.empty()) {
        throw std::invalid_argument("--data and --out-dir are required");
    }
    if (a.fps <= 0.0 || a.fps > 240.0 || a.warmup_inputs < 0 || a.measured_inputs < 1 ||
        a.threads < 1 || a.scale <= 0.0) {
        throw std::invalid_argument("Invalid numeric arguments");
    }
    return a;
}

} // namespace

int main(int argc, char **argv) {
    try {
        const CliArgs args = parse_cli(argc, argv);
        const std::filesystem::path out_dir(args.out_dir);
        if (std::filesystem::exists(out_dir / "producer_summary.json")) {
            std::cerr << "Refusing to overwrite existing producer output in " << out_dir << "\n";
            return 2;
        }
        std::filesystem::create_directories(out_dir);

        std::vector<PhaseSnapshot> phases;
        phases.reserve(8);
        phases.push_back(capture_phase("00_process_start", out_dir, false));

        cv::setNumThreads(args.threads);
        const auto calib = calibration(args.scale);

        // Preload dataset pairs (identical to main.cpp)
        std::ifstream manifest(args.data_dir + "/pairs.txt");
        std::vector<ace_unav::sensor::StereoImagePair> pairs;
        std::string name;
        const size_t max_load = static_cast<size_t>(args.warmup_inputs + args.measured_inputs);
        size_t raw_preload_pixel_bytes = 0;
        while (std::getline(manifest, name) && pairs.size() < max_load) {
            if (name.empty()) continue;
            cv::Mat l = cv::imread(args.data_dir + "/left/" + name, cv::IMREAD_GRAYSCALE);
            cv::Mat r = cv::imread(args.data_dir + "/right/" + name, cv::IMREAD_GRAYSCALE);
            if (l.empty() || r.empty() || l.size() != r.size() || l.cols != 816 || l.rows != 608) {
                std::cerr << "Dataset load failed at " << name << "\n";
                return 3;
            }
            if (args.scale != 1.0) {
                const cv::Size sz(calib.camera0.image_width, calib.camera0.image_height);
                cv::resize(l, l, sz, 0, 0, cv::INTER_AREA);
                cv::resize(r, r, sz, 0, 0, cv::INTER_AREA);
            }
            ace_unav::sensor::StereoImagePair p;
            p.camera0 = make_immutable(l);
            p.camera1 = make_immutable(r);
            p.calibration_version = calib.version;
            raw_preload_pixel_bytes += p.camera0.pixels->size() + p.camera1.pixels->size();
            pairs.push_back(std::move(p));
        }
        if (pairs.empty()) return 4;
        const size_t unique_pairs = pairs.size();
        phases.push_back(capture_phase("01_after_preload", out_dir, true));

        // Configure adapter identically to main.cpp
        ace_unav::sensor::StereoDepthAdapterConfig config;
        config.number_of_disparities = args.disparities;
        const std::string &backend = args.backend;
        if (backend != "opencv" && backend != "scalar" && backend != "neon" && backend != "avx2" &&
            backend != "clbt" && backend != "clblock" && backend != "clsgm" &&
            backend != "clsgm_wta" && backend != "gpu_features" && backend != "gpu_stream") {
            return 2;
        }
        config.backend = backend == "opencv" ? ace_unav::sensor::StereoDepthBackend::OpenCvSgbm
                                             : ace_unav::sensor::StereoDepthBackend::CustomSgbm;
        config.custom_paths = args.paths;
        config.custom_neon = (backend == "neon");
        config.custom_kernel = backend == "avx2"           ? 1
                               : backend == "clbt"         ? 2
                               : backend == "clblock"      ? 3
                               : backend == "clsgm"        ? 4
                               : backend == "clsgm_wta"    ? 5
                               : backend == "gpu_features" ? 6
                               : backend == "gpu_stream"   ? 7
                                                           : 0;
        if (const char *p = std::getenv("SGBM_STREAM_TILE")) config.custom_stream_tile = std::stoi(p);
        config.custom_stream_ring =
            std::getenv("SGBM_STREAM_RING") && std::string(std::getenv("SGBM_STREAM_RING")) != "0";
        if (const char *p = std::getenv("SGBM_CL_TILE")) config.cl_tile = std::stoi(p);
        if (const char *p = std::getenv("SGBM_CL_LAYOUT")) config.cl_layout = std::stoi(p);
        if (const char *p = std::getenv("SGBM_CL_WG")) config.cl_work_group = std::stoi(p);
        if (const char *p = std::getenv("SGBM_CL_PREFETCH")) config.cl_prefetch = std::stoi(p) != 0;
        if (const char *p = std::getenv("SGBM_CL_COMPACT")) config.cl_compact = std::stoi(p) != 0;
        if (const char *p = std::getenv("SGBM_SGM_WG")) config.cl_sgm_wg = std::stoi(p);
        if (const char *p = std::getenv("SGBM_SGM_TILE")) config.cl_sgm_tile = std::stoi(p);
        if (const char *p = std::getenv("SGBM_WTA_LAYOUT")) config.cl_wta_layout = std::stoi(p);
        config.custom_parallel = args.parallel_mode;
        const char *prof_env = std::getenv("SGBM_PROFILE");
        config.profile_stages =
            prof_env != nullptr && std::strcmp(prof_env, "0") != 0 && prof_env[0] != '\0';
        config.retain_debug_images = !args.verify_golden_dir.empty();
        config.block_size = args.scale == 0.5 ? 3 : 5;
        config.speckle_window_size = static_cast<int>(std::lround(100 * args.scale * args.scale));
        config.speckle_range = std::max(1, static_cast<int>(std::lround(2 * args.scale)));
        config.left_right_max_difference_px = 1.5 * args.scale;
        config.sample_step = std::max(1, static_cast<int>(std::lround(4 * args.scale)));

        const size_t total_inputs = static_cast<size_t>(args.warmup_inputs + args.measured_inputs);
        std::vector<SupplyRecord> supplies(total_inputs);
        std::vector<OutputRecord> outputs;
        outputs.reserve(total_inputs);
        std::atomic<int> first_golden_error{0};

        // Use real SteadyClock so exposure_time, scheduler TaskStats, producer ticks, and consumer
        // timestamps share the exact same monotonic steady_clock nanosecond epoch!
        uav_nav::framework::UavApplication app{};
        ace_unav::sensor::StereoDepthAdapter *adapter_ptr = nullptr;

        auto trigger = [&app](uav_nav::TaskId id) { return app.trigger(id); };
        auto consumer = [&](ace_unav::navigation::DepthFrame f) -> bool {
            const int64_t consume_ns = app.clock().now().ns;
            const double proc_cpu = process_cpu_ms();
            const double worker_cpu = thread_cpu_ms();
            rusage ru{};
            getrusage(RUSAGE_SELF, &ru);

            int64_t task_start_ns = 0;
            if (const auto tst = app.stats(ace_unav::sensor::StereoDepthAdapter::kTaskId);
                tst.has_value()) {
                task_start_ns = tst->last_start_time.ns;
            }

            const auto &prof = adapter_ptr->last_profile();
            OutputRecord rec;
            rec.seq = f.frame_sequence;
            rec.task_start_ns = task_start_ns;
            rec.est_proc_start_ns = consume_ns - static_cast<int64_t>(f.processing_time_ns);
            rec.consume_ns = consume_ns;
            rec.processing_ns = f.processing_time_ns;
            rec.consumer_accepted = true;
            rec.sampled = f.sampled_pixels;
            rec.matched = f.matched_pixels;
            rec.valid = f.valid_returns;
            rec.left_positive = prof.left_positive;
            rec.right_outside = prof.right_outside;
            rec.lr_candidates = prof.lr_candidates;
            rec.lr_rejected = prof.lr_rejected;
            rec.remap_ms = prof.remap_ms;
            rec.left_ms = prof.left_ms;
            rec.right_ms = prof.right_ms;
            rec.pair_ms = prof.pair_ms;
            rec.lr_ms = prof.lr_ms;
            rec.depth_ms = prof.depth_ms;
            rec.post_ms = prof.post_ms;
            rec.left_speckle_ms = prof.left.speckle_ms;
            rec.right_speckle_ms = prof.right.speckle_ms;
            rec.worker_wait_ms = prof.worker_wait_ms;
            rec.host_overlap_ms = prof.host_overlap_ms;
            rec.left_enqueue_ms = prof.left.gpu.enqueue_ms;
            rec.right_enqueue_ms = prof.right.gpu.enqueue_ms;
            rec.left_wait_ms = prof.left.gpu.wait_ms;
            rec.right_wait_ms = prof.right.gpu.wait_ms;
            rec.device_bytes = std::max(prof.left.gpu.device_bytes, prof.right.gpu.device_bytes);
            rec.cpu_workspace_bytes = prof.cpu_workspace_bytes;
            rec.speckle_workspace_bytes = prof.speckle_workspace_bytes;
            rec.launches = prof.left.gpu.launches + prof.right.gpu.launches;
            rec.events_profiled = prof.left.gpu.events_profiled ? 1 : 0;
            rec.bt_scratch_allocated = prof.left.gpu.bt_scratch_allocated ? 1 : 0;
            rec.fast_queue_active = prof.left.gpu.fast_queue_active ? 1 : 0;
            rec.active_fmode = prof.left.gpu.active_fmode;
            rec.active_bt_fusion_x = prof.left.gpu.active_bt_fusion_x;
            rec.active_slide_y = prof.left.gpu.active_slide_y;
            rec.active_bidir_h = prof.left.gpu.active_bidir_h;
            rec.active_ring = prof.left.gpu.active_ring;
            rec.cum_proc_cpu_ms = proc_cpu;
            rec.cum_worker_cpu_ms = worker_cpu;
            rec.cum_vcsw = ru.ru_nvcsw;
            rec.cum_ivcsw = ru.ru_nivcsw;

            if (!args.verify_golden_dir.empty()) {
                const size_t pair_idx = static_cast<size_t>((f.frame_sequence - 1) % unique_pairs);
                rec.golden_check_rc =
                    verify_golden_frame_readonly(args.verify_golden_dir, pair_idx, f, prof);
                rec.golden_check_status = (rec.golden_check_rc == 0) ? "pass" : "fail";
                if (rec.golden_check_rc != 0) {
                    int expected = 0;
                    first_golden_error.compare_exchange_strong(expected, rec.golden_check_rc);
                }
            } else {
                rec.golden_check_rc = -1;
                rec.golden_check_status = "not_run";
            }

            outputs.push_back(rec);
            return rec.consumer_accepted;
        };

        auto &adapter = app.add<ace_unav::sensor::StereoDepthAdapter>(
            ace_unav::navigation::kModuleStereoDepthAdapter, app.clock(), calib, config, trigger,
            consumer);
        adapter_ptr = &adapter;

        if (!app.start()) {
            std::cerr << "UavApplication::start() failed\n";
            return 5;
        }
        phases.push_back(capture_phase("02_after_configure_start", out_dir, true));

        std::cerr << "ai2_fixed_rate_benchmark started backend=" << backend
                  << " fps=" << args.fps << " warmup_inputs=" << args.warmup_inputs
                  << " measured_inputs=" << args.measured_inputs
                  << " opencv=" << CV_VERSION << " threads=" << cv::getNumThreads() << "\n";

        // Independent steady_clock producer schedule (never blocks waiting for consumer output!)
        const auto schedule_origin = Steady::now() + std::chrono::milliseconds(10);
        const double period_s = 1.0 / args.fps;
        std::optional<size_t> current_pending_idx;
        bool captured_measured_start = false;

        for (size_t i = 0; i < total_inputs; ++i) {
            const auto planned_tp =
                schedule_origin + std::chrono::duration_cast<Steady::duration>(
                                      std::chrono::duration<double>(static_cast<double>(i) * period_s));
            std::this_thread::sleep_until(planned_tp);

            if (!captured_measured_start && i == static_cast<size_t>(args.warmup_inputs)) {
                phases.push_back(capture_phase("03_measured_supply_start", out_dir, false));
                captured_measured_start = true;
            }

            const size_t pair_idx = i % unique_pairs;
            auto pair = pairs[pair_idx];
            const uint64_t seq = static_cast<uint64_t>(i + 1);
            pair.frame_sequence = seq;
            pair.camera0_image_sequence = seq;
            pair.camera1_image_sequence = seq;

            const auto exp_tp = app.clock().now();
            pair.camera0_exposure_time = exp_tp;
            pair.camera1_exposure_time = exp_tp;

            const int64_t supply_start_ns = app.clock().now().ns;
            const uint64_t prev_ow = adapter.stats().overwritten_pairs;
            const auto submit_res = adapter.submit(std::move(pair));
            const int64_t supply_done_ns = app.clock().now().ns;
            const uint64_t after_ow = adapter.stats().overwritten_pairs;
            const bool ow_delta = (after_ow > prev_ow);

            SupplyRecord &sr = supplies[i];
            sr.seq = seq;
            sr.is_measured = (i >= static_cast<size_t>(args.warmup_inputs));
            sr.pair_idx = pair_idx;
            sr.planned_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(planned_tp.time_since_epoch())
                    .count();
            sr.exposure_ns = exp_tp.ns;
            sr.supply_start_ns = supply_start_ns;
            sr.supply_done_ns = supply_done_ns;
            sr.supplied = true;
            sr.accepted = submit_res.accepted();
            sr.submit_status = submit_res.status;
            sr.task_scheduled = submit_res.task_scheduled;
            sr.overwrote_prev_pending = ow_delta;

            if (submit_res.accepted()) {
                if (ow_delta && current_pending_idx.has_value()) {
                    supplies[*current_pending_idx].overwritten_by_later = true;
                }
                current_pending_idx = i;
            }
        }
        phases.push_back(capture_phase("04_measured_supply_end", out_dir, false));

        // Drain ONLY already-scheduled tasks (in-flight + at most 1 pending slot)
        const auto drain_deadline =
            Steady::now() + std::chrono::milliseconds(args.drain_timeout_ms);
        bool drained = false;
        while (Steady::now() < drain_deadline) {
            const auto tst = app.stats(ace_unav::sensor::StereoDepthAdapter::kTaskId);
            if (tst.has_value() && !tst->queued && !tst->running) {
                drained = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!drained) {
            if (const auto tst = app.stats(ace_unav::sensor::StereoDepthAdapter::kTaskId);
                tst.has_value() && !tst->queued && !tst->running) {
                drained = true;
            }
        }
        phases.push_back(capture_phase("05_after_drain", out_dir, true));

        const auto final_task_stats = app.stats(ace_unav::sensor::StereoDepthAdapter::kTaskId);
        app.stop();
        phases.push_back(capture_phase("06_after_stop", out_dir, false));

        const auto st = adapter.stats();
        const int golden_err = first_golden_error.load();

        // Map outputs by sequence for exact per-input fate reconciliation
        std::unordered_map<uint64_t, size_t> out_by_seq;
        out_by_seq.reserve(outputs.size());
        for (size_t idx = 0; idx < outputs.size(); ++idx) {
            out_by_seq[outputs[idx].seq] = idx;
        }

        const uint64_t total_accounted =
            st.overwritten_pairs + st.processing_failures + st.produced_frames;
        const uint64_t total_unfinished =
            (st.accepted_pairs >= total_accounted) ? (st.accepted_pairs - total_accounted) : 0ULL;

        auto classify_fate = [&](const SupplyRecord &sr) -> std::string {
            if (!sr.supplied) return "not_supplied";
            if (!sr.accepted) return "submit_rejected";
            if (sr.overwritten_by_later) return "overwritten_in_pending";
            const auto it = out_by_seq.find(sr.seq);
            if (it != out_by_seq.end()) {
                return outputs[it->second].consumer_accepted ? "produced_accepted"
                                                             : "produced_consumer_rejected";
            }
            // Neither overwritten nor produced:
            if (total_unfinished == 0 && st.processing_failures > 0) {
                return "processing_failed";
            }
            if (st.processing_failures == 0 && total_unfinished > 0) {
                return "unfinished_at_end";
            }
            return "unknown_unproduced";
        };

        // Write inputs.csv
        {
            std::ofstream f(out_dir / "inputs.csv");
            f << std::setprecision(12);
            f << "seq,phase,pair_idx,planned_ns,exposure_ns,supply_start_ns,supply_done_ns,"
                 "producer_lateness_ms,submit_call_ms,accepted,submit_status,task_scheduled,"
                 "overwrote_prev_pending,overwritten_by_later,fate\n";
            for (const auto &sr : supplies) {
                const double lateness_ms =
                    static_cast<double>(sr.supply_start_ns - sr.planned_ns) / 1e6;
                const double call_ms =
                    static_cast<double>(sr.supply_done_ns - sr.supply_start_ns) / 1e6;
                f << sr.seq << ',' << (sr.is_measured ? "measured" : "warmup") << ','
                  << sr.pair_idx << ',' << sr.planned_ns << ',' << sr.exposure_ns << ','
                  << sr.supply_start_ns << ',' << sr.supply_done_ns << ',' << lateness_ms << ','
                  << call_ms << ',' << int(sr.accepted) << ','
                  << ace_unav::sensor::stereo_depth_submit_status_name(sr.submit_status) << ','
                  << int(sr.task_scheduled) << ',' << int(sr.overwrote_prev_pending) << ','
                  << int(sr.overwritten_by_later) << ',' << classify_fate(sr) << '\n';
            }
        }

        // Write outputs.csv & collect distributions
        std::vector<double> meas_lateness_ms, meas_submit_call_ms;
        std::vector<double> meas_proc_ms, meas_age_exposure_ms, meas_age_planned_ms, meas_queue_wait_ms;
        std::vector<double> meas_speckle_pair_ms, meas_worker_wait_ms, meas_host_overlap_ms;
        size_t max_device_bytes = 0, max_cpu_ws_bytes = 0, max_speckle_ws_bytes = 0;

        uint64_t warm_supplied = 0, warm_accepted = 0, warm_rejected = 0, warm_overwritten = 0,
                 warm_produced = 0, warm_consumer_rej = 0, warm_failed = 0, warm_unfinished = 0,
                 warm_unknown = 0;
        uint64_t meas_supplied = 0, meas_accepted = 0, meas_rejected = 0, meas_overwritten = 0,
                 meas_produced = 0, meas_consumer_rej = 0, meas_failed = 0, meas_unfinished = 0,
                 meas_unknown = 0;

        for (const auto &sr : supplies) {
            const std::string fate = classify_fate(sr);
            if (sr.is_measured) {
                if (sr.supplied) {
                    ++meas_supplied;
                    meas_lateness_ms.push_back(
                        static_cast<double>(sr.supply_start_ns - sr.planned_ns) / 1e6);
                    meas_submit_call_ms.push_back(
                        static_cast<double>(sr.supply_done_ns - sr.supply_start_ns) / 1e6);
                }
                if (sr.accepted) ++meas_accepted;
                else if (sr.supplied) ++meas_rejected;
                if (fate == "overwritten_in_pending") ++meas_overwritten;
                else if (fate == "produced_accepted") ++meas_produced;
                else if (fate == "produced_consumer_rejected") {
                    ++meas_produced;
                    ++meas_consumer_rej;
                } else if (fate == "processing_failed") ++meas_failed;
                else if (fate == "unfinished_at_end") ++meas_unfinished;
                else if (fate == "unknown_unproduced") ++meas_unknown;
            } else {
                if (sr.supplied) ++warm_supplied;
                if (sr.accepted) ++warm_accepted;
                else if (sr.supplied) ++warm_rejected;
                if (fate == "overwritten_in_pending") ++warm_overwritten;
                else if (fate == "produced_accepted") ++warm_produced;
                else if (fate == "produced_consumer_rejected") {
                    ++warm_produced;
                    ++warm_consumer_rej;
                } else if (fate == "processing_failed") ++warm_failed;
                else if (fate == "unfinished_at_end") ++warm_unfinished;
                else if (fate == "unknown_unproduced") ++warm_unknown;
            }
        }

        {
            std::ofstream f(out_dir / "outputs.csv");
            f << std::setprecision(12);
            f << "out_idx,seq,phase,planned_ns,supply_start_ns,exposure_ns,task_start_ns,"
                 "est_proc_start_ns,consume_ns,producer_lateness_ms,queue_wait_ms,processing_ms,"
                 "input_to_output_age_ms,planned_to_output_age_ms,consumer_accepted,sampled,"
                 "matched,valid,left_positive,right_outside,lr_candidates,lr_rejected,remap_ms,"
                 "left_ms,right_ms,pair_ms,lr_ms,depth_ms,post_ms,left_speckle_ms,right_speckle_ms,"
                 "worker_wait_ms,host_overlap_ms,left_enqueue_ms,right_enqueue_ms,left_wait_ms,"
                 "right_wait_ms,device_bytes,cpu_workspace_bytes,speckle_workspace_bytes,launches,"
                 "events_profiled,bt_scratch_allocated,fast_queue_active,active_fmode,"
                 "active_bt_fusion_x,active_slide_y,active_bidir_h,active_ring,cum_proc_cpu_ms,"
                 "cum_worker_cpu_ms,cum_vcsw,cum_ivcsw,golden_check_rc,golden_check_status\n";
            for (size_t idx = 0; idx < outputs.size(); ++idx) {
                const auto &o = outputs[idx];
                const auto &sr = supplies[static_cast<size_t>(o.seq - 1)];
                const double lateness_ms =
                    static_cast<double>(sr.supply_start_ns - sr.planned_ns) / 1e6;
                const double qwait_ms =
                    (o.task_start_ns > 0)
                        ? (static_cast<double>(o.task_start_ns - sr.supply_done_ns) / 1e6)
                        : (static_cast<double>(o.est_proc_start_ns - sr.supply_done_ns) / 1e6);
                const double proc_ms = static_cast<double>(o.processing_ns) / 1e6;
                const double age_exp_ms =
                    static_cast<double>(o.consume_ns - sr.exposure_ns) / 1e6;
                const double age_plan_ms =
                    static_cast<double>(o.consume_ns - sr.planned_ns) / 1e6;

                max_device_bytes = std::max(max_device_bytes, o.device_bytes);
                max_cpu_ws_bytes = std::max(max_cpu_ws_bytes, o.cpu_workspace_bytes);
                max_speckle_ws_bytes = std::max(max_speckle_ws_bytes, o.speckle_workspace_bytes);

                if (sr.is_measured) {
                    meas_proc_ms.push_back(proc_ms);
                    meas_age_exposure_ms.push_back(age_exp_ms);
                    meas_age_planned_ms.push_back(age_plan_ms);
                    meas_queue_wait_ms.push_back(qwait_ms);
                    meas_speckle_pair_ms.push_back(o.left_speckle_ms + o.right_speckle_ms);
                    meas_worker_wait_ms.push_back(o.worker_wait_ms);
                    meas_host_overlap_ms.push_back(o.host_overlap_ms);
                }

                f << idx << ',' << o.seq << ',' << (sr.is_measured ? "measured" : "warmup") << ','
                  << sr.planned_ns << ',' << sr.supply_start_ns << ',' << sr.exposure_ns << ','
                  << o.task_start_ns << ',' << o.est_proc_start_ns << ',' << o.consume_ns << ','
                  << lateness_ms << ',' << qwait_ms << ',' << proc_ms << ',' << age_exp_ms << ','
                  << age_plan_ms << ',' << int(o.consumer_accepted) << ',' << o.sampled << ','
                  << o.matched << ',' << o.valid << ',' << o.left_positive << ','
                  << o.right_outside << ',' << o.lr_candidates << ',' << o.lr_rejected << ','
                  << o.remap_ms << ',' << o.left_ms << ',' << o.right_ms << ',' << o.pair_ms << ','
                  << o.lr_ms << ',' << o.depth_ms << ',' << o.post_ms << ',' << o.left_speckle_ms
                  << ',' << o.right_speckle_ms << ',' << o.worker_wait_ms << ','
                  << o.host_overlap_ms << ',' << o.left_enqueue_ms << ',' << o.right_enqueue_ms
                  << ',' << o.left_wait_ms << ',' << o.right_wait_ms << ',' << o.device_bytes << ','
                  << o.cpu_workspace_bytes << ',' << o.speckle_workspace_bytes << ',' << o.launches
                  << ',' << o.events_profiled << ',' << o.bt_scratch_allocated << ','
                  << o.fast_queue_active << ',' << o.active_fmode << ',' << o.active_bt_fusion_x
                  << ',' << o.active_slide_y << ',' << o.active_bidir_h << ',' << o.active_ring
                  << ',' << o.cum_proc_cpu_ms << ',' << o.cum_worker_cpu_ms << ',' << o.cum_vcsw
                  << ',' << o.cum_ivcsw << ',' << o.golden_check_rc << ',' << o.golden_check_status
                  << '\n';
            }
        }

        // Write phases.json
        auto find_phase = [&](const std::string &nm) -> const PhaseSnapshot & {
            for (const auto &p : phases) {
                if (p.name == nm) return p;
            }
            return phases.front();
        };
        const auto &p0 = find_phase("00_process_start");
        const auto &p1 = find_phase("01_after_preload");
        const auto &p2 = find_phase("02_after_configure_start");
        const auto &p3 = find_phase("03_measured_supply_start");
        const auto &p4 = find_phase("04_measured_supply_end");
        const auto &p5 = find_phase("05_after_drain");
        const auto &p6 = find_phase("06_after_stop");

        {
            std::ofstream pf(out_dir / "phases.json");
            pf << std::setprecision(12) << "{\n  \"snapshots\": [\n";
            for (size_t i = 0; i < phases.size(); ++i) {
                const auto &s = phases[i];
                pf << "    {\"name\":\"" << s.name << "\",\"steady_ns\":" << s.steady_ns
                   << ",\"cpu_proc_ms\":" << s.cpu_proc_ms << ",\"user_ms\":" << s.user_ms
                   << ",\"sys_ms\":" << s.sys_ms << ",\"maxrss_kib\":" << s.maxrss_kib
                   << ",\"vcsw\":" << s.vcsw << ",\"ivcsw\":" << s.ivcsw
                   << ",\"vm_rss_kib\":" << s.vm_rss_kib << ",\"vm_hwm_kib\":" << s.vm_hwm_kib
                   << ",\"rss_anon_kib\":" << s.rss_anon_kib
                   << ",\"rss_file_kib\":" << s.rss_file_kib
                   << ",\"rss_shmem_kib\":" << s.rss_shmem_kib << ",\"pss_kib\":" << s.pss_kib
                   << ",\"pss_anon_kib\":" << s.pss_anon_kib
                   << ",\"pss_file_kib\":" << s.pss_file_kib
                   << ",\"pss_shmem_kib\":" << s.pss_shmem_kib << ",\"threads\":" << s.threads
                   << "}" << (i + 1 < phases.size() ? "," : "") << "\n";
            }
            pf << "  ]\n}\n";
        }

        const double steady_completion_wall_s =
            static_cast<double>(p5.steady_ns - p3.steady_ns) / 1e9;
        const double nominal_supply_window_s =
            static_cast<double>(args.measured_inputs) / args.fps;
        const double steady_cpu_ms = p5.cpu_proc_ms - p3.cpu_proc_ms;
        const double steady_user_ms = p5.user_ms - p3.user_ms;
        const double steady_sys_ms = p5.sys_ms - p3.sys_ms;
        const long steady_vcsw = p5.vcsw - p3.vcsw;
        const long steady_ivcsw = p5.ivcsw - p3.ivcsw;

        const bool total_conservation_ok =
            (st.submitted_pairs == warm_supplied + meas_supplied) &&
            (st.submitted_pairs == st.accepted_pairs + st.rejected_pairs) &&
            (st.accepted_pairs ==
             st.overwritten_pairs + st.processing_failures + st.produced_frames + total_unfinished) &&
            (st.overwritten_pairs == warm_overwritten + meas_overwritten) &&
            (st.produced_frames == warm_produced + meas_produced) &&
            (st.output_failures == warm_consumer_rej + meas_consumer_rej);

        const bool measured_conservation_ok =
            (static_cast<uint64_t>(args.measured_inputs) == meas_supplied) &&
            (meas_supplied == meas_accepted + meas_rejected) &&
            (meas_accepted ==
             meas_overwritten + meas_failed + meas_produced + meas_unfinished + meas_unknown);

        const bool golden_enabled = !args.verify_golden_dir.empty();
        const std::string golden_status =
            !golden_enabled ? "not_run" : (golden_err == 0 ? "pass" : "fail");
        uint64_t golden_verified_total = 0;
        uint64_t golden_verified_measured = 0;
        std::vector<size_t> verified_pairs_all;
        std::vector<size_t> verified_pairs_measured;
        if (golden_enabled) {
            for (const auto &o : outputs) {
                if (o.golden_check_status == "pass") {
                    ++golden_verified_total;
                    const auto &sr = supplies[static_cast<size_t>(o.seq - 1)];
                    verified_pairs_all.push_back(sr.pair_idx);
                    if (sr.is_measured) {
                        ++golden_verified_measured;
                        verified_pairs_measured.push_back(sr.pair_idx);
                    }
                }
            }
            std::sort(verified_pairs_all.begin(), verified_pairs_all.end());
            verified_pairs_all.erase(
                std::unique(verified_pairs_all.begin(), verified_pairs_all.end()),
                verified_pairs_all.end());
            std::sort(verified_pairs_measured.begin(), verified_pairs_measured.end());
            verified_pairs_measured.erase(
                std::unique(verified_pairs_measured.begin(), verified_pairs_measured.end()),
                verified_pairs_measured.end());
        }
        const char *ov_env = std::getenv("V24_CPU_GPU_OVERLAP");
        const bool overlap_active =
            (backend != "opencv") && (ov_env != nullptr) && (std::string(ov_env) == "1");
        const size_t covered_unique_ws_bytes =
            overlap_active ? (max_cpu_ws_bytes + max_speckle_ws_bytes) : max_cpu_ws_bytes;
        const char *speckle_ws_rel =
            (backend == "opencv") ? "not_applicable"
            : overlap_active      ? "external_addend"
                                  : "included_subset";

        {
            auto write_idx_vec = [](std::ostream &os, const std::vector<size_t> &v) {
                os << '[';
                for (size_t k = 0; k < v.size(); ++k) {
                    if (k > 0) os << ',';
                    os << v[k];
                }
                os << ']';
            };
            std::ofstream sf(out_dir / "producer_summary.json");
            sf << std::setprecision(12) << "{\n";
            sf << "  \"schema\": \"sgbm-v24-ai2-fixed-rate-producer-v2\",\n";
            sf << "  \"config\": {\"backend\":\"" << backend << "\",\"fps\":" << args.fps
               << ",\"threads\":" << args.threads << ",\"scale\":" << args.scale
               << ",\"disparities\":" << args.disparities << ",\"paths\":" << args.paths
               << ",\"parallel\":" << args.parallel_mode
               << ",\"warmup_inputs\":" << args.warmup_inputs
               << ",\"measured_inputs\":" << args.measured_inputs
               << ",\"unique_pairs\":" << unique_pairs
               << ",\"raw_preload_pixel_bytes\":" << raw_preload_pixel_bytes
               << ",\"verify_golden_enabled\":" << (golden_enabled ? "true" : "false") << "},\n";
            sf << "  \"drained_cleanly\": " << (drained ? "true" : "false") << ",\n";
            sf << "  \"golden_verification_enabled\": " << (golden_enabled ? "true" : "false")
               << ",\n";
            sf << "  \"golden_check_status\": \"" << golden_status << "\",\n";
            sf << "  \"golden_check_rc\": ";
            if (golden_enabled) sf << golden_err;
            else sf << "null";
            sf << ",\n";
            sf << "  \"golden_verification_summary\": {\"status\":\"" << golden_status
               << "\",\"verified_outputs_total\":" << golden_verified_total
               << ",\"verified_outputs_measured\":" << golden_verified_measured
               << ",\"verified_unique_pair_indices_all\":";
            write_idx_vec(sf, verified_pairs_all);
            sf << ",\"verified_unique_pair_indices_measured\":";
            write_idx_vec(sf, verified_pairs_measured);
            sf << ",\"unverified_overwritten_inputs_total\":" << st.overwritten_pairs
               << ",\"unverified_overwritten_inputs_measured\":" << meas_overwritten
               << ",\"scope_note\":\"Overwritten inputs in single-slot pending_ never execute matching and produce no output; golden verification checks strictly the actually produced frames against frame((seq-1)%unique_pairs) Q4/LR/7counts/ordered-Depth.\"},\n";
            sf << "  \"total_conservation_ok\": " << (total_conservation_ok ? "true" : "false")
               << ",\n";
            sf << "  \"measured_conservation_ok\": "
               << (measured_conservation_ok ? "true" : "false") << ",\n";
            sf << "  \"adapter_stats\": {\"submitted_pairs\":" << st.submitted_pairs
               << ",\"accepted_pairs\":" << st.accepted_pairs
               << ",\"rejected_pairs\":" << st.rejected_pairs
               << ",\"overwritten_pairs\":" << st.overwritten_pairs
               << ",\"trigger_failures\":" << st.trigger_failures
               << ",\"produced_frames\":" << st.produced_frames
               << ",\"processing_failures\":" << st.processing_failures
               << ",\"output_failures\":" << st.output_failures
               << ",\"unfinished_at_end\":" << total_unfinished << "},\n";
            if (final_task_stats.has_value()) {
                sf << "  \"scheduler_task_stats\": {\"trigger_count\":"
                   << final_task_stats->trigger_count
                   << ",\"enqueue_count\":" << final_task_stats->enqueue_count
                   << ",\"merged_trigger_count\":" << final_task_stats->merged_trigger_count
                   << ",\"execution_count\":" << final_task_stats->execution_count
                   << ",\"exception_count\":" << final_task_stats->exception_count << "},\n";
            } else {
                sf << "  \"scheduler_task_stats\": null,\n";
            }
            sf << "  \"warmup_ledger\": {\"planned\":" << args.warmup_inputs
               << ",\"supplied\":" << warm_supplied << ",\"accepted\":" << warm_accepted
               << ",\"submit_rejected\":" << warm_rejected
               << ",\"overwritten_in_pending\":" << warm_overwritten
               << ",\"processing_failed\":" << warm_failed << ",\"produced\":" << warm_produced
               << ",\"consumer_rejected\":" << warm_consumer_rej
               << ",\"unfinished_at_end\":" << warm_unfinished
               << ",\"unknown_unproduced\":" << warm_unknown << "},\n";
            sf << "  \"measured_ledger\": {\"planned\":" << args.measured_inputs
               << ",\"supplied\":" << meas_supplied << ",\"accepted\":" << meas_accepted
               << ",\"submit_rejected\":" << meas_rejected
               << ",\"overwritten_in_pending\":" << meas_overwritten
               << ",\"processing_failed\":" << meas_failed << ",\"produced\":" << meas_produced
               << ",\"consumer_rejected\":" << meas_consumer_rej
               << ",\"unfinished_at_end\":" << meas_unfinished
               << ",\"unknown_unproduced\":" << meas_unknown << "},\n";
            sf << "  \"measured_metrics\": {\n";
            sf << "    \"steady_completion_wall_s\": " << steady_completion_wall_s << ",\n";
            sf << "    \"nominal_supply_window_s\": " << nominal_supply_window_s << ",\n";
            sf << "    \"output_fps_over_completion_window\": "
               << (steady_completion_wall_s > 0.0
                       ? static_cast<double>(meas_produced) / steady_completion_wall_s
                       : 0.0)
               << ",\n";
            sf << "    \"output_fps_over_nominal_supply_window\": "
               << (nominal_supply_window_s > 0.0
                       ? static_cast<double>(meas_produced) / nominal_supply_window_s
                       : 0.0)
               << ",\n";
            sf << "    \"period_cpu_proc_ms\": " << steady_cpu_ms << ",\n";
            sf << "    \"period_user_ms\": " << steady_user_ms << ",\n";
            sf << "    \"period_sys_ms\": " << steady_sys_ms << ",\n";
            sf << "    \"period_cpu_cores_equiv\": "
               << (steady_completion_wall_s > 0.0 ? (steady_cpu_ms / 1000.0) / steady_completion_wall_s
                                                  : 0.0)
               << ",\n";
            sf << "    \"cpu_ms_per_produced_frame\": ";
            if (meas_produced > 0) sf << (steady_cpu_ms / static_cast<double>(meas_produced));
            else sf << "null";
            sf << ",\n";
            sf << "    \"period_voluntary_cs\": " << steady_vcsw << ",\n";
            sf << "    \"period_involuntary_cs\": " << steady_ivcsw << ",\n";
            sf << "    \"peak_rss_kib_ru_maxrss\": " << p6.maxrss_kib << ",\n";
            sf << "    \"steady_end_pss_kib_sampled\": " << p5.pss_kib << ",\n";
            sf << "    \"device_bytes_max\": " << max_device_bytes << ",\n";
            sf << "    \"cpu_workspace_bytes_max\": " << max_cpu_ws_bytes << ",\n";
            sf << "    \"speckle_workspace_bytes_max\": " << max_speckle_ws_bytes << ",\n";
            sf << "    \"speckle_workspace_relation\": \"" << speckle_ws_rel << "\",\n";
            sf << "    \"covered_unique_cpu_workspace_bytes_max\": " << covered_unique_ws_bytes
               << ",\n";
            sf << "    \"producer_lateness_ms\": ";
            write_stat_json(sf, meas_lateness_ms);
            sf << ",\n    \"submit_call_ms\": ";
            write_stat_json(sf, meas_submit_call_ms);
            sf << ",\n    \"queue_wait_ms\": ";
            write_stat_json(sf, meas_queue_wait_ms);
            sf << ",\n    \"processing_ms\": ";
            write_stat_json(sf, meas_proc_ms);
            sf << ",\n    \"input_to_output_age_exposure_ms\": ";
            write_stat_json(sf, meas_age_exposure_ms);
            sf << ",\n    \"input_to_output_age_planned_ms\": ";
            write_stat_json(sf, meas_age_planned_ms);
            sf << ",\n    \"speckle_pair_ms\": ";
            write_stat_json(sf, meas_speckle_pair_ms);
            sf << ",\n    \"worker_wait_ms\": ";
            write_stat_json(sf, meas_worker_wait_ms);
            sf << ",\n    \"host_overlap_ms\": ";
            write_stat_json(sf, meas_host_overlap_ms);
            sf << ",\n    \"actual_gpu_overlap_ms\": null\n";
            sf << "  },\n";
            sf << "  \"phase_breakdown\": {\n";
            auto write_phase_delta = [&](const char *label, const PhaseSnapshot &a,
                                         const PhaseSnapshot &b, bool comma) {
                sf << "    \"" << label << "\": {\"wall_ms\":"
                   << static_cast<double>(b.steady_ns - a.steady_ns) / 1e6
                   << ",\"cpu_proc_ms\":" << (b.cpu_proc_ms - a.cpu_proc_ms)
                   << ",\"user_ms\":" << (b.user_ms - a.user_ms)
                   << ",\"sys_ms\":" << (b.sys_ms - a.sys_ms)
                   << ",\"vcsw\":" << (b.vcsw - a.vcsw) << ",\"ivcsw\":" << (b.ivcsw - a.ivcsw)
                   << ",\"end_vm_rss_kib\":" << b.vm_rss_kib
                   << ",\"end_pss_kib_sampled\":" << b.pss_kib << "}" << (comma ? "," : "") << "\n";
            };
            write_phase_delta("init_preload", p0, p1, true);
            write_phase_delta("init_configure", p1, p2, true);
            write_phase_delta("warmup_supply", p2, p3, true);
            write_phase_delta("steady_supply", p3, p4, true);
            write_phase_delta("end_drain", p4, p5, true);
            write_phase_delta("teardown_stop", p5, p6, false);
            sf << "  },\n";
            sf << "  \"timestamp_notes\": \"All timestamps use steady_clock epoch nanoseconds via uav_nav::SteadyClock. task_start_ns comes from Scheduler::stats(kTaskId)->last_start_time; est_proc_start_ns = consume_ns - processing_time_ns. PSS values are point/periodic smaps_rollup samples, never claimed as exact continuous peaks. Device Buffer bytes are never summed with host RSS.\"\n";
            sf << "}\n";
        }

        std::cerr << "peak_rss_kib=" << p6.maxrss_kib << " planned=" << total_inputs
                  << " supplied=" << st.submitted_pairs << " accepted=" << st.accepted_pairs
                  << " overwritten=" << st.overwritten_pairs << " produced=" << st.produced_frames
                  << " failed=" << st.processing_failures << " output_failures=" << st.output_failures
                  << " unfinished=" << total_unfinished << " drained=" << int(drained)
                  << " conservation=" << int(total_conservation_ok && measured_conservation_ok)
                  << "\n";

        if (golden_err != 0) return golden_err;
        if (!drained || !total_conservation_ok || !measured_conservation_ok ||
            st.processing_failures > 0 || st.output_failures > 0 || st.rejected_pairs > 0) {
            return 7;
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ai2_fixed_rate_benchmark exception: " << e.what() << "\n";
        return 1;
    }
}
