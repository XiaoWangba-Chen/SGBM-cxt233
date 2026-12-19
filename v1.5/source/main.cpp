#include <array>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "ace_unav/sensor/stereo_depth_adapter.hpp"
#include "uav_nav/framework/application/uav_application.hpp"
#include "calibration.hpp"
#include "dual_options.hpp"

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
int main(int argc, char **argv) try {
    if (argc != 10) {
        std::cerr << "usage: sgbm_benchmark DATA THREADS SCALE WARMUP FRAMES DISPARITIES BACKEND PATHS PARALLEL_MODE\n";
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
    if(pairs.empty())return 4;
    const size_t unique_pairs=pairs.size();
    std::cerr<<"unique_pairs="<<unique_pairs<<" total_replay="<<frames+warmup<<"\n";
    uav_nav::MockClock clock{uav_nav::TimePoint::from_nanoseconds(1000000000)};
    uav_nav::framework::UavApplication app{clock};
    ace_unav::navigation::DepthFrame output;
    auto trigger = [&app](uav_nav::TaskId id) { return app.trigger(id); };
    auto consumer = [&output](ace_unav::navigation::DepthFrame f) { output = std::move(f); return true; };
    ace_unav::sensor::StereoDepthAdapterConfig config;
    config.number_of_disparities = std::stoi(argv[6]);
    const std::string backend = argv[7];
    config.opencv_parallel = backend == "opencv_pair";
    const bool split_a = backend == "split_a_neon" || backend == "split_a_avx2";
    const bool split_b = backend == "split_b_neon" || backend == "split_b_avx2";
    config.custom_split = split_a ? 1 : split_b ? 2 : 0;
    if (!config.custom_split && !config.opencv_parallel && backend != "opencv" && backend != "scalar" && backend != "neon" && backend != "avx2" && backend != "clbt" && backend != "clblock" && backend != "clsgm" && backend != "clsgm_wta" && backend != "gpu_features" && backend != "gpu_stream") return 2;
    config.backend = (backend == "opencv" || config.opencv_parallel) ? ace_unav::sensor::StereoDepthBackend::OpenCvSgbm : ace_unav::sensor::StereoDepthBackend::CustomSgbm;
    config.custom_paths = std::stoi(argv[8]);
    config.custom_neon = backend == "neon" || backend == "split_a_neon" || backend == "split_b_neon";
    const ace_unav::sensor::DualOptions dual;
    if((dual.paired() || dual.v2) && backend!="gpu_stream")
        throw std::invalid_argument("dual experiments require gpu_stream");
    config.custom_kernel=config.custom_split?7:backend=="avx2"?1:backend=="clbt"?2:backend=="clblock"?3:backend=="clsgm"?4:backend=="clsgm_wta"?5:backend=="gpu_features"?6:backend=="gpu_stream"?7:0;
    if(auto*p=std::getenv("SGBM_STREAM_TILE"))config.custom_stream_tile=std::stoi(p);
    config.custom_stream_ring=std::getenv("SGBM_STREAM_RING")&&std::string(std::getenv("SGBM_STREAM_RING"))!="0";
    if(auto*p=std::getenv("SGBM_CL_TILE"))config.cl_tile=std::stoi(p);
    if(auto*p=std::getenv("SGBM_CL_LAYOUT"))config.cl_layout=std::stoi(p);
    if(auto*p=std::getenv("SGBM_CL_WG"))config.cl_work_group=std::stoi(p);
    if(auto*p=std::getenv("SGBM_CL_PREFETCH"))config.cl_prefetch=std::stoi(p)!=0;
    if(auto*p=std::getenv("SGBM_CL_COMPACT"))config.cl_compact=std::stoi(p)!=0;
    if(auto*p=std::getenv("SGBM_SGM_WG"))config.cl_sgm_wg=std::stoi(p);
    if(auto*p=std::getenv("SGBM_SGM_TILE"))config.cl_sgm_tile=std::stoi(p);
    if(auto*p=std::getenv("SGBM_WTA_LAYOUT"))config.cl_wta_layout=std::stoi(p);
    config.custom_parallel = std::stoi(argv[9]);
    const char *prof_env = std::getenv("SGBM_PROFILE");
    config.profile_stages = prof_env != nullptr && std::strcmp(prof_env, "0") != 0 && prof_env[0] != '\0';
    const char *reference_dir = std::getenv("SGBM_REFERENCE_DIR");
    const char* q4dir=std::getenv("SGBM_Q4_DIR");
    config.retain_debug_images = reference_dir != nullptr || q4dir!=nullptr;
    // Spatial quantities follow the image scale; dimensionless rules and metric range stay fixed.
    config.block_size = scale == 0.5 ? 3 : 5; // odd integer nearest 5*scale
    config.speckle_window_size = std::lround(100*scale*scale);
    config.speckle_range = std::max(1, int(std::lround(2*scale)));
    config.left_right_max_difference_px = 1.5*scale;
    config.sample_step = std::max(1, int(std::lround(4*scale)));
    std::cerr << std::setprecision(12) << "parallel=" << config.custom_parallel
              << " kernel=" << backend << " neon_available=" << ace_unav::sensor::CustomSgbm::neon_available()
              << " avx2_available=" << ace_unav::sensor::CustomSgbm::avx2_available()
              << " split=" << config.custom_split << " profile=" << config.profile_stages << " K=" << config.block_size
              << " speckle_size=" << config.speckle_window_size << " speckle_range=" << config.speckle_range
              << " LR=" << config.left_right_max_difference_px << " sample_step=" << config.sample_step << '\n';
    if (std::getenv("SGBM_BUILD_INFO")) std::cerr << cv::getBuildInformation() << '\n';
    std::cerr << "backend=" << backend << " paths=" << config.custom_paths << '\n';
    auto &adapter = app.add<ace_unav::sensor::StereoDepthAdapter>(
        ace_unav::navigation::kModuleStereoDepthAdapter, clock, calib, config, trigger, consumer);
    if (!app.start()) return 5;
    std::cerr << "opencv=" << CV_VERSION << " threads=" << cv::getNumThreads()
              << " size=" << calib.camera0.image_width << 'x' << calib.camera0.image_height
              << " disparities=" << config.number_of_disparities << '\n';
    std::cout << std::setprecision(12);
    std::cout << "frame,processing_ms,submit_wait_ms,cpu_ms,sampled,matched,valid,left_positive,right_outside,lr_candidates,lr_rejected,remap_ms,left_ms,right_ms,pair_ms,lr_ms,depth_ms,post_ms";
    for (auto side : {"left", "right"})
        for (auto stage : {"prep", "bt", "window", "aggregate", "select", "speckle", "convert"})
            std::cout << ',' << side << '_' << stage << "_ms";
    for(auto side:{"left","right"})for(auto field:{"gather_ms","patch_ms","h2d","feature_gpu","bt_gpu","block_gpu","bt_block_fused","d2h","device_copy_ms","wait","enqueue","h2d_bytes","d2h_bytes","reads","waits","path0","path1","path2","wta_gpu","device_bytes","launches","writes","box_h","box_v","bt_rows","horizontal_rows","halo_repeat_rows","device_copy_bytes","device_copies","events_profiled","bt_scratch_allocated","fast_queue_active","active_fmode","active_fuse_sub_wg","active_bt_fusion_x","active_slide_y","active_wta_coop","active_bidir_h","active_mode_h0","active_mode_h1","active_mode_v","active_ring"})std::cout<<','<<side<<'_'<<field;
    std::cout << ",voluntary_cs,involuntary_cs,worker_wait_ms,host_overlap_ms,post_overlap_ms,post_tail_ms,cpu_workspace_bytes,speckle_workspace_bytes,match_overlap_ms";
    for(auto side:{"left","right"})for(auto field:{"all_event_sum_ms","kern_event_sum_ms","transfer_copy_ms","gpu_span_ms","gpu_gap_ms","profiled_events"})std::cout<<','<<side<<'_'<<field;
    std::cout << '\n';
    const char* fixed_env=std::getenv("SGBM_FIXED_FPS");const double fixed_fps=fixed_env?std::stod(fixed_env):0.0;
    if(fixed_fps<0||fixed_fps>120)return 2;
    const auto feed_start=Clock::now();std::uint64_t submitted_inputs=0,dropped_inputs=0,completed_inputs=0;
    for (size_t i = 0; i < static_cast<size_t>(frames+warmup); ++i) {
        if(fixed_fps>0){const auto deadline=feed_start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(double(i)/fixed_fps));std::this_thread::sleep_until(deadline);if(Clock::now()>deadline+std::chrono::milliseconds(1)){++dropped_inputs;continue;}}
        auto p = pairs[i%unique_pairs];
        p.frame_sequence = p.camera0_image_sequence = p.camera1_image_sequence = i + 1;
        p.camera0_exposure_time = p.camera1_exposure_time = clock.now();
        rusage before{}; getrusage(RUSAGE_SELF, &before);
        const double cpu_start = cpu_ms();
        const auto start = Clock::now();
        const auto accepted = adapter.submit(std::move(p));
        const bool drained = app.scheduler().notify_clock_changed_and_wait(std::chrono::seconds(30)).completed();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const double cpu = cpu_ms() - cpu_start;
        rusage after{}; getrusage(RUSAGE_SELF, &after);
        if (!accepted.accepted() || !accepted.task_scheduled || !drained || output.frame_sequence != i + 1) return 6;
        ++submitted_inputs;++completed_inputs;
        if (i >= static_cast<size_t>(warmup)) {
            std::cout << i - warmup << ',' << output.processing_time_ns / 1e6 << ',' << elapsed << ','
                      << cpu << ',' << output.sampled_pixels << ',' << output.matched_pixels << ','
                      << output.valid_returns;
            const auto &p = adapter.last_profile();
            std::cout << ',' << p.left_positive << ',' << p.right_outside << ',' << p.lr_candidates << ',' << p.lr_rejected
                      << ',' << p.remap_ms << ',' << p.left_ms << ',' << p.right_ms << ',' << p.pair_ms << ',' << p.lr_ms << ',' << p.depth_ms << ',' << p.post_ms;
            for (const auto &t : {p.left, p.right})
                std::cout << ',' << t.preprocess_ms << ',' << t.bt_ms << ',' << t.window_ms << ',' << t.aggregate_ms << ',' << t.select_ms << ',' << t.speckle_ms << ',' << t.convert_ms;
            for(const auto&t:{p.left,p.right}){const auto&g=t.gpu;std::cout<<','<<g.gather_ms<<','<<g.patch_ms<<','<<g.h2d_ms<<','<<g.feature_ms<<','<<g.bt_ms<<','<<g.block_ms<<','<<g.bt_block_fused_ms<<','<<g.d2h_ms<<','<<g.device_copy_ms<<','<<g.wait_ms<<','<<g.enqueue_ms<<','<<g.h2d_bytes<<','<<g.d2h_bytes<<','<<g.reads<<','<<g.waits<<','<<g.path0_ms<<','<<g.path1_ms<<','<<g.path2_ms<<','<<g.wta_ms<<','<<g.device_bytes<<','<<g.launches<<','<<g.writes<<','<<g.box_h_ms<<','<<g.box_v_ms<<','<<g.bt_rows<<','<<g.horizontal_rows<<','<<g.halo_repeat_rows<<','<<g.device_copy_bytes<<','<<g.device_copies<<','<<int(g.events_profiled)<<','<<int(g.bt_scratch_allocated)<<','<<int(g.fast_queue_active)<<','<<g.active_fmode<<','<<g.active_fuse_sub_wg<<','<<g.active_bt_fusion_x<<','<<g.active_slide_y<<','<<g.active_wta_coop<<','<<g.active_bidir_h<<','<<g.active_mode_h0<<','<<g.active_mode_h1<<','<<g.active_mode_v<<','<<g.active_ring;}
            std::cout << ',' << after.ru_nvcsw-before.ru_nvcsw << ',' << after.ru_nivcsw-before.ru_nivcsw << ',' << p.worker_wait_ms << ',' << p.host_overlap_ms << ',' << p.post_overlap_ms << ',' << p.post_tail_ms << ',' << p.cpu_workspace_bytes << ',' << p.speckle_workspace_bytes << ',' << p.match_overlap_ms;
            for(const auto&t:{p.left,p.right}){const auto&g=t.gpu;std::cout<<','<<g.all_event_sum_ms<<','<<g.kern_event_sum_ms<<','<<g.transfer_copy_ms<<','<<g.gpu_span_ms<<','<<g.gpu_gap_ms<<','<<g.profiled_events;}
            std::cout << '\n';
        }
        if(q4dir){
            // Exact ordered depth coordinates plus LR counters; after timed work.
            const auto& dp=adapter.last_profile();
            std::string lrkey=std::string(q4dir)+"/frame"+std::to_string(i%unique_pairs)+"-lr.png";
            if(std::filesystem::exists(lrkey)){
                auto expected=cv::imread(lrkey,cv::IMREAD_UNCHANGED);
                if(cv::countNonZero(expected!=dp.lr_decisions)){std::cerr<<"LR decision mismatch frame="<<i<<'\n';return 14;}
            }else if(!cv::imwrite(lrkey,dp.lr_decisions))return 15;
            std::vector<float> values;
            for(auto n:std::array<uint64_t,7>{output.sampled_pixels,output.matched_pixels,output.valid_returns,dp.left_positive,dp.right_outside,dp.lr_candidates,dp.lr_rejected})values.push_back(float(n));
            for(const auto& pt:output.hit_points_c0)for(int k=0;k<3;++k)values.push_back(pt[k]);
            std::string depthkey=std::string(q4dir)+"/frame"+std::to_string(i%unique_pairs)+"-depth.bin";
            if(std::filesystem::exists(depthkey)){
                std::ifstream f(depthkey,std::ios::binary);std::vector<char> expected((std::istreambuf_iterator<char>(f)),{});
                if(expected.size()!=values.size()*sizeof(float)||std::memcmp(expected.data(),values.data(),expected.size())){
                    std::cerr<<"depth/LR coordinate mismatch frame="<<i<<" expected_bytes="<<expected.size()<<" actual_bytes="<<values.size()*sizeof(float)<<'\n';return 13;
                }
            }else {std::ofstream f(depthkey,std::ios::binary);f.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));}

            const auto&p=adapter.last_profile();
            for(int side=0;side<2;++side){const auto&actual=side?p.right_disparity:p.disparity;
                std::string key=std::string(q4dir)+"/frame"+std::to_string(i%unique_pairs)+"-side"+std::to_string(side)+".png";
                cv::Mat encoded;actual.convertTo(encoded,CV_16U,1,32768);
                if(std::filesystem::exists(key)){auto expected=cv::imread(key,cv::IMREAD_UNCHANGED);int bad=cv::countNonZero(encoded!=expected);if(bad){std::cerr<<"Q4 mismatch frame="<<i<<" side="<<side<<" count="<<bad<<'\n';return 11;}}
                else if(!cv::imwrite(key,encoded))return 12;
            }
        }
        if (reference_dir) {
            // This happens AFTER both wall/CPU samples and outside adapter processing time.
            const auto &p = adapter.last_profile();
            ace_unav::sensor::CustomSgbmConfig c;
            c.disparities = config.number_of_disparities; c.block_size = config.block_size;
            c.p1 = 8*c.block_size*c.block_size; c.p2 = 32*c.block_size*c.block_size;
            c.speckle_size = config.speckle_window_size; c.speckle_range = config.speckle_range;
            c.paths = config.custom_paths;
            for (int side = 0; side < 2; ++side) {
                if (side) c.minimum_disparity = -c.disparities;
                std::string key = std::string(reference_dir)+"/s"+argv[3]+"-d"+argv[6]+"-k"+std::to_string(c.block_size)+"-p"+argv[8]+"-i"+std::to_string(i)+"-side"+std::to_string(side)+".png";
                cv::Mat expected;
                if (std::filesystem::exists(key)) expected = cv::imread(key, cv::IMREAD_UNCHANGED);
                if (expected.empty()) {
                    ace_unav::sensor::reference_sgm(side ? p.rectified1 : p.rectified0,
                        side ? p.rectified0 : p.rectified1, c, expected);
                    // PNG unsigned offset stores every signed Q4 value losslessly.
                    cv::Mat encoded; expected.convertTo(encoded, CV_16U, 1, 32768);
                    if (!cv::imwrite(key, encoded)) return 10;
                } else expected.convertTo(expected, CV_16S, 1, -32768);
                const auto &actual = side ? p.right_disparity : p.disparity;
                int mismatch = cv::countNonZero(expected != actual);
                std::cerr << "reference frame=" << i << " side=" << side << " mismatches=" << mismatch << '\n';
                if (mismatch) return 9;
            }
        }
    }
    app.stop();
    if(fixed_fps>0){const double wall=std::chrono::duration<double>(Clock::now()-feed_start).count();std::cerr<<"fixed_fps_summary target="<<fixed_fps<<" incoming="<<frames+warmup<<" submitted="<<submitted_inputs<<" completed="<<completed_inputs<<" dropped="<<dropped_inputs<<" wall_s="<<wall<<" completed_fps="<<(wall>0?completed_inputs/wall:0)<<"\n";}
    const auto stats = adapter.stats();
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cerr << "peak_rss_kib=" << usage.ru_maxrss << " produced=" << stats.produced_frames
              << " rejected=" << stats.rejected_pairs << " processing_failures=" << stats.processing_failures
              << " output_failures=" << stats.output_failures << '\n';
    return stats.processing_failures || stats.output_failures || stats.rejected_pairs ? 7 : 0;
}
catch(const std::invalid_argument& error) {
    std::cerr<<"unsupported configuration: "<<error.what()<<'\n';
    return 2;
}
