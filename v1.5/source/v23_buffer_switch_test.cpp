#include "opencl_sgm.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ace_unav::sensor;

namespace {
void set_env(const char* k, const char* v) {
    if (v) ::setenv(k, v, 1);
    else ::unsetenv(k);
}
void clear_opt_env() {
    const char* keys[] = {
        "SGBM_PROFILE", "SGBM_OMIT_BT_SCRATCH", "SGBM_FUSE_MIN_WGS_PER_CU",
        "SGBM_SGM_HOST_OPT", "SGBM_SGM_BIDIR_H", "SGBM_SGM_WG_H0", "SGBM_SGM_WG_H1", "SGBM_SGM_WG_V",
        "SGBM_SGM_MODE", "SGBM_SGM_MODE_H0", "SGBM_SGM_MODE_H1", "SGBM_SGM_MODE_V",
        "SGBM_SGM_SUB_WG", "SGBM_SGM_SUB_WG_H0", "SGBM_SGM_SUB_WG_H1", "SGBM_SGM_SUB_WG_V",
        "SGBM_SGM_ROLLING_MIN", "SGBM_SGM_COALESCED_SUB8", "SGBM_SGM_PREFETCH_C", "SGBM_SGM_FUSE_WTA",
        "AI1_BT_BLOCK_REGISTER_X", "AI1_BLOCK_SLIDE_X", "AI1_BLOCK_SLIDE_Y", "AI1_WTA_COOP_LANES",
        "AI1_BT_VEC4", "AI1_BLOCK_VEC4", "AI1_WTA_TOP4", "AI1_BT_H_FUSED", "AI1_BT_BLOCK_LOCAL8"
    };
    for (auto k : keys) ::unsetenv(k);
}
void apply_j7_env() {
    clear_opt_env();
    set_env("SGBM_PROFILE", "1");
    set_env("SGBM_OMIT_BT_SCRATCH", "1");
    set_env("AI1_BT_BLOCK_REGISTER_X", "16");
    set_env("AI1_BLOCK_SLIDE_Y", "4");
    set_env("AI1_WTA_COOP_LANES", "4");
    set_env("SGBM_SGM_BIDIR_H", "1");
    set_env("SGBM_SGM_WG_H0", "32");
    set_env("SGBM_SGM_MODE_V", "4");
    set_env("SGBM_SGM_SUB_WG_V", "8");
    set_env("SGBM_SGM_WG_V", "16");
    set_env("SGBM_SGM_ROLLING_MIN", "1");
    set_env("SGBM_SGM_COALESCED_SUB8", "1");
    set_env("SGBM_SGM_PREFETCH_C", "2");
    set_env("SGBM_SGM_FUSE_WTA", "1");
    set_env("SGBM_SGM_HOST_OPT", "1");
}
void check_mat_eq(const cv::Mat& a, const cv::Mat& b, const std::string& label) {
    if (a.size() != b.size() || a.type() != b.type())
        throw std::runtime_error(label + ": size/type mismatch");
    for (int y = 0; y < a.rows; ++y)
        for (int x = 0; x < a.cols; ++x)
            if (a.at<short>(y, x) != b.at<short>(y, x))
                throw std::runtime_error(label + ": mismatch at y=" + std::to_string(y) + " x=" + std::to_string(x) +
                                         " exp=" + std::to_string(a.at<short>(y, x)) + " got=" + std::to_string(b.at<short>(y, x)));
}
void check_vec_eq(const std::vector<int>& a, const std::vector<int>& b, const std::string& label) {
    if (a.size() != b.size())
        throw std::runtime_error(label + ": vector size mismatch");
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i])
            throw std::runtime_error(label + ": vector mismatch at idx=" + std::to_string(i) +
                                     " exp=" + std::to_string(a[i]) + " got=" + std::to_string(b[i]));
}
void require_cond(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("ASSERT FAILED: " + msg);
}
bool compute_narrow(const CustomSgbmConfig& c) {
    const int max_cost = (2 * c.prefilter_cap + 63) * c.block_size * c.block_size;
    return 2 * (max_cost + c.p2) <= 32767 &&
           max_cost + c.p2 + c.p1 <= 32767 &&
           c.paths * (max_cost + c.p2) <= 32767;
}
} // namespace

int main(int argc, char** argv) try {
    cv::setNumThreads(1);
    std::vector<std::pair<cv::Mat, cv::Mat>> pairs;
    if (argc >= 2) {
        std::string root = argv[1];
        std::ifstream pf(root + "/pairs.txt");
        std::string name;
        while (std::getline(pf, name) && pairs.size() < 4) {
            cv::Mat l = cv::imread(root + "/left/" + name, cv::IMREAD_GRAYSCALE);
            cv::Mat r = cv::imread(root + "/right/" + name, cv::IMREAD_GRAYSCALE);
            if (!l.empty() && !r.empty()) pairs.emplace_back(l, r);
        }
    }
    if (pairs.empty()) {
        cv::RNG rng(20261129);
        for (int i = 0; i < 4; ++i) {
            cv::Mat l(96, 320, CV_8UC1), r(96, 320, CV_8UC1);
            rng.fill(l, cv::RNG::UNIFORM, 0, 256);
            rng.fill(r, cv::RNG::UNIFORM, 0, 256);
            pairs.emplace_back(l, r);
        }
    }

    // ONE persistent OpenClSgm instance subjected to continuous multi-frame reuse & config switches
    OpenClSgm persistent_sgm;
    uint64_t frame_seq = 1;
    int total_steps = 0;

    auto run_step = [&](const std::string& label, size_t pair_idx, int minD, int D, int K,
                        int p1, int p2, int tile, bool ring, bool check_dbg, bool check_diag,
                        uint64_t tok) -> ClMetrics {
        const auto& pr = pairs[pair_idx % pairs.size()];
        const cv::Mat& a = (minD < 0) ? pr.second : pr.first;
        const cv::Mat& b = (minD < 0) ? pr.first : pr.second;
        const int W = a.cols, H = a.rows;

        CustomSgbmConfig c;
        c.kernel = (tile > 0) ? SgmKernel::OpenClSgmStreaming : SgmKernel::OpenClSgmWtaGpuFeatures;
        c.minimum_disparity = minD;
        c.disparities = D;
        c.block_size = K;
        c.p1 = p1;
        c.p2 = p2;
        c.streaming_tile = tile;
        c.streaming_ring = ring;
        c.cl_work_group = 16;
        c.cl_layout = 4;
        c.cl_sgm_wg = 16;
        c.gpu_feature_frame_token = tok;

        auto cpu_c = c;
        cpu_c.kernel = SgmKernel::Scalar;
        cv::Mat exp_disp, exp_sel;
        SgmDebug exp_dbg;
        SgmDiagnostics exp_diag;
        CustomSgbm(cpu_c).compute(a, b, exp_disp, nullptr,
                                  check_dbg ? &exp_dbg : nullptr,
                                  &exp_sel,
                                  check_diag ? &exp_diag : nullptr);

        const bool narrow = compute_narrow(c);
        cv::Mat got_sel(H, W, CV_16S, cv::Scalar((minD - 1) * 16));
        SgmDebug got_dbg;
        SgmDiagnostics got_diag;
        ClMetrics m = persistent_sgm.run_with_gpu_features(
            a.ptr<uint8_t>(), b.ptr<uint8_t>(), W, H, c, narrow, got_sel,
            check_dbg ? &got_dbg : nullptr,
            check_diag ? &got_diag : nullptr);

        check_mat_eq(exp_sel, got_sel, label + " [pre-speckle Q4]");
        if (check_diag) {
            check_mat_eq(exp_diag.wta, got_diag.wta, label + " [diag wta]");
            check_mat_eq(exp_diag.unique, got_diag.unique, label + " [diag unique]");
        }
        if (check_dbg) {
            check_vec_eq(exp_dbg.cost, got_dbg.cost, label + " [debug cost]");
            check_vec_eq(exp_dbg.sum, got_dbg.sum, label + " [debug sum]");
            for (int d = 0; d < 3; ++d)
                check_vec_eq(exp_dbg.directions[d], got_dbg.directions[d], label + " [debug Lr dir=" + std::to_string(d) + "]");
        }
        ++total_steps;
        std::cout << "PASS step=" << total_steps << " [" << label << "] bytes=" << m.device_bytes
                  << " bts=" << m.bt_scratch_allocated << " fmode=" << m.active_fmode
                  << " bt_fuse=" << m.active_bt_fusion_x << " wta=" << m.active_wta_coop
                  << " fast_q=" << m.fast_queue_active << " prof=" << m.events_profiled
                  << " launches=" << m.launches << "\n" << std::flush;
        return m;
    };

    // 1. Multi-frame stereo reuse (Left + Right feature swap) with J7 (bt_scratch_ omitted, FUSE_WTA=1, Profile=1)
    apply_j7_env();
    auto m1L = run_step("J7-FUSE1-Left-Prof1", 0, 0, 128, 5, 200, 800, 32, true, false, false, frame_seq);
    auto m1R = run_step("J7-FUSE1-Right-Prof1", 0, -128, 128, 5, 200, 800, 32, true, false, false, frame_seq);
    require_cond(!m1L.bt_scratch_allocated && !m1R.bt_scratch_allocated, "J7 FUSE1 must omit bt_scratch_");
    require_cond(m1L.active_fmode == 1 && m1L.events_profiled && !m1L.fast_queue_active, "J7 Prof1 flags");
    require_cond(m1R.writes == 0, "Right side must reuse resident GPU features");

    // 2. Consecutive frame reuse + switch to Prod mode (Profile=0 -> fast queue, zero events, real bytes & launches!)
    ++frame_seq;
    set_env("SGBM_PROFILE", "0");
    auto m2L = run_step("J8-Prod-Left-Prof0", 1, 0, 128, 5, 200, 800, 32, true, false, false, frame_seq);
    auto m2R = run_step("J8-Prod-Right-Prof0", 1, -128, 128, 5, 200, 800, 32, true, false, false, frame_seq);
    require_cond(!m2L.events_profiled && m2L.fast_queue_active, "Prod mode must activate fast queue without events");
    require_cond(!m2L.bt_scratch_allocated && m2L.device_bytes == m1L.device_bytes && m2L.launches > 0,
                 "Prod mode must preserve exact non-zero device_bytes and launches");

    // 3. Switch back to Profile=1 + FUSE_WTA=2 (A2 group reduction) WITH OMIT_BT_SCRATCH=1 still set -> MUST allocate bt_scratch_!
    ++frame_seq;
    set_env("SGBM_PROFILE", "1");
    set_env("SGBM_SGM_FUSE_WTA", "2");
    auto m3 = run_step("A2-FUSE2-MustKeepScratch", 2, 0, 128, 5, 200, 800, 32, true, false, true, frame_seq);
    require_cond(m3.active_fmode == 2 && m3.bt_scratch_allocated, "A2 (FUSE_WTA=2) MUST allocate bt_scratch_");
    require_cond(m3.device_bytes > m1L.device_bytes, "A2 allocation must include bt_scratch_ bytes");

    // 4. Switch to FUSE_WTA=0 (AI1 coop WTA=4) with OMIT_BT_SCRATCH=1 -> omits bt_scratch_ again!
    ++frame_seq;
    set_env("SGBM_SGM_FUSE_WTA", "0");
    auto m4 = run_step("J3-FUSE0-CoopWTA4-OmitScratch", 3, 0, 128, 5, 200, 800, 32, true, false, true, frame_seq);
    require_cond(m4.active_fmode == 0 && m4.active_wta_coop == 4 && !m4.bt_scratch_allocated,
                 "FUSE_WTA=0 + BIDIR_H + BT_REG16 can omit bt_scratch_");

    // 5. Horizontal Mode 4 (BIDIR_H=0, MODE=4) + OMIT_BT_SCRATCH=1 + FUSE_WTA=1 -> omits bt_scratch_, binds placeholder rolling_ safely!
    ++frame_seq;
    set_env("SGBM_SGM_BIDIR_H", "0");
    set_env("SGBM_SGM_MODE", "4");
    set_env("SGBM_SGM_SUB_WG", "8");
    set_env("SGBM_SGM_WG", "16");
    set_env("SGBM_SGM_FUSE_WTA", "1");
    auto m5 = run_step("HorizMode4-FUSE1-OmitScratch", 0, -128, 128, 5, 200, 800, 32, true, true, true, frame_seq);
    require_cond(!m5.bt_scratch_allocated && m5.active_bidir_h == 0 && m5.active_mode_h0 == 4,
                 "Horiz Mode 4 with Debug readback must omit bt_scratch_ safely");

    // 6. Disable BT register fusion (AI1_BT_BLOCK_REGISTER_X=1) while OMIT_BT_SCRATCH=1 -> MUST allocate bt_scratch_!
    ++frame_seq;
    set_env("AI1_BT_BLOCK_REGISTER_X", "1");
    auto m6 = run_step("BtFusionOff-MustKeepScratch", 1, 0, 128, 5, 200, 800, 32, true, false, false, frame_seq);
    require_cond(m6.bt_scratch_allocated && m6.active_bt_fusion_x == 1,
                 "Disabling BT fusion must re-allocate bt_scratch_");

    // 7. Re-enable BT register fusion, test A3 (FUSE_WTA=3) on narrow int16 vs wide int32 (P2=40000) and forced A2 fallback!
    apply_j7_env();
    set_env("SGBM_SGM_FUSE_WTA", "3");
    ++frame_seq;
    auto m7_i16 = run_step("A3-NarrowInt16", 2, 0, 128, 5, 200, 800, 32, true, false, false, frame_seq);
    require_cond(m7_i16.active_fmode == 1 && !m7_i16.bt_scratch_allocated, "A3 narrow should pick A1 and omit scratch");

    ++frame_seq;
    auto m7_i32 = run_step("A3-WideInt32-AutoA2Scratch", 2, 0, 128, 5, 1800, 40000, 32, true, true, true, frame_seq);
    require_cond(m7_i32.active_fmode == 2 && m7_i32.bt_scratch_allocated,
                 "A3 wide int32 fallback to A2 MUST automatically allocate bt_scratch_");

    ++frame_seq;
    set_env("SGBM_FUSE_MIN_WGS_PER_CU", "32");
    auto m7_a3_fb = run_step("A3-ForcedLocalFallbackToA2", 3, -128, 128, 5, 200, 800, 32, true, false, false, frame_seq);
    require_cond(m7_a3_fb.active_fmode == 2 && m7_a3_fb.bt_scratch_allocated,
                 "A3 forced local_mem fallback to A2 MUST allocate bt_scratch_");

    // 8. FUSE_WTA=1 on wide int32 (P2=40000) with OMIT_BT_SCRATCH=1 -> omits bt_scratch_!
    apply_j7_env();
    ++frame_seq;
    auto m8_i32 = run_step("FUSE1-WideInt32-OmitScratch", 0, 0, 128, 5, 1800, 40000, 32, true, true, false, frame_seq);
    require_cond(m8_i32.active_fmode == 1 && !m8_i32.bt_scratch_allocated,
                 "FUSE1 wide int32 must omit bt_scratch_ cleanly");

    // 9. Non-D128 fallback (D=64) while BIDIR_H=1, MODE=0, FUSE_WTA=1, BT_REG=16, OMIT_BT_SCRATCH=1 are all set!
    // Because D!=128 disables BIDIR_H and falls back to mode_d[0]==0 (path16), bt_scratch_ MUST be allocated!
    ++frame_seq;
    auto m9_d64 = run_step("NonD128-BidirFallbackToMode0-MustKeepScratch", 1, 0, 64, 5, 200, 800, 32, true, true, true, frame_seq);
    require_cond(m9_d64.active_fmode == 0 && m9_d64.active_bidir_h == 0 && m9_d64.bt_scratch_allocated,
                 "Non-D128 fallback from BIDIR_H to mode 0 MUST allocate bt_scratch_");

    // 10. Non-K5 fallback (K=3) where AI1_BT_BLOCK_REGISTER_X=16 auto-disables -> MUST allocate bt_scratch_!
    ++frame_seq;
    auto m10_k3 = run_step("NonK5-BtRegFallback-MustKeepScratch", 2, 0, 128, 3, 72, 288, 32, true, false, false, frame_seq);
    require_cond(m10_k3.active_bt_fusion_x == 1 && m10_k3.bt_scratch_allocated,
                 "K=3 fallback must allocate bt_scratch_");

    // 11. Ring=0 and Tile transitions (T=16 -> T=64 -> non-streaming) on same instance
    ++frame_seq;
    auto m11_r0 = run_step("J7-Ring0-T32", 3, 0, 128, 5, 200, 800, 32, false, false, false, frame_seq);
    require_cond(!m11_r0.bt_scratch_allocated && m11_r0.active_ring == 0, "Ring=0 J7 must omit bt_scratch_");
    ++frame_seq;
    auto m11_t16 = run_step("J7-Ring1-T16", 0, 0, 128, 5, 200, 800, 16, true, false, false, frame_seq);
    ++frame_seq;
    auto m11_t64 = run_step("J7-Ring1-T64", 0, -128, 128, 5, 200, 800, 64, true, false, false, frame_seq);
    require_cond(m11_t16.device_bytes < m1L.device_bytes && m1L.device_bytes < m11_t64.device_bytes,
                 "Tile scaling T16 < T32 < T64 device_bytes monotonic check");

    std::cout << "ALL PASS v23_buffer_switch_test steps=" << total_steps << " mismatches=0\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL v23_buffer_switch_test: " << e.what() << "\n";
    return 1;
}
