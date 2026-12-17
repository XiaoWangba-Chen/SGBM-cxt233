#include "opencl_sgm.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ace_unav::sensor;

namespace {

struct ScalarRef {
    std::vector<int16_t> dir0, dir1, sum;
    std::vector<int32_t> min0, min1;
};

// Independent scalar 16-bit reference for bidirectional horizontal SGM (dir=0 L->R, dir=1 R->L).
ScalarRef scalar_bidir_h(const std::vector<int16_t>& C, int N, int H, int p1, int p2) {
    constexpr int D = 128;
    const size_t count = size_t(H) * size_t(N) * D;
    ScalarRef ref;
    ref.dir0.assign(count, 0);
    ref.dir1.assign(count, 0);
    ref.sum.assign(count, 0);
    ref.min0.assign(size_t(H) * size_t(N), 0);
    ref.min1.assign(size_t(H) * size_t(N), 0);

    for (int y = 0; y < H; ++y) {
        for (int dir = 0; dir < 2; ++dir) {
            std::vector<int16_t> prev(D, 0), cur(D, 0);
            int16_t prev_min = 0;
            for (int pos = 0; pos < N; ++pos) {
                const int x = (dir == 0) ? pos : (N - 1 - pos);
                const size_t base = (size_t(y) * N + x) * D;
                int16_t cur_min = 32767;
                if (pos == 0) {
                    for (int d = 0; d < D; ++d) {
                        cur[d] = C[base + d];
                        cur_min = std::min(cur_min, cur[d]);
                    }
                } else {
                    const int16_t vp2 = static_cast<int16_t>(prev_min + p2);
                    for (int d = 0; d < D; ++d) {
                        int16_t best = std::min(prev[d], vp2);
                        if (d > 0) best = std::min(best, static_cast<int16_t>(prev[d - 1] + p1));
                        if (d + 1 < D) best = std::min(best, static_cast<int16_t>(prev[d + 1] + p1));
                        const int16_t val = static_cast<int16_t>(C[base + d] + static_cast<int16_t>(best - prev_min));
                        cur[d] = val;
                        cur_min = std::min(cur_min, val);
                    }
                }
                auto& outL = (dir == 0) ? ref.dir0 : ref.dir1;
                auto& outMin = (dir == 0) ? ref.min0 : ref.min1;
                for (int d = 0; d < D; ++d) outL[base + d] = cur[d];
                outMin[size_t(y) * N + x] = static_cast<int32_t>(cur_min);
                prev.swap(cur);
                prev_min = cur_min;
            }
        }
        for (int x = 0; x < N; ++x) {
            const size_t base = (size_t(y) * N + x) * D;
            for (int d = 0; d < D; ++d) {
                ref.sum[base + d] = static_cast<int16_t>(ref.dir0[base + d] + ref.dir1[base + d]);
            }
        }
    }
    return ref;
}

void verify_vec16(const std::vector<int16_t>& got, const std::vector<int16_t>& exp,
                  int N, int H, const char* tag, int dir, int v27, bool dbg) {
    constexpr int D = 128;
    if (got.size() != exp.size()) throw std::runtime_error("size mismatch");
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < N; ++x) {
            const size_t base = (size_t(y) * N + x) * D;
            for (int d = 0; d < D; ++d) {
                if (got[base + d] != exp[base + d]) {
                    std::cerr << "FAIL " << tag << " v27=" << v27 << " debug=" << dbg
                              << " dir=" << dir << " y=" << y << " x=" << x << " d=" << d
                              << " expected=" << exp[base + d] << " actual=" << got[base + d] << "\n";
                    throw std::runtime_error("horizontal 16-bit mismatch");
                }
            }
        }
    }
}

void verify_min(const std::vector<int32_t>& got, const std::vector<int32_t>& exp,
                int N, int H, int dir, int v27) {
    if (got.size() != exp.size()) throw std::runtime_error("min size mismatch");
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < N; ++x) {
            const size_t idx = size_t(y) * N + x;
            if (got[idx] != exp[idx]) {
                std::cerr << "FAIL debugMin v27=" << v27 << " dir=" << dir
                          << " y=" << y << " x=" << x
                          << " expected=" << exp[idx] << " actual=" << got[idx] << "\n";
                throw std::runtime_error("horizontal min mismatch");
            }
        }
    }
}

std::vector<int16_t> make_cost(int N, int H, int pattern, std::mt19937& rng) {
    constexpr int D = 128;
    std::vector<int16_t> C(size_t(H) * N * D, 0);
    std::uniform_int_distribution<int> udist(0, 1500);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < N; ++x) {
            const size_t base = (size_t(y) * N + x) * D;
            for (int d = 0; d < D; ++d) {
                int v = 0;
                if (pattern == 0) v = udist(rng); // random
                else if (pattern == 1) v = 300; // flat
                else if (pattern == 2) v = ((x * 3 + d) % 7) * 100; // repetitive texture
                else if (pattern == 3) { // disparity 0 and 127 boundary minima + high cost elsewhere
                    v = (d == 0 || d == 127) ? ((x + y) & 1 ? 0 : 10) : 2500;
                } else if (pattern == 4) { // extreme cost near short safe limit (K=5 max BT*25 = 25*128=3200)
                    v = ((x + d + y) % 13 == 0) ? 0 : 3200;
                }
                C[base + d] = static_cast<int16_t>(v);
            }
        }
    }
    return C;
}

} // namespace

int main() try {
    OpenClSgm gpu;
    std::mt19937 rng(20261216);
    const int p1 = 200, p2 = 800;

    // 1. Direct horizontal kernel tests (pre-vertical S, dir0/dir1 L, debugMin)
    // Covers: N=1,2,3 (minimal odd/even), N=15,16,17 (cross-midpoint), N=688,689 (real right/left),
    // rows_h=1,3,5,7 (non-multiple of WG/16 -> inactive work-items), wg_h0 in {16,32,64},
    // prefetch_c in {0,1,2}, debug in {false,true}, patterns 0..4, switch 0->1->2->0 on same buffer!
    struct Case { int N; int H; int wg; int pf; int pat; };
    std::vector<Case> cases = {
        {1, 1, 32, 2, 0},
        {1, 3, 32, 2, 3},
        {2, 3, 32, 2, 0},
        {3, 5, 32, 2, 2},
        {15, 7, 32, 2, 3},
        {16, 4, 32, 2, 1},
        {17, 5, 32, 0, 4},
        {17, 5, 32, 1, 0},
        {33, 3, 16, 2, 0},
        {34, 5, 64, 2, 4},
        {688, 3, 32, 2, 0},
        {689, 3, 32, 2, 0},
        {689, 5, 32, 2, 3},
        // V2.8 H4 (WG=16, 1 row/WG) explicit coverage: odd/even, midpoint, d=0/127, extreme, N=688/689
        {1, 1, 16, 2, 0},
        {1, 3, 16, 2, 3},
        {2, 3, 16, 2, 0},
        {3, 5, 16, 2, 2},
        {15, 7, 16, 2, 3},
        {16, 4, 16, 2, 1},
        {17, 5, 16, 2, 4},
        {688, 3, 16, 2, 0},
        {689, 3, 16, 2, 0},
        {689, 5, 16, 2, 3},
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        auto C = make_cost(tc.N, tc.H, tc.pat, rng);
        auto ref = scalar_bidir_h(C, tc.N, tc.H, p1, p2);
        // Sequence 0 -> 1 -> 2 -> 0 -> 1 -> 2 with reuse_same_buf=true tests cache rebind & same-address updates
        for (bool dbg : {false, true}) {
            bool reuse = false;
            for (int v27 : {0, 1, 2, 0, 2, 1}) {
                auto out = gpu.debug_bidir_h(C, tc.N, tc.H, p1, p2, dbg, tc.wg, tc.pf, v27, reuse);
                reuse = true;
                const std::string exp_k = (v27 == 0) ? "path_bidir_coal_h16"
                                        : (v27 == 1) ? "path_bidir_coal_h16_h3"
                                                     : "path_bidir_coal_h16_h12";
                if (out.eff_kernel != exp_k) {
                    throw std::runtime_error("kernel mismatch: expected " + exp_k + " got " + out.eff_kernel);
                }
                if (out.wg != tc.wg) {
                    throw std::runtime_error("wg mismatch: expected " + std::to_string(tc.wg) + " got " + std::to_string(out.wg));
                }
                if (out.calls != 1 || out.dir1_early_returns != 1) {
                    throw std::runtime_error("call/dir1_early mismatch");
                }
                verify_vec16(out.sum, ref.sum, tc.N, tc.H, "S", -1, v27, dbg);
                if (dbg) {
                    verify_vec16(out.dir0, ref.dir0, tc.N, tc.H, "L0", 0, v27, dbg);
                    verify_vec16(out.dir1, ref.dir1, tc.N, tc.H, "L1", 1, v27, dbg);
                    verify_min(out.min0, ref.min0, tc.N, tc.H, 0, v27);
                    verify_min(out.min1, ref.min1, tc.N, tc.H, 1, v27);
                }
            }
        }
    }
    std::cout << "PASS direct horizontal scalar reference (" << cases.size() << " shapes x debug/prod x v27={0,1,2} switch & same-buf)\n";

    // 2. Explicit rejection test for invalid SGBM_SGM_BIDIR_H_V27 value (no silent fallback)
    bool rejected = false;
    try {
        auto C = make_cost(16, 2, 0, rng);
        setenv("SGBM_SGM_BIDIR_H_V27", "9", 1);
        CustomSgbmConfig cfg;
        cfg.kernel = SgmKernel::OpenClSgmStreaming;
        cfg.streaming_tile = 2;
        cfg.streaming_ring = true;
        cfg.cl_work_group = 16;
        cfg.cl_layout = 4;
        CustomSgbm m(cfg);
        cv::Mat l(8, 256, CV_8U, cv::Scalar(42)), r(8, 256, CV_8U, cv::Scalar(42)), disp;
        m.compute(l, r, disp);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    setenv("SGBM_SGM_BIDIR_H_V27", "0", 1);
    if (!rejected) throw std::runtime_error("invalid SGBM_SGM_BIDIR_H_V27 was not rejected");
    std::cout << "PASS explicit rejection for invalid SGBM_SGM_BIDIR_H_V27\n";

    // 3. End-to-end streaming multi-tile + tail tile test (cross-tile, odd/even widths, A2+A3 paired mode)
    CustomSgbmConfig c;
    c.kernel = SgmKernel::OpenClSgmStreaming;
    c.streaming_tile = 5; // 12 rows -> tiles 5, 5, 2 (tail tile!)
    c.streaming_ring = true;
    c.cl_work_group = 16;
    c.cl_layout = 4;
    c.defer_speckle = true;
    c.speckle_size = 0;
    c.gpu_feature_frame_token = 77;
    setenv("SGBM_SGM_BIDIR_H", "1", 1);
    setenv("SGBM_SGM_WG_H0", "32", 1);
    setenv("SGBM_SGM_MODE_V", "4", 1);
    setenv("SGBM_SGM_SUB_WG_V", "8", 1);
    setenv("SGBM_SGM_WG_V", "16", 1);
    setenv("SGBM_SGM_ROLLING_MIN", "1", 1);
    setenv("SGBM_SGM_COALESCED_SUB8", "1", 1);
    setenv("SGBM_SGM_PREFETCH_C", "2", 1);
    setenv("SGBM_SGM_FUSE_WTA", "1", 1);
    setenv("SGBM_SGM_HOST_OPT", "1", 1);
    setenv("SGBM_OMIT_BT_SCRATCH", "1", 1);
    setenv("AI1_BT_BLOCK_REGISTER_X", "16", 1);
    setenv("AI1_BLOCK_SLIDE_Y", "4", 1);
    setenv("SGBM_PAIR_COST_REUSE", "1", 1);
    setenv("SGBM_PAIR_PATCH_V2", "1", 1);
    setenv("SGBM_PAIR_CONTROL", "0", 1);
    setenv("SGBM_UD_WTA_V2", "0", 1);

    cv::RNG cvrng(20261216);
    CustomSgbm matcher(c);
    for (int W : {256, 257, 267}) { // even & odd widths -> even & odd N!
        cv::Mat l(12, W, CV_8U), r(12, W, CV_8U);
        cvrng.fill(l, cv::RNG::UNIFORM, 0, 256);
        cvrng.fill(r, cv::RNG::UNIFORM, 0, 256);
        cv::Mat exp_disp[2];
        SgmDebug exp_dbg[2];
        for (int side : {0, 1}) {
            auto cfg = c;
            cfg.minimum_disparity = -128 * side;
            reference_sgm(side ? r : l, side ? l : r, cfg, exp_disp[side], &exp_dbg[side]);
        }
        for (int wg_h0 : {32, 16, 32}) {
            setenv("SGBM_SGM_WG_H0", std::to_string(wg_h0).c_str(), 1);
            for (int v27 : {0, 1, 2, 0}) {
                setenv("SGBM_SGM_BIDIR_H_V27", std::to_string(v27).c_str(), 1);
                cv::Mat out_d[2], out_p[2];
                ClMetrics g[2];
                SgmDebug got[2];
                // Debug path
                PairOutput right_dbg{out_d[1], g[1], &got[1]};
                matcher.compute_pair(l, r, out_d[0], g[0], right_dbg, &got[0]);
                // Production path (debug == nullptr)
                PairOutput right_prod{out_p[1], g[1], nullptr};
                matcher.compute_pair(l, r, out_p[0], g[0], right_prod, nullptr);
                for (int side : {0, 1}) {
                    if (got[side].directions[0] != exp_dbg[side].directions[0]) throw std::runtime_error("e2e dir0 mismatch");
                    if (got[side].directions[1] != exp_dbg[side].directions[1]) throw std::runtime_error("e2e dir1 mismatch");
                    if (got[side].sum != exp_dbg[side].sum) throw std::runtime_error("e2e sum mismatch");
                    if (cv::countNonZero(out_d[side] != exp_disp[side]) != 0) throw std::runtime_error("e2e debug Q4 mismatch");
                    if (cv::countNonZero(out_p[side] != exp_disp[side]) != 0) throw std::runtime_error("e2e prod Q4 mismatch");
                }
            }
        }
    }
    std::cout << "PASS end-to-end streaming multi-tile + tail-tile (W=256,257,267 x wg={32,16,32} x v27={0,1,2,0} debug & prod)\n";

    // 4. V2.8 H5 merged L+R horizontal (WG=32, default-off) e2e + rejection tests
    bool h5_rejected_val = false;
    try {
        setenv("SGBM_SGM_WG_H0", "32", 1);
        setenv("SGBM_SGM_BIDIR_H_V27", "2", 1);
        setenv("SGBM_SGM_BIDIR_H_V28_H5", "2", 1);
        cv::Mat l(12, 256, CV_8U, cv::Scalar(42)), r(12, 256, CV_8U, cv::Scalar(42)), dl, dr;
        ClMetrics gl, gr;
        PairOutput ro{dr, gr, nullptr};
        matcher.compute_pair(l, r, dl, gl, ro, nullptr);
    } catch (const std::invalid_argument&) {
        h5_rejected_val = true;
    }
    if (!h5_rejected_val) throw std::runtime_error("invalid SGBM_SGM_BIDIR_H_V28_H5=2 was not rejected");

    bool h5_rejected_wg = false;
    try {
        setenv("SGBM_SGM_WG_H0", "16", 1);
        setenv("SGBM_SGM_BIDIR_H_V27", "2", 1);
        setenv("SGBM_SGM_BIDIR_H_V28_H5", "1", 1);
        cv::Mat l(12, 256, CV_8U, cv::Scalar(42)), r(12, 256, CV_8U, cv::Scalar(42)), dl, dr;
        ClMetrics gl, gr;
        PairOutput ro{dr, gr, nullptr};
        matcher.compute_pair(l, r, dl, gl, ro, nullptr);
    } catch (const std::invalid_argument&) {
        h5_rejected_wg = true;
    }
    setenv("SGBM_SGM_BIDIR_H_V28_H5", "0", 1);
    setenv("SGBM_SGM_WG_H0", "32", 1);
    if (!h5_rejected_wg) throw std::runtime_error("H5 with WG_H0=16 was not rejected");

    for (int W : {256, 257, 267}) {
        cv::Mat l(12, W, CV_8U), r(12, W, CV_8U);
        cvrng.fill(l, cv::RNG::UNIFORM, 0, 256);
        cvrng.fill(r, cv::RNG::UNIFORM, 0, 256);
        cv::Mat exp_disp[2];
        SgmDebug exp_dbg[2];
        for (int side : {0, 1}) {
            auto cfg = c;
            cfg.minimum_disparity = -128 * side;
            reference_sgm(side ? r : l, side ? l : r, cfg, exp_disp[side], &exp_dbg[side]);
        }
        setenv("SGBM_SGM_WG_H0", "32", 1);
        setenv("SGBM_SGM_BIDIR_H_V27", "2", 1);
        for (int h5 : {0, 1, 0, 1}) {
            setenv("SGBM_SGM_BIDIR_H_V28_H5", std::to_string(h5).c_str(), 1);
            cv::Mat out_d[2], out_p[2];
            ClMetrics g[2];
            SgmDebug got[2];
            PairOutput right_dbg{out_d[1], g[1], &got[1]};
            matcher.compute_pair(l, r, out_d[0], g[0], right_dbg, &got[0]);
            PairOutput right_prod{out_p[1], g[1], nullptr};
            matcher.compute_pair(l, r, out_p[0], g[0], right_prod, nullptr);
            for (int side : {0, 1}) {
                if (got[side].directions[0] != exp_dbg[side].directions[0]) throw std::runtime_error("h5 e2e dir0 mismatch");
                if (got[side].directions[1] != exp_dbg[side].directions[1]) throw std::runtime_error("h5 e2e dir1 mismatch");
                if (got[side].sum != exp_dbg[side].sum) throw std::runtime_error("h5 e2e sum mismatch");
                if (cv::countNonZero(out_d[side] != exp_disp[side]) != 0) throw std::runtime_error("h5 e2e debug Q4 mismatch");
                if (cv::countNonZero(out_p[side] != exp_disp[side]) != 0) throw std::runtime_error("h5 e2e prod Q4 mismatch");
            }
        }
    }
    setenv("SGBM_SGM_BIDIR_H_V28_H5", "0", 1);
    std::cout << "PASS V2.8 H5 merged L+R e2e + rejection (W=256,257,267 x h5={0,1,0,1} debug & prod)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "EXCEPTION: " << e.what() << "\n";
    return 1;
}
