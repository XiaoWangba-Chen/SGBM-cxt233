#include "custom_sgbm.hpp"
#include "fixed_worker.hpp"
#include "custom_sgbm_avx2.hpp"
#include "custom_sgbm_select.hpp"
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
using namespace ace_unav::sensor;
void require(bool v, const char *text) {
    if (!v)
        throw std::runtime_error(text);
}
void compare(const cv::Mat &a, const cv::Mat &b, CustomSgbmConfig c) {
    cv::Mat expected, actual, selected_r, selected_s;
    SgmDebug r, s;
    reference_sgm(a, b, c, expected, &r, nullptr, &selected_r);
    CustomSgbm optimized(c);
    optimized.compute(a, b, actual, nullptr, &s, &selected_s);
    require(cv::countNonZero(expected != actual) == 0, "reference output mismatch");
    require(cv::countNonZero(selected_r != selected_s) == 0, "pre-speckle selection mismatch");
    require(r.cost == s.cost, "BT/window mismatch");
    require(r.sum == s.sum, "sum mismatch");
    require(r.directions == s.directions, "path recurrence mismatch");
    SgmFeatures fa, fb;
    fa.prepare(a, c.prefilter_cap);
    fb.prepare(b, c.prefilter_cap);
    SgmDiagnostics diag;
    optimized.compute_prepared(fa, fb, actual, nullptr, &s, &selected_s, &diag);
    require(cv::countNonZero(expected != actual) == 0, "prepared output mismatch");
    require(cv::countNonZero(selected_r != diag.unique) == 0, "diagnostic unique mismatch");
    require(r.cost == s.cost && r.sum == s.sum && r.directions == s.directions,
            "prepared intermediates mismatch");
    const int x0 = std::max(0, c.minimum_disparity + c.disparities - 1);
    const int x1 = std::min(a.cols, a.cols + c.minimum_disparity);
    for (int y = 0; y < a.rows; ++y)
        for (int x = x0; x < x1; ++x) {
            auto begin = r.sum.begin() + (std::size_t(y) * (x1 - x0) + x - x0) * c.disparities;
            int best = int(std::min_element(begin, begin + c.disparities) - begin);
            require(diag.wta.ptr<short>(y)[x] == (best + c.minimum_disparity) * 16,
                    "raw WTA diagnostic mismatch");
        }
    const int invalid = (c.minimum_disparity - 1) * 16;
    require(cv::countNonZero((diag.unique != invalid) & (diag.wta == invalid)) == 0,
            "unique increased coverage");
    require(cv::countNonZero((actual != invalid) & (diag.unique == invalid)) == 0,
            "speckle increased coverage");
    if (c.paths == 5) {
        cv::Mat combined5, combined3, selected3, separate3, pre3;
        reference_sgm(a, b, c, combined5, nullptr, nullptr, nullptr, &combined3, &selected3);
        auto c3 = c;
        c3.paths = 3;
        reference_sgm(a, b, c3, separate3, nullptr, nullptr, &pre3);
        require(cv::countNonZero(combined5 != expected) == 0 &&
                    cv::countNonZero(combined3 != separate3) == 0 &&
                    cv::countNonZero(selected3 != pre3) == 0,
                "shared reference traversal mismatch");
    }
    // Exercise identical independent workspaces in both persistent worker arrangements.
    for (int mode : {1, 2}) {
        FixedWorker right_worker;
        std::unique_ptr<FixedWorker> left_worker;
        if (mode == 2) left_worker = std::make_unique<FixedWorker>();
        CustomSgbm left_matcher(c), right_matcher(c);
        cv::Mat left_output, right_output;
        run_pair(&right_worker, left_worker.get(),
            [&] { left_matcher.compute(a, b, left_output); },
            [&] { right_matcher.compute(a, b, right_output); });
        require(cv::countNonZero(expected != left_output) == 0 &&
                cv::countNonZero(expected != right_output) == 0, "parallel reference mismatch");
    }
    if (CustomSgbm::avx2_available()) {
        auto ac = c;
        ac.kernel = SgmKernel::Avx2;
        CustomSgbm avx(ac);
        avx.compute(a, b, actual, nullptr, &s, &selected_s);
        require(cv::countNonZero(expected != actual) == 0, "AVX2 output mismatch");
        require(cv::countNonZero(selected_r != selected_s) == 0, "AVX2 pre-speckle mismatch");
        require(r.cost == s.cost && r.sum == s.sum && r.directions == s.directions,
                "AVX2 intermediates mismatch");
        avx.compute_prepared(fa, fb, actual);
        require(cv::countNonZero(expected != actual) == 0, "AVX2 prepared mismatch");
        ac.kernel = SgmKernel::Auto;
        CustomSgbm(ac).compute(a, b, actual);
        require(cv::countNonZero(expected != actual) == 0, "auto dispatch mismatch");
    }
    if (CustomSgbm::neon_available()) {
        c.kernel = SgmKernel::Neon;
        CustomSgbm neon(c);
        neon.compute(a, b, actual, nullptr, &s, &selected_s);
        require(cv::countNonZero(expected != actual) == 0, "NEON output mismatch");
        require(cv::countNonZero(selected_r != selected_s) == 0, "NEON pre-speckle mismatch");
        require(r.cost == s.cost && r.sum == s.sum && r.directions == s.directions,
                "NEON intermediate mismatch");
    }
}

void check_reusable_speckle_on_image(const cv::Mat &a, const cv::Mat &b,
                                     const CustomSgbmConfig &base) {
    auto ref_cfg = base, opt_cfg = base;
    ref_cfg.speckle_reuse_workspace = false;
    opt_cfg.speckle_reuse_workspace = true;
    CustomSgbm ref(ref_cfg), opt(opt_cfg);
    cv::Mat expected, actual;
    for (int repeat = 0; repeat < 3; ++repeat) {
        ref.compute(a, b, expected);
        opt.compute(a, b, actual);
        require(cv::countNonZero(expected != actual) == 0, "reusable speckle Q4 mismatch");
    }
}
#if defined(__x86_64__) || defined(__i386__)
template <class T> void check_avx_path(cv::RNG &random) {
    const int max_cost = sizeof(T) == 2 ? 4725 : 42525;
    const int p1 = sizeof(T) == 2 ? 200 : 100000, p2 = sizeof(T) == 2 ? 6197 : 100000;
    const int bound = max_cost + p2;
    for (int D = 2; D <= 256; ++D)
        for (int trial = 0; trial < 4; ++trial)
            for (bool first : {false, true}) {
                // Tight allocations expose neighbor loads beyond either disparity edge under ASan.
                std::vector<T> cost(D), prev(D), out(D), sum(D), expected(D), scores(D);
                for (int d = 0; d < D; ++d) {
                    cost[d] = T(trial % 2 ? random.uniform(0, max_cost + 1) : max_cost);
                    prev[d] = T(trial < 2 ? bound : random.uniform(0, bound + 1));
                    sum[d] = T((sizeof(T) == 2 ? 2 : 4) * bound);
                }
                if (trial == 0)
                    prev[D / 2] = 0;
                const int m = *std::min_element(prev.begin(), prev.end());
                for (int d = 0; d < D; ++d) {
                    int value = cost[d] +
                                std::min({int(prev[d]), d ? prev[d - 1] + p1 : INT32_MAX,
                                          d + 1 < D ? prev[d + 1] + p1 : INT32_MAX, m + p2}) -
                                m;
                    expected[d] = T(value);
                    scores[d] = T(first ? value : sum[d] + value);
                }
                int key = -1;
                int minimum = detail::avx_path(cost.data(), prev.data(), out.data(), sum.data(), D,
                                               p1, p2, m, first, &key);
                require(out == expected, "AVX2 direct path boundary/range mismatch");
                if (SGM_OPT_FUSE)
                    require(sum == scores, "AVX2 direct fused sum mismatch");
                if (SGM_OPT_CACHE_MIN)
                    require(minimum == *std::min_element(expected.begin(), expected.end()),
                            "AVX2 direct cached minimum mismatch");
                if (SGM_FINAL_ARGMIN) {
                    auto winner = std::min_element(scores.begin(), scores.end());
                    require(key == int(*winner) * 256 + int(winner - scores.begin()),
                            "AVX2 final-path stable argmin mismatch");
                }
            }
}
#endif
int main() try {
    cv::setNumThreads(1);
    {
        FixedWorker worker;
        for (bool throw_left : {false, true}) {
            bool caught = false;
            try {
                run_pair(&worker, nullptr,
                    [&] { if (throw_left) throw std::runtime_error("left"); },
                    [&] { if (!throw_left) throw std::runtime_error("right"); });
            } catch (const std::runtime_error &) { caught = true; }
            require(caught, "worker exception lost");
            worker.submit([] {}); worker.wait();
        }
    }
    cv::RNG random(0x39420421);
    int cases = 0;
#if defined(__x86_64__) || defined(__i386__)
    if (CustomSgbm::avx2_available()) {
        check_avx_path<std::int16_t>(random);
        check_avx_path<std::int32_t>(random);
    }
#endif
    if (SGM_AVX_ALIGNED) {
        detail::StateBuffer<int> aligned(31);
        require(reinterpret_cast<std::uintptr_t>(aligned.data()) % 32 == 0,
                "state alignment mismatch");
    }
    for (int paths : {3, 5})
        for (int minD : {0, -16})
            for (int pattern = 0; pattern < 7; ++pattern) {
                // ROI ensures a non-contiguous stride.
                cv::Mat storage(26, 57, CV_8U);
                random.fill(storage, cv::RNG::UNIFORM, 0, 256);
                cv::Mat a = storage(cv::Rect(2, 1, 48, 24)), b = a.clone();
                if (pattern == 0) {
                    a.setTo(80);
                    b.setTo(80);
                }
                if (pattern == 1)
                    for (int y = 0; y < a.rows; ++y)
                        for (int x = 0; x < a.cols; ++x)
                            a.at<unsigned char>(y, x) = b.at<unsigned char>(y, x) =
                                ((x / 3) % 2) * 200;
                if (pattern >= 2) {
                    const double shift = minD < 0 ? -4 : 4;
                    cv::Mat transform = (cv::Mat_<double>(2, 3) << 1, 0,
                                         -shift - (pattern == 3 ? 0.5 : 0), 0, 1, 0);
                    cv::warpAffine(a, b, transform, a.size(), cv::INTER_LINEAR,
                                   cv::BORDER_REPLICATE);
                    if (pattern == 4)
                        b += 20;
                    if (pattern == 5)
                        b(cv::Rect(20, 0, 8, 24)).setTo(0);
                }
                CustomSgbmConfig c;
                c.paths = paths;
                c.minimum_disparity = minD;
                c.disparities = 16;
                c.speckle_size = pattern % 2 ? 0 : 5;
                compare(a, b, c);
                if (pattern % 2 == 0 && paths == 3 && minD == 0)
                    check_reusable_speckle_on_image(a, b, c);
                ++cases;
            }
    // Exhaustive binary rows on very small images and two-disparity searches.
    for (int bits = 0; bits < 256; ++bits) {
        cv::Mat a(3, 8, CV_8U), b(3, 8, CV_8U);
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 8; ++x) {
                a.at<unsigned char>(y, x) = ((bits >> x) & 1) * 255;
                b.at<unsigned char>(y, x) = ((bits >> ((x + 1) % 8)) & 1) * 255;
            }
        CustomSgbmConfig c;
        c.disparities = 2;
        c.block_size = 3;
        c.paths = bits % 2 ? 3 : 5;
        c.speckle_size = 0;
        compare(a, b, c);
        ++cases;
    }
    for (int i = 0; i < 30; ++i) {
        cv::Mat a(7 + i % 5, 23 + i % 7, CV_8U), b(a.size(), CV_8U);
        random.fill(a, cv::RNG::UNIFORM, 0, 256);
        random.fill(b, cv::RNG::UNIFORM, 0, 256);
        CustomSgbmConfig c;
        c.disparities = 2 + i % 9;
        c.minimum_disparity = i % 2 ? -c.disparities : 0;
        c.paths = i % 2 ? 3 : 5;
        c.block_size = 3 + 2 * (i % 3);
        c.speckle_size = 3;
        compare(a, b, c);
        ++cases;
    }
    // Exercise both sides of the int16 dispatch bound, including wide-state fallback.
    for (int paths : {3, 5})
        for (int p2 : {800, 1828, 1829, 6197, 6198, 11658, 11659, 100000})
            for (int D : {15, 16, 17, 31, 32, 33}) {
                cv::Mat a(9, 55, CV_8U), b(a.size(), CV_8U);
                random.fill(a, cv::RNG::UNIFORM, 0, 256);
                random.fill(b, cv::RNG::UNIFORM, 0, 256);
                CustomSgbmConfig c;
                c.disparities = D;
                c.paths = paths;
                c.p2 = p2;
                c.p1 = p2 == 100000 ? 100000 : 200;
                c.speckle_size = 0;
                compare(a, b, c);
                ++cases;
            }
    for (int disparities : {2, 3, 9})
        for (int uniqueness : {0, 100}) {
            cv::Mat a(7, 23, CV_8U), b(a.size(), CV_8U);
            random.fill(a, cv::RNG::UNIFORM, 0, 256);
            random.fill(b, cv::RNG::UNIFORM, 0, 256);
            CustomSgbmConfig c;
            c.disparities = disparities;
            c.uniqueness = uniqueness;
            compare(a, b, c);
            check_reusable_speckle_on_image(a, b, c);
            ++cases;
        }
    for (int paths : {3, 5})
        for (int cap : {1, 63}) {
            cv::Mat a(11, 37, CV_8U), b(a.size(), CV_8U);
            random.fill(a, cv::RNG::UNIFORM, 0, 256);
            random.fill(b, cv::RNG::UNIFORM, 0, 256);
            CustomSgbmConfig c;
            c.disparities = 9;
            c.paths = paths;
            c.prefilter_cap = cap;
            c.block_size = 15;
            c.p1 = c.p2 = 100000;
            compare(a, b, c);
            ++cases;
        }
    // Domains narrower/shorter than the window stress both clamped-row reuse and edge loops.
    for (int paths : {3, 5})
        for (int minimum : {0, -1})
            for (int block : {3, 15})
                for (int width : {2, 3})
                    for (int height : {1, 2}) {
                        cv::Mat a(height, width, CV_8U), b(a.size(), CV_8U);
                        random.fill(a, cv::RNG::UNIFORM, 0, 256);
                        random.fill(b, cv::RNG::UNIFORM, 0, 256);
                        CustomSgbmConfig cfg;
                        cfg.paths = paths;
                        cfg.minimum_disparity = minimum;
                        cfg.disparities = 2;
                        cfg.block_size = block;
                        cfg.speckle_size = 0;
                        compare(a, b, cfg);
                        ++cases;
                    }
    for (int D : {7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256})
        for (int paths : {3, 5})
            for (int p2 : {800, 100000}) {
                cv::Mat a(3, D + 7, CV_8U), b(a.size(), CV_8U);
                random.fill(a, cv::RNG::UNIFORM, 0, 256);
                random.fill(b, cv::RNG::UNIFORM, 0, 256);
                CustomSgbmConfig c;
                c.disparities = D;
                c.paths = paths;
                c.p2 = p2;
                c.minimum_disparity = paths == 3 ? 0 : -D;
                c.speckle_size = 0;
                compare(a, b, c);
                ++cases;
            }
    // Reusing prepared buffers across content, shape and cap changes must never reuse old pixels.
    SgmFeatures fa, fb;
    for (int paths : {3, 5})
        for (int cap : {1, 63}) {
            CustomSgbmConfig cfg;
            cfg.disparities = 9;
            cfg.paths = paths;
            cfg.prefilter_cap = cap;
            CustomSgbm matcher(cfg);
            for (int pass = 0; pass < 4; ++pass) {
                cv::Mat x(3 + pass * 2, 17 + pass * 3, CV_8U), y(x.size(), CV_8U), actual, expected;
                random.fill(x, cv::RNG::UNIFORM, 0, 256);
                random.fill(y, cv::RNG::UNIFORM, 0, 256);
                fa.prepare(x, cap);
                fb.prepare(y, cap);
                matcher.compute_prepared(fa, fb, actual);
                reference_sgm(x, y, cfg, expected);
                require(cv::countNonZero(actual != expected) == 0, "reused feature mismatch");
                ++cases;
            }
        }
    bool incompatible = false;
    cv::Mat bad(4, 140, CV_8U, cv::Scalar(0)), unused;
    fa.prepare(bad, 1);
    fb.prepare(bad, 1);
    try {
        CustomSgbm().compute_prepared(fa, fb, unused);
    } catch (const std::invalid_argument &) {
        incompatible = true;
    }
    require(incompatible, "prepared cap mismatch accepted");
    SgmFeatures empty;
    incompatible = false;
    try {
        CustomSgbm().compute_prepared(empty, empty, unused);
    } catch (const std::invalid_argument &) {
        incompatible = true;
    }
    require(incompatible, "empty prepared features accepted");
    fa.prepare(bad, 63);
    cv::Mat different(5, 140, CV_8U, cv::Scalar(0));
    fb.prepare(different, 63);
    incompatible = false;
    try {
        CustomSgbm().compute_prepared(fa, fb, unused);
    } catch (const std::invalid_argument &) {
        incompatible = true;
    }
    require(incompatible, "prepared size mismatch accepted");
    // Lane boundaries, tiny domains, ties, saturated legal scores and eligible competitor
    // intervals.
    for (int D = 2; D <= 256; ++D)
        for (int trial = 0; trial < 12; ++trial) {
            std::vector<std::int16_t> v(D);
            for (auto &q : v)
                q = std::int16_t(random.uniform(0, trial % 2 ? 32768 : 4));
            if (trial == 0)
                std::fill(v.begin(), v.end(), INT16_MAX);
            int best = int(std::min_element(v.begin(), v.end()) - v.begin());
            auto result = detail::argmin(v.data(), D, false);
            require(result.first == v[best] && result.second == best, "argmin16 tie/tail mismatch");
            std::vector<int> wide(v.begin(), v.end());
            for (auto &q : wide)
                q *= 19;
            auto w = detail::argmin(wide.data(), D, false);
            require(w.first == wide[best] && w.second == best, "argmin32 tie/tail mismatch");
#if defined(__x86_64__) || defined(__i386__)
            if (CustomSgbm::avx2_available()) {
                require(detail::avx_argmin(v.data(), D) == result, "AVX2 argmin16 mismatch");
                require(detail::avx_argmin(wide.data(), D) == w, "AVX2 argmin32 mismatch");
                for (int n = 0; n <= D; ++n) {
                    require(detail::avx_min(v.data(), n) ==
                                detail::competitor_min(v.data(), n, false),
                            "AVX2 competitor16 mismatch");
                    require(detail::avx_min(wide.data(), n) ==
                                detail::competitor_min(wide.data(), n, false),
                            "AVX2 competitor32 mismatch");
                }
            }
#endif
            if (CustomSgbm::neon_available()) {
                require(detail::argmin(v.data(), D, true) == result, "NEON argmin16 mismatch");
                require(detail::argmin(wide.data(), D, true) == w, "NEON argmin32 mismatch");
            }
        }
    for (int winner : {0, 127, 255}) {
        std::vector<int> scores(256, 712625);
        scores[winner] = 712624;
        auto result = detail::argmin(scores.data(), 256, false);
        require(result.first == 712624 && result.second == winner,
                "packed argmin upper bound mismatch");
    }
    cv::Mat a(48, 96, CV_8U), b;
    random.fill(a, cv::RNG::UNIFORM, 0, 256);
    b = cv::Mat::zeros(a.size(), CV_8U);
    a(cv::Rect(8, 0, 88, 48)).copyTo(b(cv::Rect(0, 0, 88, 48)));
    CustomSgbmConfig c;
    c.disparities = 16;
    c.speckle_size = 0;
    cv::Mat d;
    CustomSgbm(c).compute(a, b, d);
    int good = 0, total = 0;
    for (int y = 5; y < 43; ++y)
        for (int x = 24; x < 88; ++x) {
            ++total;
            good += std::abs(d.at<short>(y, x) - 128) <= 8;
        }
    require(good > total * 0.95, "known displacement recovery");
    a.setTo(80);
    b.setTo(80);
    CustomSgbm(c).compute(a, b, d);
    require(cv::countNonZero(d > 0) == 0, "flat region generated positive disparity");
    bool rejected = false;
    try {
        c.block_size = 4;
        CustomSgbm invalid(c);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "invalid config accepted");
    rejected = false;
    try {
        CustomSgbm().compute(cv::Mat(), b, d);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "empty input accepted");
    std::cout
        << "PASS " << cases
        << " reference/intermediate cases; known disparity, flat region, invalid inputs; NEON="
        << CustomSgbm::neon_available() << "; AVX2=" << CustomSgbm::avx2_available() << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
