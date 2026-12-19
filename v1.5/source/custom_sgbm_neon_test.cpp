#include "custom_sgbm_neon.hpp"
#include "custom_sgbm_path.hpp"
#include "custom_sgbm_select.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
#if !defined(__aarch64__)
#error Build this kernel test with an AArch64 compiler
#endif
int main() {
    std::uint32_t seed = 0x913215;
    auto random = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    int cases = 0;
    for (int D = 2; D <= 256; ++D)
        for (int iteration = 0; iteration < 30; ++iteration) {
            std::vector<int> prev(D), cost(D), got(D, -1);
            for (int d = 0; d < D; ++d) {
                prev[d] = random() % 142526;
                cost[d] = random() % 42526;
            }
            int p1 = random() % 100001, p2 = p1 + random() % (100001 - p1);
            int m = *std::min_element(prev.begin(), prev.end());
            int end = ace_unav::sensor::detail::neon_path_interior(cost.data(), prev.data(),
                                                                   got.data(), D, p1, p2, m);
            for (int d = 1; d < end; ++d) {
                int expected =
                    cost[d] + std::min({prev[d], prev[d - 1] + p1, prev[d + 1] + p1, m + p2}) - m;
                if (got[d] != expected) {
                    std::printf("path mismatch D=%d d=%d\n", D, d);
                    return 1;
                }
            }
            if (got[0] != -1 || got[D - 1] != -1) {
                std::puts("path boundary overwrite");
                return 1;
            }
            std::vector<std::int16_t> prev16(D), got16(D, -1), cost16(D);
            // Include the conservative signed-16 bound (2*(Cmax+P2) <= 32767).
            int max_cost = iteration % 2 ? 4725 : 12000;
            int narrow_p2 = iteration % 2 ? 11658 : 4383;
            int narrow_p1 = random() % (narrow_p2 + 1);
            for (int d = 0; d < D; ++d) {
                prev16[d] = random() % (max_cost + narrow_p2 + 1);
                cost[d] = cost16[d] = random() % (max_cost + 1);
            }
            m = *std::min_element(prev16.begin(), prev16.end());
            end = ace_unav::sensor::detail::neon_path16_interior(
                cost16.data(), prev16.data(), got16.data(), D, narrow_p1, narrow_p2, m);
            for (int d = 1; d < end; ++d) {
                int expected = cost[d] +
                               std::min({int(prev16[d]), prev16[d - 1] + narrow_p1,
                                         prev16[d + 1] + narrow_p1, m + narrow_p2}) -
                               m;
                if (got16[d] != expected) {
                    std::printf("int16 path mismatch D=%d d=%d\n", D, d);
                    return 1;
                }
            }
            if (got16[0] != -1 || got16[D - 1] != -1) {
                std::puts("int16 path boundary overwrite");
                return 1;
            }
            for (int d = end; d < D - 1; ++d)
                if (got16[d] != -1) {
                    std::puts("int16 path tail overwrite");
                    return 1;
                }
            std::array<std::vector<int>, 6> target;
            const int *planes[6];
            int first[6];
            for (int ch = 0; ch < 2; ++ch) {
                int cap = ch ? 127 : 256, v = random() % cap, l = random() % cap,
                    h = random() % cap;
                first[ch * 3] = v;
                first[ch * 3 + 1] = std::min({v, l, h});
                first[ch * 3 + 2] = std::max({v, l, h});
                for (int k = 0; k < 3; ++k)
                    target[ch * 3 + k].resize(D);
                for (int d = 0; d < D; ++d) {
                    v = random() % cap;
                    l = random() % cap;
                    h = random() % cap;
                    target[ch * 3][d] = v;
                    target[ch * 3 + 1][d] = std::min({v, l, h});
                    target[ch * 3 + 2][d] = std::max({v, l, h});
                }
            }
            for (int k = 0; k < 6; ++k)
                planes[k] = target[k].data();
            std::fill(got.begin(), got.end(), -1);
            end = ace_unav::sensor::detail::neon_bt_row(got.data(), planes, first, D);
            for (int d = 0; d < end; ++d) {
                int expected = 0;
                for (int ch = 0; ch < 2; ++ch) {
                    int k = ch * 3;
                    int e = std::min(
                        std::max({0, first[k] - target[k + 2][d], target[k + 1][d] - first[k]}),
                        std::max({0, target[k][d] - first[k + 2], first[k + 1] - target[k][d]}));
                    expected += ch ? e : e / 4;
                }
                if (got[d] != expected) {
                    std::printf("BT mismatch D=%d d=%d\n", D, d);
                    return 1;
                }
            }
            for (int d = end; d < D; ++d)
                if (got[d] != -1) {
                    std::puts("BT tail overwrite");
                    return 1;
                }
            std::array<std::vector<std::uint8_t>, 6> bytes;
            const std::uint8_t *byte_planes[6];
            for (int k = 0; k < 6; ++k) {
                bytes[k].assign(target[k].begin(), target[k].end());
                byte_planes[k] = bytes[k].data();
            }
            std::vector<int> got8(D, -1);
            int end8 = ace_unav::sensor::detail::neon_bt8_row(got8.data(), byte_planes, first, D);
            for (int d = 0; d < end8; ++d)
                if (got8[d] != got[d]) {
                    std::printf("byte BT mismatch D=%d d=%d\n", D, d);
                    return 1;
                }
            for (int d = end8; d < D; ++d)
                if (got8[d] != -1) {
                    std::puts("byte BT tail overwrite");
                    return 1;
                }
            std::vector<std::uint8_t> got_u8(D, 0xFF);
            int end_u8 = ace_unav::sensor::detail::neon_bt8_row_u8(got_u8.data(), byte_planes, first, D);
            for (int d = 0; d < end_u8; ++d)
                if (int(got_u8[d]) != got[d]) {
                    std::printf("compact u8 BT mismatch D=%d d=%d got=%u exp=%d\n", D, d, got_u8[d], got[d]);
                    return 1;
                }
            for (int d = end_u8; d < D; ++d)
                if (got_u8[d] != 0xFF) {
                    std::puts("compact u8 BT tail overwrite");
                    return 1;
                }
            for (int pattern = 0; pattern < 4; ++pattern) {
                std::vector<std::int16_t> values(D);
                for (auto &v : values)
                    v = pattern == 0 ? INT16_MAX : random() % (pattern == 1 ? 3 : 32768);
                auto expected = ace_unav::sensor::detail::argmin(values.data(), D, false);
                auto actual = ace_unav::sensor::detail::argmin(values.data(), D, true);
                int index = int(std::min_element(values.begin(), values.end()) - values.begin());
                if (actual != expected || actual.second != index || actual.first != values[index]) {
                    std::puts("NEON argmin16 mismatch");
                    return 1;
                }
                std::vector<int> wide(values.begin(), values.end());
                for (auto &v : wide)
                    v *= 19;
                if (ace_unav::sensor::detail::argmin(wide.data(), D, true) !=
                    ace_unav::sensor::detail::argmin(wide.data(), D, false)) {
                    std::puts("NEON argmin32 mismatch");
                    return 1;
                }
                for (int n : {0, 1, D / 2, D}) {
                    int em = n ? *std::min_element(values.begin(), values.begin() + n) : INT16_MAX;
                    int ew = n ? *std::min_element(wide.begin(), wide.begin() + n) : INT32_MAX;
                    if (ace_unav::sensor::detail::competitor_min(values.data(), n, true) != em ||
                        ace_unav::sensor::detail::competitor_min(wide.data(), n, true) != ew) {
                        std::puts("NEON competitor tail mismatch");
                        return 1;
                    }
                }
            }
            for (bool first : {false, true}) {
                std::vector<int> state(D), sum(D, 100), expected_sum(D, 100);
                const int mm = *std::min_element(prev.begin(), prev.end());
                int minimum = ace_unav::sensor::detail::path_step(
                    cost.data(), prev.data(), state.data(), sum.data(), D, p1, p2, true, mm, first);
                int expected_min = INT32_MAX;
                for (int d = 0; d < D; ++d) {
                    int value = std::min(prev[d], mm + p2);
                    if (d)
                        value = std::min(value, prev[d - 1] + p1);
                    if (d + 1 < D)
                        value = std::min(value, prev[d + 1] + p1);
                    value += cost[d] - mm;
                    expected_min = std::min(expected_min, value);
                    if (state[d] != value ||
                        sum[d] != (SGM_OPT_FUSE ? (first ? value : 100 + value) : 100)) {
                        std::puts("fused path32 mismatch");
                        return 1;
                    }
                }
                if (SGM_OPT_CACHE_MIN && minimum != expected_min) {
                    std::puts("cached minimum32 mismatch");
                    return 1;
                }
                std::vector<std::int16_t> c16(D), p16(D), s16(D, 100), o16(D);
                for (int d = 0; d < D; ++d) {
                    c16[d] = cost[d] % 4726;
                    p16[d] = prev[d] % 5526;
                }
                int m16 = *std::min_element(p16.begin(), p16.end());
                minimum = ace_unav::sensor::detail::path_step(
                    c16.data(), p16.data(), o16.data(), s16.data(), D, 200, 800, true, m16, first);
                expected_min = INT32_MAX;
                for (int d = 0; d < D; ++d) {
                    int value = std::min(int(p16[d]), m16 + 800);
                    if (d)
                        value = std::min(value, p16[d - 1] + 200);
                    if (d + 1 < D)
                        value = std::min(value, p16[d + 1] + 200);
                    value += c16[d] - m16;
                    expected_min = std::min(expected_min, value);
                    if (o16[d] != value ||
                        s16[d] != (SGM_OPT_FUSE ? (first ? value : 100 + value) : 100)) {
                        std::puts("fused path16 mismatch");
                        return 1;
                    }
                }
                if (SGM_OPT_CACHE_MIN && minimum != expected_min) {
                    std::puts("cached minimum16 mismatch");
                    return 1;
                }
            }
            ++cases;
        }
    // N4 C1 boundary & narrow-limit stress cases: d=0/D-1 extremes, max narrow bounds, odd/even D.
    for (int D : {2, 3, 7, 8, 9, 15, 16, 17, 127, 128, 129, 255, 256}) {
        for (bool first : {false, true}) {
            const int cmax = 4725, p1 = 200, p2 = 800;
            std::vector<std::int16_t> c16(D), p16(D), s16(D, 300), o16(D);
            for (int pattern = 0; pattern < 4; ++pattern) {
                for (int d = 0; d < D; ++d) {
                    if (pattern == 0) { c16[d] = cmax; p16[d] = cmax + p2; }
                    else if (pattern == 1) { c16[d] = 0; p16[d] = (d == 0 || d == D - 1) ? 0 : cmax + p2; }
                    else if (pattern == 2) { c16[d] = (d % 2) ? cmax : 0; p16[d] = (d == 1 || d == D - 2) ? 0 : cmax + p2; }
                    else { c16[d] = (d * 37) % (cmax + 1); p16[d] = (d * 53) % (cmax + p2 + 1); }
                }
                int m16 = *std::min_element(p16.begin(), p16.end());
                std::fill(s16.begin(), s16.end(), 300);
                int minimum = ace_unav::sensor::detail::path_step(
                    c16.data(), p16.data(), o16.data(), s16.data(), D, p1, p2, true, m16, first);
                int expected_min = INT32_MAX;
                for (int d = 0; d < D; ++d) {
                    int v = std::min(int(p16[d]), m16 + p2);
                    if (d) v = std::min(v, int(p16[d - 1]) + p1);
                    if (d + 1 < D) v = std::min(v, int(p16[d + 1]) + p1);
                    v += c16[d] - m16;
                    expected_min = std::min(expected_min, v);
                    if (o16[d] != v || s16[d] != (SGM_OPT_FUSE ? (first ? v : 300 + v) : 300)) {
                        std::printf("C1 stress path16 mismatch D=%d pat=%d d=%d\n", D, pattern, d);
                        return 1;
                    }
                }
                if (SGM_OPT_CACHE_MIN && minimum != expected_min) {
                    std::printf("C1 stress min16 mismatch D=%d pat=%d\n", D, pattern);
                    return 1;
                }
                if (SGM_NEON_FINAL_ARGMIN && SGM_NEON_PATH_SLIDE && SGM_OPT_FUSE && D >= 8 && D <= 256) {
                    std::vector<std::int16_t> s16_c2(D, 300), o16_c2(D);
                    if (pattern == 2) {
                        for (int d = 0; d < D; ++d) s16_c2[d] = std::int16_t(1000 + ((d % 8 == 0) ? 0 : 10));
                    } else if (pattern == 3) {
                        std::fill(s16_c2.begin(), s16_c2.end(), std::int16_t(15000));
                    }
                    int argkey = -1;
                    int min_c2 = ace_unav::sensor::detail::path_step(
                        c16.data(), p16.data(), o16_c2.data(), s16_c2.data(), D, p1, p2, true, m16, first, &argkey);
                    auto ref_arg = ace_unav::sensor::detail::argmin(s16_c2.data(), D, false);
                    int exp_key = ref_arg.first * 256 + ref_arg.second;
                    if (min_c2 != minimum || o16_c2 != o16 || argkey != exp_key) {
                        std::printf("C2 fused argmin mismatch D=%d pat=%d got=(%d,%d) exp=(%d,%d)\n",
                                    D, pattern, argkey >> 8, argkey & 255, ref_arg.first, ref_arg.second);
                        return 1;
                    }
                    ++cases;
                }
                ++cases;
            }
        }
    }
    // N6 C3 BT upper bound (2*63 + 63 = 189 <= 255) & cross-vector tail check.
    for (int D : {2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256}) {
        std::array<std::vector<std::uint8_t>, 6> bytes;
        const std::uint8_t *byte_planes[6];
        // Intensity: a=0 (low=0, high=0), b=255 (bl=255, bh=255) -> dist=255 -> 255/4=63.
        // Gradient: a=0 (low=0, high=0), b=126 (bl=126, bh=126) -> dist=126. Total = 189.
        const int first_max[6] = {0, 0, 0, 0, 0, 0};
        for (int k = 0; k < 6; ++k) {
            bytes[k].assign(D, k < 3 ? 255 : 126);
            byte_planes[k] = bytes[k].data();
        }
        std::vector<std::uint8_t> got_u8(D, 0xEE);
        int end_u8 = ace_unav::sensor::detail::neon_bt8_row_u8(got_u8.data(), byte_planes, first_max, D);
        for (int d = 0; d < end_u8; ++d) {
            if (got_u8[d] != 189) {
                std::printf("C3 max BT mismatch D=%d d=%d got=%u exp=189\n", D, d, got_u8[d]);
                return 1;
            }
        }
        for (int d = end_u8; d < D; ++d) {
            if (got_u8[d] != 0xEE) {
                std::puts("C3 max BT tail overwrite");
                return 1;
            }
        }
        ++cases;
    }
    std::printf("PASS %d AArch64 NEON BT/path/argmin/competitor/fused-state fixed-point kernel "
                "cases (path_slide=%d final_argmin=%d raw8_window=%d); not a device performance "
                "measurement\n",
                cases, SGM_NEON_PATH_SLIDE, SGM_NEON_FINAL_ARGMIN, SGM_NEON_RAW8_WINDOW);
}
