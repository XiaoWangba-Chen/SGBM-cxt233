#pragma once
#include "custom_sgbm_options.hpp"
#if defined(__aarch64__)
#include <arm_neon.h>
#include <cstdint>
namespace ace_unav::sensor::detail {
// Fixed-point vector interiors only. Callers handle boundaries and scalar tails.
inline int neon_path_interior(const int *c, const int *prev, int *out, int D, int p1, int p2,
                              int minimum) {
    const auto vm = vdupq_n_s32(minimum), vp1 = vdupq_n_s32(p1), vp2 = vdupq_n_s32(minimum + p2);
    int d = 1;
    for (; d + 4 < D; d += 4) {
        auto v = vminq_s32(vld1q_s32(prev + d), vp2);
        v = vminq_s32(v, vaddq_s32(vld1q_s32(prev + d - 1), vp1));
        v = vminq_s32(v, vaddq_s32(vld1q_s32(prev + d + 1), vp1));
        vst1q_s32(out + d, vsubq_s32(vaddq_s32(vld1q_s32(c + d), v), vm));
    }
    return d;
}
// Caller proves 2*(Cmax+P2) and Cmax+P2+P1 <= INT16_MAX.
// No saturating arithmetic: every narrowing/addition is exact under that bound.
inline int neon_path16_interior(const std::int16_t *c, const std::int16_t *prev, std::int16_t *out,
                                int D, int p1, int p2, int minimum) {
    const auto vm = vdupq_n_s16(minimum), vp1 = vdupq_n_s16(p1), vp2 = vdupq_n_s16(minimum + p2);
    int d = 1;
    for (; d + 8 < D; d += 8) {
        auto v = vminq_s16(vld1q_s16(prev + d), vp2);
        v = vminq_s16(v, vaddq_s16(vld1q_s16(prev + d - 1), vp1));
        v = vminq_s16(v, vaddq_s16(vld1q_s16(prev + d + 1), vp1));
        auto cost = vld1q_s16(c + d);
        vst1q_s16(out + d, vsubq_s16(vaddq_s16(cost, v), vm));
    }
    return d;
}
inline int neon_bt8_row(int *dst, const std::uint8_t *const target[6], const int first[6], int D) {
    int d = 0;
#if SGM_NEON_BT16
    // Intervals include their center, so byte point-to-interval distances are exact.
    // Keep 16 costs in bytes until the final output widening; maximum is 126+63=189.
    for (; d + 16 <= D; d += 16) {
        auto channel = [&](int ch) {
            auto a = vdupq_n_u8(first[ch*3]), low = vdupq_n_u8(first[ch*3+1]), high = vdupq_n_u8(first[ch*3+2]);
            auto b = vld1q_u8(target[ch*3]+d), bl = vld1q_u8(target[ch*3+1]+d), bh = vld1q_u8(target[ch*3+2]+d);
            return vminq_u8(vsubq_u8(vmaxq_u8(bl,a),vminq_u8(bh,a)),
                            vsubq_u8(vmaxq_u8(low,b),vminq_u8(high,b)));
        };
        auto v = vaddq_u8(vshrq_n_u8(channel(0),2),channel(1));
        auto lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_u8(vget_high_u8(v));
        vst1q_s32(dst+d,vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))));
        vst1q_s32(dst+d+4,vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo))));
        vst1q_s32(dst+d+8,vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))));
        vst1q_s32(dst+d+12,vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi))));
    }
#endif
    for (; d + 8 <= D; d += 8) {
        auto channel = [&](int ch) {
            auto av = vdupq_n_s16(first[ch * 3]), al = vdupq_n_s16(first[ch * 3 + 1]),
                 ah = vdupq_n_s16(first[ch * 3 + 2]);
            auto load = [&](int k) {
                return vreinterpretq_s16_u16(vmovl_u8(vld1_u8(target[k] + d)));
            };
            auto bv = load(ch * 3), bl = load(ch * 3 + 1), bh = load(ch * 3 + 2);
            auto v1 = vmaxq_s16(vdupq_n_s16(0), vmaxq_s16(vsubq_s16(av, bh), vsubq_s16(bl, av)));
            auto v2 = vmaxq_s16(vdupq_n_s16(0), vmaxq_s16(vsubq_s16(bv, ah), vsubq_s16(al, bv)));
            return vminq_s16(v1, v2);
        };
        auto value = vaddq_s16(vshrq_n_s16(channel(0), 2), channel(1));
        vst1q_s32(dst + d, vmovl_s16(vget_low_s16(value)));
        vst1q_s32(dst + d + 4, vmovl_s16(vget_high_s16(value)));
    }
    return d;
}
// Compact uint8 BT row output for C3: exact when 2*cap + 63 <= 255 (always true for cap <= 63).
inline int neon_bt8_row_u8(std::uint8_t *__restrict dst, const std::uint8_t *const target[6],
                           const int first[6], int D) {
    int d = 0;
#if SGM_NEON_BT16
    for (; d + 16 <= D; d += 16) {
        auto channel = [&](int ch) {
            auto a = vdupq_n_u8(static_cast<std::uint8_t>(first[ch * 3]));
            auto low = vdupq_n_u8(static_cast<std::uint8_t>(first[ch * 3 + 1]));
            auto high = vdupq_n_u8(static_cast<std::uint8_t>(first[ch * 3 + 2]));
            auto b = vld1q_u8(target[ch * 3] + d);
            auto bl = vld1q_u8(target[ch * 3 + 1] + d);
            auto bh = vld1q_u8(target[ch * 3 + 2] + d);
            return vminq_u8(vsubq_u8(vmaxq_u8(bl, a), vminq_u8(bh, a)),
                            vsubq_u8(vmaxq_u8(low, b), vminq_u8(high, b)));
        };
        auto v = vaddq_u8(vshrq_n_u8(channel(0), 2), channel(1));
        vst1q_u8(dst + d, v);
    }
#endif
    for (; d + 8 <= D; d += 8) {
        auto channel = [&](int ch) {
            auto a = vdup_n_u8(static_cast<std::uint8_t>(first[ch * 3]));
            auto low = vdup_n_u8(static_cast<std::uint8_t>(first[ch * 3 + 1]));
            auto high = vdup_n_u8(static_cast<std::uint8_t>(first[ch * 3 + 2]));
            auto b = vld1_u8(target[ch * 3] + d);
            auto bl = vld1_u8(target[ch * 3 + 1] + d);
            auto bh = vld1_u8(target[ch * 3 + 2] + d);
            return vmin_u8(vsub_u8(vmax_u8(bl, a), vmin_u8(bh, a)),
                           vsub_u8(vmax_u8(low, b), vmin_u8(high, b)));
        };
        auto v = vadd_u8(vshr_n_u8(channel(0), 2), channel(1));
        vst1_u8(dst + d, v);
    }
    return d;
}
inline int neon_bt_row(int *dst, const int *const target[6], const int first[6], int D) {
    int d = 0;
    for (; d + 4 <= D; d += 4) {
        auto channel = [&](int ch) {
            auto av = vdupq_n_s32(first[ch * 3]), al = vdupq_n_s32(first[ch * 3 + 1]),
                 ah = vdupq_n_s32(first[ch * 3 + 2]);
            auto bv = vld1q_s32(target[ch * 3] + d), bl = vld1q_s32(target[ch * 3 + 1] + d),
                 bh = vld1q_s32(target[ch * 3 + 2] + d);
            auto v1 = vmaxq_s32(vdupq_n_s32(0), vmaxq_s32(vsubq_s32(av, bh), vsubq_s32(bl, av)));
            auto v2 = vmaxq_s32(vdupq_n_s32(0), vmaxq_s32(vsubq_s32(bv, ah), vsubq_s32(al, bv)));
            return vminq_s32(v1, v2);
        };
        vst1q_s32(dst + d, vaddq_s32(vshrq_n_s32(channel(0), 2), channel(1)));
    }
    return d;
}
} // namespace ace_unav::sensor::detail
#endif
