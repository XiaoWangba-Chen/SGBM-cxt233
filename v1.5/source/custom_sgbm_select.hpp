#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <utility>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
namespace ace_unav::sensor::detail {
// Portable packed-key and explicit NEON lane reductions preserve stable argmin.
template <class T> std::pair<int, int> argmin(const T *s, int count, bool neon) {
    assert(count >= 2 && count <= 256);
#if defined(__aarch64__)
    if (neon) {
        constexpr int lanes = sizeof(T) == 2 ? 8 : 4;
        T costs[lanes], indices[lanes];
        int d = 0;
        if constexpr (sizeof(T) == 2) {
            auto vc = vdupq_n_s16(INT16_MAX), vi = vdupq_n_s16(0);
            const std::int16_t initial[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            auto ix = vld1q_s16(initial);
            for (; d + 8 <= count; d += 8) {
                auto v = vld1q_s16(s + d);
                auto take = vcltq_s16(v, vc);
                vi = vbslq_s16(take, ix, vi);
                vc = vminq_s16(vc, v);
                ix = vaddq_s16(ix, vdupq_n_s16(8));
            }
            vst1q_s16(costs, vc);
            vst1q_s16(indices, vi);
        } else {
            auto vc = vdupq_n_s32(INT32_MAX), vi = vdupq_n_s32(0);
            const std::int32_t initial[4] = {0, 1, 2, 3};
            auto ix = vld1q_s32(initial);
            for (; d + 4 <= count; d += 4) {
                auto v = vld1q_s32(s + d);
                auto take = vcltq_s32(v, vc);
                vi = vbslq_s32(take, ix, vi);
                vc = vminq_s32(vc, v);
                ix = vaddq_s32(ix, vdupq_n_s32(4));
            }
            vst1q_s32(costs, vc);
            vst1q_s32(indices, vi);
        }
        int cost = costs[0], best = indices[0];
        for (int k = 1; k < lanes; ++k)
            if (costs[k] < cost || (costs[k] == cost && indices[k] < best)) {
                cost = costs[k];
                best = indices[k];
            }
        for (; d < count; ++d)
            if (s[d] < cost) {
                cost = s[d];
                best = d;
            }
        return {cost, best};
    }
#else
    (void)neon;
#endif
    // Scores <=712625 and D<=256 prove cost*256+d <=182432255 (int32).
    // The low byte breaks ties in favor of the smallest disparity index.
    int key = INT32_MAX;
    for (int d = 0; d < count; ++d) {
        assert(s[d] >= 0 && s[d] <= 712625);
        key = std::min(key, int(s[d]) * 256 + d);
    }
    return {key >> 8, key & 255};
}
template <class T> int competitor_min(const T *s, int count, bool neon) {
    int d = 0;
    T best = std::numeric_limits<T>::max();
#if defined(__aarch64__)
    if (neon) {
        if constexpr (sizeof(T) == 2) {
            auto v = vdupq_n_s16(INT16_MAX);
            for (; d + 8 <= count; d += 8)
                v = vminq_s16(v, vld1q_s16(s + d));
            best = vminvq_s16(v);
        } else {
            auto v = vdupq_n_s32(INT32_MAX);
            for (; d + 4 <= count; d += 4)
                v = vminq_s32(v, vld1q_s32(s + d));
            best = vminvq_s32(v);
        }
    }
#else
    (void)neon;
#endif
    for (; d < count; ++d)
        best = std::min(best, s[d]);
    return best;
}
}
