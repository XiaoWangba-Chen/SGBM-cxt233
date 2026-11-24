#pragma once
#include "custom_sgbm_options.hpp"
#include "custom_sgbm_select.hpp"
#include <type_traits>
namespace ace_unav::sensor::detail {
template <class T>
int path_step(const T *__restrict c, const T *__restrict prev, T *__restrict out, T *__restrict sum,
              int D, int p1, int p2, bool neon, int cached_min, bool first) {
    const int m = SGM_OPT_CACHE_MIN ? cached_min : competitor_min(prev, D, false);
    T result_min = std::numeric_limits<T>::max();
    auto emit = [&](int d, int v) {
        out[d] = T(v);
        if (SGM_OPT_CACHE_MIN)
            result_min = std::min(result_min, T(v));
        if (SGM_OPT_FUSE)
            sum[d] = first ? T(v) : T(sum[d] + v);
    };
    emit(0, c[0] + std::min({int(prev[0]), prev[1] + p1, m + p2}) - m);
    int d = 1;
#if defined(__aarch64__)
    if (neon) {
        if constexpr (std::is_same_v<T, std::int16_t>) {
            auto vm = vdupq_n_s16(m), vp1 = vdupq_n_s16(p1), vp2 = vdupq_n_s16(m + p2);
            auto vmin = vdupq_n_s16(INT16_MAX);
            for (; d + 8 < D; d += 8) {
                auto v = vminq_s16(vld1q_s16(prev + d), vp2);
                v = vminq_s16(v, vaddq_s16(vld1q_s16(prev + d - 1), vp1));
                v = vminq_s16(v, vaddq_s16(vld1q_s16(prev + d + 1), vp1));
                auto value = vsubq_s16(vaddq_s16(vld1q_s16(c + d), v), vm);
                vst1q_s16(out + d, value);
                if (SGM_OPT_CACHE_MIN)
                    vmin = vminq_s16(vmin, value);
                if (SGM_OPT_FUSE)
                    vst1q_s16(sum + d, first ? value : vaddq_s16(vld1q_s16(sum + d), value));
            }
            if (SGM_OPT_CACHE_MIN)
                result_min = std::min(result_min, T(vminvq_s16(vmin)));
        } else {
            auto vm = vdupq_n_s32(m), vp1 = vdupq_n_s32(p1), vp2 = vdupq_n_s32(m + p2);
            auto vmin = vdupq_n_s32(INT32_MAX);
            for (; d + 4 < D; d += 4) {
                auto v = vminq_s32(vld1q_s32(prev + d), vp2);
                v = vminq_s32(v, vaddq_s32(vld1q_s32(prev + d - 1), vp1));
                v = vminq_s32(v, vaddq_s32(vld1q_s32(prev + d + 1), vp1));
                auto value = vsubq_s32(vaddq_s32(vld1q_s32(c + d), v), vm);
                vst1q_s32(out + d, value);
                if (SGM_OPT_CACHE_MIN)
                    vmin = vminq_s32(vmin, value);
                if (SGM_OPT_FUSE)
                    vst1q_s32(sum + d, first ? value : vaddq_s32(vld1q_s32(sum + d), value));
            }
            if (SGM_OPT_CACHE_MIN)
                result_min = std::min(result_min, T(vminvq_s32(vmin)));
        }
    }
#else
    (void)neon;
#endif
    // Narrowing is exact under the existing dispatch bounds.
    for (; d < D - 1; ++d) {
        T best = std::min(std::min(prev[d], T(m + p2)),
                          std::min(T(prev[d - 1] + p1), T(prev[d + 1] + p1)));
        out[d] = c[d] + best - m;
        if (SGM_OPT_CACHE_MIN)
            result_min = std::min(result_min, out[d]);
        if (SGM_OPT_FUSE)
            sum[d] = first ? out[d] : T(sum[d] + out[d]);
    }
    emit(D - 1, c[D - 1] + std::min({int(prev[D - 1]), prev[D - 2] + p1, m + p2}) - m);
    return result_min;
}
}
