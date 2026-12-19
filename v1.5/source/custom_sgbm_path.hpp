#pragma once
#include "custom_sgbm_options.hpp"
#include "custom_sgbm_select.hpp"
#include <type_traits>
namespace ace_unav::sensor::detail {
template <class T>
int path_step(const T *__restrict c, const T *__restrict prev, T *__restrict out, T *__restrict sum,
              int D, int p1, int p2, bool neon, int cached_min, bool first,
              int *__restrict argkey = nullptr) {
    const int m = SGM_OPT_CACHE_MIN ? cached_min : competitor_min(prev, D, false);
    T result_min = std::numeric_limits<T>::max();
    int best_sum_cost = INT32_MAX;
    int best_sum_idx = 0;
    const bool track_argmin = (argkey != nullptr);
    auto emit = [&](int d, int v) {
        out[d] = T(v);
        if (SGM_OPT_CACHE_MIN)
            result_min = std::min(result_min, T(v));
        if (SGM_OPT_FUSE) {
            const T sv = first ? T(v) : T(sum[d] + v);
            sum[d] = sv;
            if (track_argmin && int(sv) < best_sum_cost) {
                best_sum_cost = int(sv);
                best_sum_idx = d;
            }
        }
    };
    int d = 0;
#if defined(__aarch64__) && SGM_NEON_PATH_SLIDE
    if (neon) {
        if constexpr (std::is_same_v<T, std::int16_t>) {
            if (D >= 8) {
                const auto vm = vdupq_n_s16(m), vp1 = vdupq_n_s16(p1), vp2 = vdupq_n_s16(m + p2);
                auto vmin = vdupq_n_s16(INT16_MAX);
                auto v_cur = vld1q_s16(prev);
                auto v_prev = vdupq_n_s16(prev[0]);
#if SGM_NEON_FINAL_ARGMIN && SGM_OPT_FUSE
                const bool fuse_argmin = track_argmin && D <= 256;
                auto v_best_c = vdupq_n_s16(INT16_MAX);
                auto v_best_i = vdupq_n_s16(0);
                const std::int16_t initial_ix[8] = {0, 1, 2, 3, 4, 5, 6, 7};
                auto v_ix = vld1q_s16(initial_ix);
                const auto v_step8 = vdupq_n_s16(8);
#endif
                auto emit_vec = [&](int idx, int16x8_t cur, int16x8_t prev_v, int16x8_t next_v) {
                    const auto v_left = vextq_s16(prev_v, cur, 7);
                    const auto v_right = vextq_s16(cur, next_v, 1);
                    const auto v_adj = vaddq_s16(vminq_s16(v_left, v_right), vp1);
                    const auto v = vminq_s16(vminq_s16(cur, vp2), v_adj);
                    const auto value = vsubq_s16(vaddq_s16(vld1q_s16(c + idx), v), vm);
                    vst1q_s16(out + idx, value);
                    if (SGM_OPT_CACHE_MIN)
                        vmin = vminq_s16(vmin, value);
                    if (SGM_OPT_FUSE) {
                        const auto s_val = first ? value : vaddq_s16(vld1q_s16(sum + idx), value);
                        vst1q_s16(sum + idx, s_val);
#if SGM_NEON_FINAL_ARGMIN && SGM_OPT_FUSE
                        if (fuse_argmin) {
                            const auto take = vcltq_s16(s_val, v_best_c);
                            v_best_i = vbslq_s16(take, v_ix, v_best_i);
                            v_best_c = vminq_s16(v_best_c, s_val);
                            v_ix = vaddq_s16(v_ix, v_step8);
                        }
#endif
                    }
                };
                for (; d + 16 <= D; d += 8) {
                    const auto v_next = vld1q_s16(prev + d + 8);
                    emit_vec(d, v_cur, v_prev, v_next);
                    v_prev = v_cur;
                    v_cur = v_next;
                }
                if (d + 8 <= D) {
                    const auto v_next = vdupq_n_s16(d + 8 < D ? prev[d + 8] : prev[D - 1]);
                    emit_vec(d, v_cur, v_prev, v_next);
                    d += 8;
                }
                if (SGM_OPT_CACHE_MIN)
                    result_min = std::min(result_min, T(vminvq_s16(vmin)));
#if SGM_NEON_FINAL_ARGMIN && SGM_OPT_FUSE
                if (fuse_argmin) {
                    std::int16_t costs[8], indices[8];
                    vst1q_s16(costs, v_best_c);
                    vst1q_s16(indices, v_best_i);
                    best_sum_cost = costs[0];
                    best_sum_idx = indices[0];
                    for (int k = 1; k < 8; ++k) {
                        if (costs[k] < best_sum_cost ||
                            (costs[k] == best_sum_cost && indices[k] < best_sum_idx)) {
                            best_sum_cost = costs[k];
                            best_sum_idx = indices[k];
                        }
                    }
                }
#endif
                if (d == D) {
                    if (track_argmin)
                        *argkey = best_sum_cost * 256 + best_sum_idx;
                    return result_min;
                }
            }
        }
    }
#endif
    if (d == 0) {
        emit(0, c[0] + std::min({int(prev[0]), prev[1] + p1, m + p2}) - m);
        d = 1;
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
    }
    // Narrowing is exact under the existing dispatch bounds.
    for (; d < D - 1; ++d) {
        T best = std::min(std::min(prev[d], T(m + p2)),
                          std::min(T(prev[d - 1] + p1), T(prev[d + 1] + p1)));
        out[d] = c[d] + best - m;
        if (SGM_OPT_CACHE_MIN)
            result_min = std::min(result_min, out[d]);
        if (SGM_OPT_FUSE) {
            const T sv = first ? out[d] : T(sum[d] + out[d]);
            sum[d] = sv;
            if (track_argmin && int(sv) < best_sum_cost) {
                best_sum_cost = int(sv);
                best_sum_idx = d;
            }
        }
    }
    emit(D - 1, c[D - 1] + std::min({int(prev[D - 1]), prev[D - 2] + p1, m + p2}) - m);
    if (track_argmin)
        *argkey = best_sum_cost * 256 + best_sum_idx;
    return result_min;
}
}
