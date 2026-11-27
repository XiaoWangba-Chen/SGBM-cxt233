#pragma once
#include "custom_sgbm_options.hpp"
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define SGM_AVX2_TARGET __attribute__((target("avx2")))
namespace ace_unav::sensor::detail {
inline bool avx2_available() noexcept { return __builtin_cpu_supports("avx2"); }
SGM_AVX2_TARGET inline int reduce32(__m256i v) {
    auto a = _mm_min_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_min_epi32(a, _mm_shuffle_epi32(a, _MM_SHUFFLE(1, 0, 3, 2)));
    a = _mm_min_epi32(a, _mm_shuffle_epi32(a, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(a);
}
template <class T> SGM_AVX2_TARGET int avx_min(const T *s, int n) {
    constexpr int lanes = 32 / sizeof(T);
    auto v = sizeof(T) == 2 ? _mm256_set1_epi16(INT16_MAX) : _mm256_set1_epi32(INT32_MAX);
    int d = 0;
    for (; d + lanes <= n; d += lanes) {
        auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + d));
        if constexpr (sizeof(T) == 2)
            v = _mm256_min_epi16(v, a);
        else
            v = _mm256_min_epi32(v, a);
    }
    int best;
    if constexpr (sizeof(T) == 2) {
        auto a = _mm_min_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        best = _mm_extract_epi16(_mm_minpos_epu16(a), 0); // states are nonnegative
    } else
        best = reduce32(v);
    for (; d < n; ++d)
        best = std::min(best, int(s[d]));
    return best;
}
SGM_AVX2_TARGET inline std::pair<int, int> avx_argmin16(const std::int16_t *s, int n) {
    auto costs = _mm256_set1_epi16(INT16_MAX), indices = _mm256_setzero_si256();
    auto ix = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int d = 0;
    for (; d + 16 <= n; d += 16) {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + d));
        auto take = _mm256_cmpgt_epi16(costs, v);
        indices = _mm256_blendv_epi8(indices, ix, take);
        costs = _mm256_min_epi16(costs, v);
        ix = _mm256_add_epi16(ix, _mm256_set1_epi16(16));
    }
    auto low = _mm_min_epi16(_mm256_castsi256_si128(costs), _mm256_extracti128_si256(costs, 1));
    int cost = _mm_extract_epi16(_mm_minpos_epu16(low), 0);
    auto eligible = _mm256_cmpeq_epi16(costs, _mm256_set1_epi16(cost));
    auto candidates = _mm256_blendv_epi8(_mm256_set1_epi16(INT16_MAX), indices, eligible);
    auto bests =
        _mm_min_epi16(_mm256_castsi256_si128(candidates), _mm256_extracti128_si256(candidates, 1));
    int best = _mm_extract_epi16(_mm_minpos_epu16(bests), 0);
    for (; d < n; ++d)
        if (s[d] < cost) {
            cost = s[d];
            best = d;
        }
    return {cost, best};
}
template <class T> SGM_AVX2_TARGET std::pair<int, int> avx_argmin(const T *s, int n) {
    if constexpr (sizeof(T) == 2)
        if (SGM_AVX_ARGMIN16)
            return avx_argmin16(s, n);
    auto best = _mm256_set1_epi32(INT32_MAX);
    auto ix = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    int d = 0;
    for (; d + 8 <= n; d += 8) {
        __m256i cost;
        if constexpr (sizeof(T) == 2)
            cost = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(s + d)));
        else
            cost = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + d));
        best = _mm256_min_epi32(best, _mm256_add_epi32(_mm256_slli_epi32(cost, 8), ix));
        ix = _mm256_add_epi32(ix, _mm256_set1_epi32(8));
    }
    int key = reduce32(best);
    for (; d < n; ++d)
        key = std::min(key, int(s[d]) * 256 + d);
    return {key >> 8, key & 255};
}
template <class T, int FixedD = 0>
SGM_AVX2_TARGET int avx_path_impl(const T *c, const T *prev, T *out, T *sum, int count, int p1, int p2,
                             int cached, bool first, int *argkey = nullptr) {
    const int D = FixedD ? FixedD : count;
    const int m = SGM_OPT_CACHE_MIN ? cached : avx_min(prev, D);
    int result = std::numeric_limits<T>::max();
    auto emit = [&](int d, int v) {
        out[d] = T(v);
        if (SGM_OPT_CACHE_MIN)
            result = std::min(result, v);
        if (SGM_OPT_FUSE)
            sum[d] = first ? T(v) : T(sum[d] + v);
    };
    if (!SGM_AVX_FULL_BOUNDARY)
        emit(0, c[0] + std::min({int(prev[0]), int(prev[1]) + p1, m + p2}) - m);
    constexpr int lanes = 32 / sizeof(T);
    auto vm = sizeof(T) == 2 ? _mm256_set1_epi16(m) : _mm256_set1_epi32(m);
    auto vp1 = sizeof(T) == 2 ? _mm256_set1_epi16(p1) : _mm256_set1_epi32(p1);
    auto vp2 = sizeof(T) == 2 ? _mm256_set1_epi16(m + p2) : _mm256_set1_epi32(m + p2);
    auto keymin = _mm256_set1_epi32(INT32_MAX);
    auto index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    if (!SGM_AVX_FULL_BOUNDARY)
        index = _mm256_add_epi32(index, _mm256_set1_epi32(1));
    auto minimum = sizeof(T) == 2 ? _mm256_set1_epi16(INT16_MAX) : _mm256_set1_epi32(INT32_MAX);
    int d = SGM_AVX_FULL_BOUNDARY ? 0 : 1;
    for (; SGM_AVX_FULL_BOUNDARY ? d + lanes <= D : d + lanes < D; d += lanes) {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(prev + d));
        __m256i left, right;
        if (SGM_AVX_SHIFT && d >= lanes && d + 2 * lanes <= D) {
            auto before = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(prev + d - lanes));
            auto after = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(prev + d + lanes));
            auto lo = _mm256_permute2x128_si256(before, v, 0x21);
            auto hi = _mm256_permute2x128_si256(v, after, 0x21);
            left = _mm256_alignr_epi8(v, lo, 16 - sizeof(T));
            right = _mm256_alignr_epi8(hi, v, sizeof(T));
        } else {
            left = v;
            right = v;
            if (!SGM_AVX_FULL_BOUNDARY || d > 0)
                left = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(prev + d - 1));
            if (!SGM_AVX_FULL_BOUNDARY || d + lanes < D)
                right = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(prev + d + 1));
        }
        if (SGM_AVX_FULL_BOUNDARY && d == 0) {
            // Clamp the missing neighbor to the center. Its P1 candidate cannot
            // beat that same center, exactly matching an absent neighbor.
            auto before = _mm256_permute2x128_si256(v, v, 0x08);
            left = _mm256_alignr_epi8(v, before, 16 - sizeof(T));
            auto mask = _mm256_setr_epi32(sizeof(T) == 2 ? 65535 : -1, 0, 0, 0, 0, 0, 0, 0);
            left = _mm256_blendv_epi8(left, v, mask);
        }
        if (SGM_AVX_FULL_BOUNDARY && d + lanes == D) {
            auto after = _mm256_permute2x128_si256(v, v, 0x81);
            right = _mm256_alignr_epi8(after, v, sizeof(T));
            auto mask =
                _mm256_set_epi64x(sizeof(T) == 2 ? -281474976710656LL : -4294967296LL, 0, 0, 0);
            right = _mm256_blendv_epi8(right, v, mask);
        }
        auto cost = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + d));
        __m256i value;
        if constexpr (sizeof(T) == 2) {
            v = _mm256_min_epi16(v, vp2);
            v = _mm256_min_epi16(v, _mm256_add_epi16(left, vp1));
            v = _mm256_min_epi16(v, _mm256_add_epi16(right, vp1));
            value = _mm256_sub_epi16(_mm256_add_epi16(cost, v), vm);
            if (SGM_OPT_CACHE_MIN)
                minimum = _mm256_min_epi16(minimum, value);
            if (SGM_OPT_FUSE) {
                auto s = first ? value
                               : _mm256_add_epi16(
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sum + d)),
                                     value);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(sum + d), s);
            }
        } else {
            v = _mm256_min_epi32(v, vp2);
            v = _mm256_min_epi32(v, _mm256_add_epi32(left, vp1));
            v = _mm256_min_epi32(v, _mm256_add_epi32(right, vp1));
            value = _mm256_sub_epi32(_mm256_add_epi32(cost, v), vm);
            if (SGM_OPT_CACHE_MIN)
                minimum = _mm256_min_epi32(minimum, value);
            if (SGM_OPT_FUSE) {
                auto s = first ? value
                               : _mm256_add_epi32(
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sum + d)),
                                     value);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(sum + d), s);
            }
        }
        if (SGM_FINAL_ARGMIN && argkey) {
            auto scores =
                first ? value
                      : (sizeof(T) == 2
                             ? _mm256_add_epi16(
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sum + d)),
                                   value)
                             : _mm256_add_epi32(
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sum + d)),
                                   value));
            // sum has already been written when FUSE is enabled.
            if (SGM_OPT_FUSE)
                scores = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sum + d));
            if constexpr (sizeof(T) == 2) {
                auto lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(scores));
                auto hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(scores, 1));
                keymin =
                    _mm256_min_epi32(keymin, _mm256_add_epi32(_mm256_slli_epi32(lo, 8), index));
                keymin = _mm256_min_epi32(
                    keymin, _mm256_add_epi32(_mm256_slli_epi32(hi, 8),
                                             _mm256_add_epi32(index, _mm256_set1_epi32(8))));
            } else
                keymin =
                    _mm256_min_epi32(keymin, _mm256_add_epi32(_mm256_slli_epi32(scores, 8), index));
            index = _mm256_add_epi32(index, _mm256_set1_epi32(lanes));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + d), value);
    }
    if (SGM_OPT_CACHE_MIN) {
        // Reduce the narrow states directly; avoid spilling and widening 16 lanes.
        int reduced;
        if constexpr (sizeof(T) == 2) {
            auto low = _mm_min_epi16(_mm256_castsi256_si128(minimum),
                                     _mm256_extracti128_si256(minimum, 1));
            reduced = _mm_extract_epi16(_mm_minpos_epu16(low), 0);
        } else
            reduced = reduce32(minimum);
        result = std::min(result, reduced);
    }
    if (SGM_FINAL_ARGMIN && argkey) {
        *argkey = reduce32(keymin);
        if (!SGM_AVX_FULL_BOUNDARY) {
            const int score = SGM_OPT_FUSE ? sum[0] : first ? out[0] : sum[0] + out[0];
            *argkey = std::min(*argkey, score * 256);
        }
    }
    const int tail = d;
    for (; d < D - 1; ++d)
        emit(d, c[d] +
                    std::min({int(prev[d]), int(prev[std::max(0, d - 1)]) + p1,
                              int(prev[d + 1]) + p1, m + p2}) -
                    m);
    if (d < D)
        emit(D - 1, c[D - 1] + std::min({int(prev[D - 1]), int(prev[D - 2]) + p1, m + p2}) - m);
    if (SGM_FINAL_ARGMIN && argkey)
        for (int k = tail; k < D; ++k) {
            int score = SGM_OPT_FUSE ? sum[k] : first ? out[k] : sum[k] + out[k];
            *argkey = std::min(*argkey, score * 256 + k);
        }
    return result;
}
template <class T>
SGM_AVX2_TARGET int avx_path(const T *c, const T *prev, T *out, T *sum, int D,
                            int p1, int p2, int cached, bool first, int *argkey = nullptr) {
    if (SGM4_SPECIALIZE) {
#define SGM4_CASE(n) case n: return avx_path_impl<T, n>(c, prev, out, sum, D, p1, p2, cached, first, argkey)
        switch (D) {
        SGM4_CASE(16); SGM4_CASE(32); SGM4_CASE(64); SGM4_CASE(96);
        SGM4_CASE(128); SGM4_CASE(256);
        }
#undef SGM4_CASE
    }
    return avx_path_impl<T>(c, prev, out, sum, D, p1, p2, cached, first, argkey);
}
// One complete masked competitor scan avoids two variable-size tails. The best
// and its immediate neighbors are excluded exactly, including tie cases.
template <class T> SGM_AVX2_TARGET int avx_competitor(const T *s, int D, int best) {
    auto minimum = _mm256_set1_epi32(INT32_MAX);
    auto ix = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    auto lo = _mm256_set1_epi32(best - 1), hi = _mm256_set1_epi32(best + 1);
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256i v;
        if constexpr (sizeof(T) == 2)
            v = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(s + d)));
        else
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + d));
        auto eligible = _mm256_or_si256(_mm256_cmpgt_epi32(lo, ix), _mm256_cmpgt_epi32(ix, hi));
        minimum = _mm256_min_epi32(minimum, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MAX), v, eligible));
        ix = _mm256_add_epi32(ix, _mm256_set1_epi32(8));
    }
    int result = reduce32(minimum);
    for (; d < D; ++d) if (d < best - 1 || d > best + 1) result = std::min(result, int(s[d]));
    return result;
}
struct AvxWtaResult { int cost, index, competitor; };
// Cache each widened block while forming packed keys. The second reduction uses
// only cached blocks; inspect generated spills before considering promotion.
template <class T> SGM_AVX2_TARGET AvxWtaResult avx_wta(const T *s, int D) {
    __m256i blocks[32];
    auto keymin = _mm256_set1_epi32(INT32_MAX);
    auto ix = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    int d = 0, count = 0;
    for (; d + 8 <= D; d += 8) {
        __m256i v;
        if constexpr (sizeof(T) == 2)
            v = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(s + d)));
        else v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + d));
        blocks[count++] = v;
        keymin = _mm256_min_epi32(keymin, _mm256_add_epi32(_mm256_slli_epi32(v,8),ix));
        ix = _mm256_add_epi32(ix,_mm256_set1_epi32(8));
    }
    int key = reduce32(keymin);
    for (int k = d; k < D; ++k) key = std::min(key, int(s[k])*256+k);
    const int best = key & 255;
    auto lo = _mm256_set1_epi32(best-1), hi = _mm256_set1_epi32(best+1);
    auto minimum = _mm256_set1_epi32(INT32_MAX);
    ix = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for (int k = 0; k < count; ++k) {
        auto eligible = _mm256_or_si256(_mm256_cmpgt_epi32(lo,ix),_mm256_cmpgt_epi32(ix,hi));
        minimum = _mm256_min_epi32(minimum,_mm256_blendv_epi8(_mm256_set1_epi32(INT32_MAX),blocks[k],eligible));
        ix = _mm256_add_epi32(ix,_mm256_set1_epi32(8));
    }
    int competitor = reduce32(minimum);
    for (; d < D; ++d) if (std::abs(d-best)>1) competitor=std::min(competitor,int(s[d]));
    return {key >> 8,best,competitor};
}
template <class R>
SGM_AVX2_TARGET void avx_window(int *vertical, R *ring, int *horizontal, const int *left,
                                const int *right, int D) {
    int d = 0;
    for (; d + 8 <= D; d += 8) {
        auto h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(horizontal + d));
        __m256i old;
        if constexpr (sizeof(R) == 2)
            old =
                _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ring + d)));
        else
            old = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ring + d));
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(vertical + d));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(vertical + d),
                            _mm256_add_epi32(v, _mm256_sub_epi32(h, old)));
        if constexpr (sizeof(R) == 2)
            _mm_storeu_si128(
                reinterpret_cast<__m128i *>(ring + d),
                _mm_packs_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
        else
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(ring + d), h);
        auto l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(left + d));
        auto r = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(right + d));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(horizontal + d),
                            _mm256_add_epi32(h, _mm256_sub_epi32(r, l)));
    }
    for (; d < D; ++d) {
        vertical[d] += horizontal[d] - ring[d];
        ring[d] = horizontal[d];
        horizontal[d] += right[d] - left[d];
    }
}
// Keep the complete sliding-window row in one AVX2 target context.
template <class R>
SGM_AVX2_TARGET void avx_window_row(int *vertical, R *ring, int *horizontal,
                                  const int *raw, int N, int D, int x0, int x1, int r) {
    for (int x = 0; x < N; ++x) {
        const int lx = std::clamp(x0 + x - r, x0, x1 - 1);
        const int rx = std::clamp(x0 + x + r + 1, x0, x1 - 1);
        avx_window(vertical + std::size_t(x) * D, ring + std::size_t(x) * D,
                   horizontal, raw + std::size_t(lx) * D, raw + std::size_t(rx) * D, D);
    }
}
} // namespace ace_unav::sensor::detail
#else
namespace ace_unav::sensor::detail {
inline bool avx2_available() noexcept { return false; }
}
#endif
