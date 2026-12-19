#include "opencl_sgm.hpp"
#include "speckle_filter.hpp"
#ifndef AI1_SPECKLE_OPT
#define AI1_SPECKLE_OPT 0
#endif
#include "custom_sgbm.hpp"
#include "custom_sgbm_avx2.hpp"
#include "custom_sgbm_neon.hpp"
#include "custom_sgbm_options.hpp"
#include "custom_sgbm_path.hpp"
#include "custom_sgbm_select.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <iostream>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace ace_unav::sensor {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
// Value parameters and non-aliasing destination buffers let the compiler
// vectorize portable loops without changing the common architecture flags.
template <class T> void add_to(T *__restrict dst, const T *__restrict src, int count) {
    for (int d = 0; d < count; ++d)
        dst[d] += src[d];
}
template <class R>
void update_window(int *__restrict vertical, R *__restrict ring, int *__restrict horizontal,
                   const int *left, const int *right, int count, bool neon, bool avx) {
#if defined(__x86_64__) || defined(__i386__)
    if (SGM_AVX_WINDOW && avx) {
        detail::avx_window(vertical, ring, horizontal, left, right, count);
        return;
    }
#else
    (void)avx;
#endif
    int d = 0;
#if defined(__aarch64__)
    if constexpr (sizeof(R) == 4)
        if ((SGM_OPT_WINDOW || SGM_NEON_WINDOW) && neon)
            for (; d + 4 <= count; d += 4) {
                auto h = vld1q_s32(horizontal + d);
                vst1q_s32(vertical + d,
                          vaddq_s32(vld1q_s32(vertical + d), vsubq_s32(h, vld1q_s32(ring + d))));
                vst1q_s32(ring + d, h);
                vst1q_s32(horizontal + d,
                          vaddq_s32(h, vsubq_s32(vld1q_s32(right + d), vld1q_s32(left + d))));
            }
#else
    (void)neon;
#endif
    for (; d < count; ++d) {
        vertical[d] += horizontal[d] - ring[d];
        ring[d] = horizontal[d];
        horizontal[d] += right[d] - left[d];
    }
}
// When the narrow recurrence bound holds, the horizontal and vertical BT
// window totals both fit int16. Keep the rolling vertical cost in the same
// buffer consumed by aggregation, avoiding a full int32-to-int16 row copy.
void update_narrow_window(std::int16_t *__restrict vertical,
                          std::int16_t *__restrict ring, int *__restrict horizontal,
                          const int *left, const int *right, int count) {
    int d = 0;
#if defined(__aarch64__)
    for (; d + 8 <= count; d += 8) {
        const auto h0 = vld1q_s32(horizontal + d);
        const auto h1 = vld1q_s32(horizontal + d + 4);
        const auto h = vcombine_s16(vmovn_s32(h0), vmovn_s32(h1));
        vst1q_s16(vertical + d,
                  vaddq_s16(vld1q_s16(vertical + d), vsubq_s16(h, vld1q_s16(ring + d))));
        vst1q_s16(ring + d, h);
        vst1q_s32(horizontal + d, vaddq_s32(h0, vsubq_s32(vld1q_s32(right + d), vld1q_s32(left + d))));
        vst1q_s32(horizontal + d + 4, vaddq_s32(h1, vsubq_s32(vld1q_s32(right + d + 4), vld1q_s32(left + d + 4))));
    }
#endif
    for (; d < count; ++d) {
        vertical[d] += horizontal[d] - ring[d];
        ring[d] = horizontal[d];
        horizontal[d] += right[d] - left[d];
    }
}
// C3: Compact uint8 raw BT row + int16 horizontal window accumulator.
// Exact when 2*cap + 63 <= 255 and (2*cap + 63) * (K + 1) <= INT16_MAX.
void update_narrow_window_u8(std::int16_t *__restrict vertical,
                             std::int16_t *__restrict ring,
                             std::int16_t *__restrict horizontal,
                             const std::uint8_t *left, const std::uint8_t *right, int count) {
    int d = 0;
#if defined(__aarch64__)
    for (; d + 16 <= count; d += 16) {
        const auto h0 = vld1q_s16(horizontal + d);
        const auto h1 = vld1q_s16(horizontal + d + 8);
        const auto v0 = vld1q_s16(vertical + d);
        const auto v1 = vld1q_s16(vertical + d + 8);
        const auto r0 = vld1q_s16(ring + d);
        const auto r1 = vld1q_s16(ring + d + 8);
        vst1q_s16(vertical + d, vaddq_s16(v0, vsubq_s16(h0, r0)));
        vst1q_s16(vertical + d + 8, vaddq_s16(v1, vsubq_s16(h1, r1)));
        vst1q_s16(ring + d, h0);
        vst1q_s16(ring + d + 8, h1);
        const auto right_u8 = vld1q_u8(right + d);
        const auto left_u8 = vld1q_u8(left + d);
        const auto r_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(right_u8)));
        const auto r_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(right_u8)));
        const auto l_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(left_u8)));
        const auto l_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(left_u8)));
        vst1q_s16(horizontal + d, vaddq_s16(h0, vsubq_s16(r_lo, l_lo)));
        vst1q_s16(horizontal + d + 8, vaddq_s16(h1, vsubq_s16(r_hi, l_hi)));
    }
    for (; d + 8 <= count; d += 8) {
        const auto h = vld1q_s16(horizontal + d);
        vst1q_s16(vertical + d,
                  vaddq_s16(vld1q_s16(vertical + d), vsubq_s16(h, vld1q_s16(ring + d))));
        vst1q_s16(ring + d, h);
        const auto r_u16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(right + d)));
        const auto l_u16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(left + d)));
        vst1q_s16(horizontal + d, vaddq_s16(h, vsubq_s16(r_u16, l_u16)));
    }
#endif
    for (; d < count; ++d) {
        const std::int16_t h = horizontal[d];
        vertical[d] = std::int16_t(vertical[d] + h - ring[d]);
        ring[d] = h;
        horizontal[d] = std::int16_t(h + int(right[d]) - int(left[d]));
    }
}
void bt_row_u8(std::uint8_t *__restrict dst, const std::uint8_t *bv, const std::uint8_t *bl,
               const std::uint8_t *bh, const std::uint8_t *tv, const std::uint8_t *tlow,
               const std::uint8_t *thigh, int av, int al, int ah, int gv, int gl, int gh,
               int count) {
    auto distance = [](std::uint8_t v, std::uint8_t low, std::uint8_t high) {
        return std::uint8_t(std::max(low, v) - std::min(high, v));
    };
    const auto a = std::uint8_t(av), low = std::uint8_t(al), high = std::uint8_t(ah);
    const auto g = std::uint8_t(gv), glow = std::uint8_t(gl), ghigh = std::uint8_t(gh);
    for (int d = 0; d < count; ++d) {
        auto intensity = std::min(distance(a, bl[d], bh[d]), distance(bv[d], low, high));
        auto gradient = std::min(distance(g, tlow[d], thigh[d]), distance(tv[d], glow, ghigh));
        dst[d] = static_cast<std::uint8_t>(gradient + intensity / 4);
    }
}
void bt_row(int *__restrict dst, const std::uint8_t *bv, const std::uint8_t *bl,
            const std::uint8_t *bh, const std::uint8_t *tv, const std::uint8_t *tlow,
            const std::uint8_t *thigh, int av, int al, int ah, int gv, int gl, int gh, int count) {
    // For an interval containing its center, max(low,v)-min(high,v) is the
    // nonnegative point-to-interval distance. Byte differences are <=255.
    auto distance = [](std::uint8_t v, std::uint8_t low, std::uint8_t high) {
        return std::uint8_t(std::max(low, v) - std::min(high, v));
    };
    const auto a = std::uint8_t(av), low = std::uint8_t(al), high = std::uint8_t(ah);
    const auto g = std::uint8_t(gv), glow = std::uint8_t(gl), ghigh = std::uint8_t(gh);
    for (int d = 0; d < count; ++d) {
        auto intensity = std::min(distance(a, bl[d], bh[d]), distance(bv[d], low, high));
        auto gradient = std::min(distance(g, tlow[d], thigh[d]), distance(tv[d], glow, ghigh));
        dst[d] = gradient + intensity / 4;
    }
}
// General recurrence uses int32; a proved safe configuration narrows path states.
// C<=189*15^2, L<=C+P2, sum<=5*(C+P2), safely below INT32_MAX.
template <class T> int minimum_value(const T *values, int count) {
    T m = std::numeric_limits<T>::max();
    for (int i = 0; i < count; ++i)
        m = std::min(m, values[i]);
    return m;
}
// Narrow rows are enabled only when all path states and aggregate scores fit int16.
// Window accumulation and selection arithmetic remain int32.
// Ping-pong horizontal states avoid copying D values after every recurrence.
#if SGM_AVX_ROW
#define SGM_ROW_INLINE __attribute__((always_inline)) inline
#else
#define SGM_ROW_INLINE
#endif
template <class T, int Paths = 0>
SGM_ROW_INLINE void aggregate_row(const T *cost, T *sum, detail::StateBuffer<T> &previous,
                                  detail::StateBuffer<T> &current, T *horizontal,
                                  std::vector<int> &previous_min, std::vector<int> &current_min,
                                  int N, int D, int y, const CustomSgbmConfig &config,
                                  SgmDebug *debug, int *argkeys) {
    const std::size_t row = std::size_t(N) * D;
    const int stride = SGM4_LAYOUT ? (D + 32 / sizeof(T) - 1) / (32 / sizeof(T)) * (32 / sizeof(T)) : D;
    const std::size_t state_row = std::size_t(N) * stride;
    for (int direction = 0; direction < (Paths ? Paths : config.paths); ++direction) {
        T *horizontal_pred = horizontal, *horizontal_out = horizontal + stride;
        int horizontal_min = 0;
        for (int scan = 0; scan < N; ++scan) {
            int x = direction == 1 ? N - 1 - scan : scan;
            const T *c = cost + std::size_t(x) * D;
            T *out = horizontal_out;
            const T *pred = nullptr;
            if (direction < 2) {
                if (scan)
                    pred = horizontal_pred;
            } else {
                int px = x + (direction == 3 ? -1 : direction == 4 ? 1 : 0);
                if (y && px >= 0 && px < N)
                    pred = previous.data() + std::size_t(direction - 2) * state_row + std::size_t(px) * stride;
                out = current.data() + std::size_t(direction - 2) * state_row + std::size_t(x) * stride;
            }
            auto *s = sum + std::size_t(x) * D;
            int state_min = 0;
            const bool neon_final_argmin =
                SGM_NEON_FINAL_ARGMIN && SGM_NEON_PATH_SLIDE && SGM_OPT_FUSE &&
                std::is_same_v<T, std::int16_t> && config.kernel == SgmKernel::Neon &&
                direction == (Paths ? Paths : config.paths) - 1 && D >= 8 && D <= 256;
            if (pred) {
                int px = x + (direction == 3 ? -1 : direction == 4 ? 1 : 0);
                int m = 0;
                if (SGM_OPT_CACHE_MIN)
                    m = direction < 2 ? horizontal_min : previous_min[(direction - 2) * N + px];
#if defined(__x86_64__) || defined(__i386__)
                if (SGM_AVX_PATH && config.kernel == SgmKernel::Avx2)
                    state_min = detail::avx_path(
                        c, pred, out, s, D, config.p1, config.p2, m, direction == 0,
                        SGM_FINAL_ARGMIN && direction == config.paths - 1 ? argkeys + x : nullptr);
                else
#endif
                    state_min =
                        detail::path_step(c, pred, out, s, D, config.p1, config.p2,
                                          config.kernel == SgmKernel::Neon, m, direction == 0,
                                          neon_final_argmin ? argkeys + x : nullptr);
            } else {
                state_min = std::numeric_limits<T>::max();
                for (int d = 0; d < D; ++d) {
                    out[d] = c[d];
                    if (SGM_OPT_CACHE_MIN)
                        state_min = std::min(state_min, int(c[d]));
                    if (SGM_OPT_FUSE)
                        s[d] = direction == 0 ? out[d] : T(s[d] + out[d]);
                }
                if (neon_final_argmin) {
                    auto best = detail::argmin(s, D, true);
                    argkeys[x] = best.first * 256 + best.second;
                }
            }
            if (SGM_OPT_CACHE_MIN) {
                if (direction < 2)
                    horizontal_min = state_min;
                else
                    current_min[(direction - 2) * N + x] = state_min;
            }
            if (!SGM_OPT_FUSE) {
                if (direction == 0)
                    std::copy(out, out + D, s);
                else
                    add_to(s, out, D);
            }
            if (SGM_FINAL_ARGMIN && direction == config.paths - 1) {
                bool computed = false;
#if defined(__x86_64__) || defined(__i386__)
                computed = pred && SGM_AVX_PATH && config.kernel == SgmKernel::Avx2;
#endif
                if (!computed) {
                    auto best = detail::argmin(s, D, config.kernel == SgmKernel::Neon);
                    argkeys[x] = best.first * 256 + best.second;
                }
            }
            if (debug)
                std::copy(out, out + D,
                          debug->directions[direction].data() + std::size_t(y) * row +
                              std::size_t(x) * D);
            if (direction < 2)
                std::swap(horizontal_pred, horizontal_out);
        }
    }
    previous.swap(current);
    if (SGM_OPT_CACHE_MIN)
        previous_min.swap(current_min);
}
#if defined(__x86_64__) || defined(__i386__)
// Inlining the shared recurrence body into this target context lets state copies,
// additions and reductions stay in AVX2 across a whole row, without enabling AVX2
// on the portable caller or changing the path dependency order.
template <class T>
SGM_AVX2_TARGET void
aggregate_avx_row(const T *cost, T *sum, detail::StateBuffer<T> &previous,
                  detail::StateBuffer<T> &current, T *horizontal, std::vector<int> &previous_min,
                  std::vector<int> &current_min, int N, int D, int y,
                  const CustomSgbmConfig &config, SgmDebug *debug, int *argkeys) {
    aggregate_row<T, 3>(cost, sum, previous, current, horizontal, previous_min, current_min, N, D,
                        y, config, debug, argkeys);
}
#endif
#undef SGM_ROW_INLINE
}

void cpu_bt_volume(const SgmFeatures&a,const SgmFeatures&b,int W,int H,int minD,int D,std::vector<std::uint8_t>&out){
 int x0=std::max(0,minD+D-1),N=std::min(W,W+minD)-x0;size_t p=std::size_t(W)*H;
 const auto*s=a.planes().data();const auto*t=b.planes().data();out.resize(std::size_t(H)*N*D);std::vector<int>row(D);
 for(int y=0;y<H;++y)for(int xx=0;xx<N;++xx){int x=xx+x0;size_t ai=std::size_t(y)*W+x,bi=std::size_t(y)*W+W-1-x+minD;
 bt_row(row.data(),t+bi,t+p+bi,t+2*p+bi,t+3*p+bi,t+4*p+bi,t+5*p+bi,s[ai],s[p+ai],s[2*p+ai],s[3*p+ai],s[4*p+ai],s[5*p+ai],D);
 std::copy(row.begin(),row.end(),out.begin()+(std::size_t(y)*N+xx)*D);}
}
void SgmFeatures::prepare(const cv::Mat &input, int cap) {
    prepare_layouts(input, cap, false, true);
}
void SgmFeatures::prepare_layouts(const cv::Mat &input, int cap, bool reverse_only, bool both) {
    if (input.empty() || input.type() != CV_8UC1 || input.total() > std::size_t(INT32_MAX) ||
        cap < 1 || cap > 63)
        throw std::invalid_argument("expected Gray8 image and valid feature cap");
    const int W = input.cols, H = input.rows;
    const std::size_t pixels = input.total();
    planes_.resize((both ? 12 : 6) * pixels);
    // Feature plane order: intensity(center,low,high), gradient(center,low,high).
    // Reverse the target image's x axis to make increasing disparity contiguous.
    const auto &im = input;
    auto value = [&](int y, int x, int channel) {
        y = std::clamp(y, 0, H - 1);
        x = std::clamp(x, 0, W - 1);
        if (!channel)
            return int(im.ptr<unsigned char>(y)[x]);
        auto px = [&](int yy, int xx) {
            return int(im.ptr<unsigned char>(std::clamp(yy, 0, H - 1))[std::clamp(xx, 0, W - 1)]);
        };
        int g = 2 * (px(y, x + 1) - px(y, x - 1)) + px(y - 1, x + 1) - px(y - 1, x - 1) +
                px(y + 1, x + 1) - px(y + 1, x - 1);
        return std::clamp(g, -cap, cap) + cap;
    };
    for (int ch = 0; ch < 2; ++ch) {
        auto *center = planes_.data() + (ch * 3) * pixels;
        auto *low = center + pixels, *high = low + pixels;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                center[std::size_t(y) * W + x] = value(y, x, ch);
        // Interpolate stored features instead of recomputing each gradient three times.
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                std::size_t idx = std::size_t(y) * W + x;
                int v = center[idx];
                int l = (v + center[std::size_t(y) * W + std::max(0, x - 1)]) / 2;
                int h = (v + center[std::size_t(y) * W + std::min(W - 1, x + 1)]) / 2;
                low[idx] = std::min({v, l, h});
                high[idx] = std::max({v, l, h});
            }
    }
    if (both) {
        for (int plane = 0; plane < 6; ++plane)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    planes_[(plane + 6) * pixels + std::size_t(y) * W + x] =
                        planes_[plane * pixels + std::size_t(y) * W + W - 1 - x];
    } else if (reverse_only) {
        for (int plane = 0; plane < 6; ++plane)
            for (int y = 0; y < H; ++y) {
                auto *row = planes_.data() + plane * pixels + std::size_t(y) * W;
                std::reverse(row, row + W);
            }
    }
    natural_ = !reverse_only;
    reversed_ = both || reverse_only;
    reverse_offset_ = both ? 6 * pixels : 0;
    width_ = W;
    height_ = H;
    cap_ = cap;
}
bool CustomSgbm::neon_available() noexcept {
#if defined(__aarch64__)
    return true;
#else
    return false;
#endif
}
bool CustomSgbm::avx2_available() noexcept { return detail::avx2_available(); }
bool CustomSgbm::debug_gpu_features(const cv::Mat&image,int cap,SgmDebug*){
 if(image.empty()||image.type()!=CV_8UC1)return false;std::vector<uint8_t>cpu(6*image.total());
 SgmFeatures ref;ref.prepare_layouts(image,cap,false,false);cpu=ref.planes();OpenClSgm gpu;std::vector<uint8_t>natural,reversed;
 auto m=gpu.run_feature_generation(image.ptr<uint8_t>(),image.ptr<uint8_t>(),image.cols,image.rows,cap,natural,reversed);(void)m;
 if(natural!=cpu){for(size_t i=0;i<cpu.size();++i)if(cpu[i]!=natural[i]){std::cerr<<"natural mismatch index="<<i<<" cpu="<<int(cpu[i])<<" gpu="<<int(natural[i])<<" W="<<image.cols<<" H="<<image.rows<<" cap="<<cap<<"\n";break;}return false;}
 const size_t p=image.total();for(int c=0;c<6;++c)for(int y=0;y<image.rows;++y)for(int x=0;x<image.cols;++x)
  if(reversed[size_t(c)*p+size_t(y)*image.cols+x]!=cpu[size_t(c)*p+size_t(y)*image.cols+x])return false;
 for(int c=0;c<6;++c)for(int y=0;y<image.rows;++y)for(int x=0;x<image.cols;++x)
  if(natural[size_t(c)*p+size_t(y)*image.cols+image.cols-1-x]!=cpu[size_t(c)*p+size_t(y)*image.cols+image.cols-1-x])return false;
 OpenClSgm resident;auto rm=resident.prepare_device_features(image.ptr<uint8_t>(),image.ptr<uint8_t>(),image.cols,image.rows,cap);(void)rm;std::vector<uint8_t>ra,rb;resident.debug_read_features(ra,rb,image.cols,image.rows);return ra==cpu&&rb==cpu;
}
CustomSgbm::CustomSgbm(CustomSgbmConfig c) : config_(c) {
    if(c.kernel==SgmKernel::OpenClSgmStreaming&&c.streaming_tile<=0)throw std::invalid_argument("OpenCL streaming backend requires a positive tile height");
    if(c.kernel==SgmKernel::OpenClSgm||c.kernel==SgmKernel::OpenClSgmWta||c.kernel==SgmKernel::OpenClSgmWtaGpuFeatures||c.kernel==SgmKernel::OpenClSgmStreaming) {
        if(c.paths!=3)throw std::invalid_argument("OpenCL SGM supports exact three paths only");
        opencl_sgm_=std::make_shared<OpenClSgm>();
    }
    if(c.kernel==SgmKernel::OpenClBt||c.kernel==SgmKernel::OpenClBlock) opencl_=std::make_shared<OpenClCost>();
    if (c.kernel == SgmKernel::Avx2 && !avx2_available())
        throw std::invalid_argument("AVX2 unavailable; no silent scalar fallback");
    if (c.kernel == SgmKernel::Auto)
        config_.kernel = avx2_available()   ? SgmKernel::Avx2
                         : neon_available() ? SgmKernel::Neon
                                            : SgmKernel::Scalar;
    if (c.disparities < 2 || c.disparities > 256 || c.minimum_disparity < -256 ||
        c.minimum_disparity > 256 || c.minimum_disparity + c.disparities > 256 ||
        c.block_size < 3 || c.block_size > 15 || c.block_size % 2 == 0 ||
        (c.paths != 3 && c.paths != 5) || c.p1 < 0 || c.p2 < c.p1 || c.p2 > 100000 ||
        c.prefilter_cap < 1 || c.prefilter_cap > 63 || c.uniqueness < 0 || c.uniqueness > 100 ||
        c.speckle_size < 0 || c.speckle_range < 0 || c.speckle_range > 256)
        throw std::invalid_argument("unsupported CustomSgbm configuration");
    if (c.kernel == SgmKernel::Neon && !neon_available())
        throw std::invalid_argument("NEON requires an AArch64 build; no silent scalar fallback");
}
// Raw Q4 on both sides. The serial adapter owns both speckle passes.
void CustomSgbm::compute_pair(const cv::Mat& a,const cv::Mat& b,cv::Mat& out,
                              ClMetrics& gpu,PairOutput& right,SgmDebug* debug) {
    if (!opencl_sgm_ || config_.kernel!=SgmKernel::OpenClSgmStreaming || !config_.defer_speckle ||
        a.empty() || a.type()!=CV_8UC1 || b.type()!=CV_8UC1 || a.size()!=b.size() ||
        !a.isContinuous() || !b.isContinuous() || a.total()>INT32_MAX/6 ||
        &out==&right.disparity || &gpu==&right.gpu || (debug && debug==right.debug))
        throw std::invalid_argument("pair requires distinct outputs and continuous Gray8 streaming inputs");
    out.create(a.size(),CV_16S);
    right.disparity.create(a.size(),CV_16S);
    if(!out.isContinuous() || !right.disparity.isContinuous() || out.datastart==right.disparity.datastart)
        throw std::invalid_argument("pair requires disjoint packed Q4 outputs");
    gpu=opencl_sgm_->run_with_gpu_features(a.data,b.data,a.cols,a.rows,config_,true,out,debug,nullptr,&right);
}

void CustomSgbm::compute(const cv::Mat &a, const cv::Mat &b, cv::Mat &disp, SgmTiming *timing,
                         SgmDebug *debug, cv::Mat *selected, SgmDiagnostics *diagnostics) {
    if (a.empty() || a.type() != CV_8UC1 || b.type() != CV_8UC1 || a.size() != b.size() ||
        a.total() > std::size_t(INT32_MAX))
        throw std::invalid_argument("expected equal nonempty Gray8 images");
    if (config_.kernel == SgmKernel::Reference) {
        if (diagnostics)
            throw std::invalid_argument("reference diagnostics unavailable");
        reference_sgm(a, b, config_, disp, debug, &workspace_bytes_, selected);
        return;
    }
    auto start = (timing && config_.profile_cpu_stages) ? Clock::now() : Clock::time_point{};
    const bool gpu_features=config_.kernel==SgmKernel::OpenClSgmWtaGpuFeatures||config_.kernel==SgmKernel::OpenClSgmStreaming;
    if(!gpu_features){owned_first_.prepare_layouts(a, config_.prefilter_cap, false, false);owned_second_.prepare_layouts(b, config_.prefilter_cap, true, false);}
    else {owned_first_.width_=a.cols;owned_first_.height_=a.rows;owned_first_.cap_=config_.prefilter_cap;owned_first_.natural_=true;owned_first_.raw_image_=a.ptr<std::uint8_t>();owned_second_.width_=b.cols;owned_second_.height_=b.rows;owned_second_.cap_=config_.prefilter_cap;owned_second_.reversed_=true;owned_second_.raw_image_=b.ptr<std::uint8_t>();}
    double prep = (timing && config_.profile_cpu_stages) ? elapsed(start) : 0.;
    compute_prepared(owned_first_, owned_second_, disp, timing, debug, selected, diagnostics);
    if (timing)
        timing->preprocess_ms = prep;
}
void CustomSgbm::compute_prepared(const SgmFeatures &a, const SgmFeatures &b, cv::Mat &disp,
                                  SgmTiming *timing, SgmDebug *debug, cv::Mat *selected,
                                  SgmDiagnostics *diagnostics) {
    if(config_.kernel==SgmKernel::OpenClSgmWtaGpuFeatures||config_.kernel==SgmKernel::OpenClSgmStreaming){if(!a.width_||!b.width_||!a.raw_image_||!b.raw_image_)throw std::invalid_argument("GPU feature backend requires raw Gray8 image metadata");}
    else if (config_.kernel == SgmKernel::Reference || a.width_ <= 0 || a.height_ <= 0 || !a.natural_ ||
        !b.reversed_ || a.width_ != b.width_ || a.height_ != b.height_ ||
        a.cap_ != config_.prefilter_cap || b.cap_ != config_.prefilter_cap ||
        a.planes_.size() < 6 * std::size_t(a.width_) * a.height_ ||
        b.planes_.size() < b.reverse_offset_ + 6 * std::size_t(b.width_) * b.height_)
        throw std::invalid_argument("incompatible prepared features");
    const int W = a.width_, H = a.height_, D = config_.disparities, K = config_.block_size,
              r = K / 2;
    const std::uint8_t *source = a.planes_.data(),
                       *target_features = b.planes_.data() + b.reverse_offset_;
    const int minD = config_.minimum_disparity;
    // A center has every candidate correspondence in bounds. Neighbor blocks
    // extend this center by clamping, a fixed policy shared with the reference.
    const int x0 = std::max(0, minD + D - 1), x1 = std::min(W, W + minD), N = x1 - x0;
    if (N <= 0)
        throw std::invalid_argument("image too narrow for disparity range");
    const std::size_t row = std::size_t(N) * D, pixels = std::size_t(W) * H;
    if (SGM_OPT_CACHE_MIN) {
        previous_min_.resize(std::size_t(config_.paths - 2) * N);
        current_min_.resize(previous_min_.size());
    }
    // Horizontal BT window <= (2*cap+63)*K <= 2835; signed int16 is exact.
    if (SGM_RING16)
        ring16_.assign(std::size_t(K) * row, 0);
    else
        ring_.assign(std::size_t(K) * row, 0);
    if (SGM_FINAL_ARGMIN || SGM_NEON_FINAL_ARGMIN)
        row_argmin_.resize(N);
    // All int16 SIMD additions (before normalization included) must fit signed 16 bits.
    const int bt_max = 2 * config_.prefilter_cap + 63;
    const int max_cost = bt_max * K * K;
    const bool narrow = 2 * (max_cost + config_.p2) <= 32767 &&
                        max_cost + config_.p2 + config_.p1 <= 32767 &&
                        config_.paths * (max_cost + config_.p2) <= 32767;
    const bool narrow_window = SGM_NEON_NARROW_WINDOW && SGM_RING16 &&
                               config_.kernel == SgmKernel::Neon && narrow;
    const char *raw8_reject = "off";
    bool raw8_window = false;
    if (SGM_NEON_RAW8_WINDOW) {
        if (config_.kernel != SgmKernel::Neon)
            raw8_reject = "non_neon";
        else if (opencl_ || opencl_sgm_)
            raw8_reject = "opencl_backend";
        else if (!narrow_window)
            raw8_reject = "not_narrow_window";
        else if (bt_max > 255)
            raw8_reject = "cap_overflow";
        else if (bt_max * (K + 1) > 32767)
            raw8_reject = "horiz16_overflow";
        else {
            raw8_window = true;
            raw8_reject = "none";
        }
    }
    if (!narrow_window)
        vertical_.assign(row, 0);
    if (narrow) {
        previous16_.resize(std::size_t(config_.paths - 2) * N * (SGM4_LAYOUT ? (D + 15) / 16 * 16 : D));
        current16_.resize(previous16_.size());
        horizontal16_.resize(2 * std::size_t(SGM4_LAYOUT ? (D + 15) / 16 * 16 : D));
        if (narrow_window)
            cost16_.assign(row, 0);
        else
            cost16_.resize(row);
        sum16_.resize(row);
    } else {
        sum_.resize(row);
        previous_.resize(std::size_t(config_.paths - 2) * N * (SGM4_LAYOUT ? (D + 7) / 8 * 8 : D));
        current_.resize(previous_.size());
    }
    if (raw8_window) {
        raw8_.resize(row);
    } else {
        horizontal_.resize(2 * std::size_t(SGM4_LAYOUT ? (D + 7) / 8 * 8 : D));
        raw_.resize(std::size_t(W) * D);
    }
    const bool speckle_opt = detail::speckle_optimized();
    if (!config_.defer_speckle) speckle_.prepare(pixels, speckle_opt);
    workspace_bytes_ =
        sizeof(int) * (ring_.capacity() + vertical_.capacity() + sum_.capacity() +
                       previous_.capacity() + current_.capacity() + horizontal_.capacity() +
                       raw_.capacity()) + speckle_.bytes() +
        owned_first_.workspace_bytes() + owned_second_.workspace_bytes() +
        sizeof(int) *
            (previous_min_.capacity() + current_min_.capacity() + row_argmin_.capacity()) +
        sizeof(std::int16_t) *
            (previous16_.capacity() + current16_.capacity() + horizontal16_.capacity() +
             cost16_.capacity() + sum16_.capacity() + ring16_.capacity()) +
        sizeof(std::uint8_t) * raw8_.capacity();
    if (debug) {
        debug->cost.assign(std::size_t(H) * row, 0);
        debug->sum = debug->cost;
        debug->directions.assign(config_.paths, debug->cost);
    }
    SgmTiming t;
    const bool cpu_row_timers = (timing != nullptr) && config_.profile_cpu_stages;
    const bool neon = config_.kernel == SgmKernel::Neon;
    const bool avx = config_.kernel == SgmKernel::Avx2 || ((opencl_ || opencl_sgm_) && avx2_available());
    auto cpu_config=config_;
    if(opencl_ || opencl_sgm_)cpu_config.kernel=avx?SgmKernel::Avx2:SgmKernel::Scalar;
    if(opencl_) opencl_->begin(source,target_features,W,H,minD,D,K,config_.kernel==SgmKernel::OpenClBlock,config_.cl_tile,config_.cl_layout,config_.cl_work_group,config_.cl_prefetch,true,config_.cl_compact);
    int raw8_bt_rows = 0, raw8_cached_rows = 0;
    if (std::getenv("SGBM_DISPATCH_TRACE"))
        std::cerr << "dispatch neon=" << neon << " avx2=" << avx << " narrow=" << narrow
                  << " cpu_kernel="<<int(cpu_config.kernel)<< " minD=" << minD << " D=" << D << " paths=" << config_.paths
                  << " bt16=" << SGM_NEON_BT16 << " window=" << (SGM_OPT_WINDOW || SGM_NEON_WINDOW)
                  << " cache_min=" << SGM_OPT_CACHE_MIN << " fuse=" << SGM_OPT_FUSE
                  << " narrow_window=" << narrow_window << " path_slide=" << SGM_NEON_PATH_SLIDE
                  << " final_argmin=" << (SGM_NEON_FINAL_ARGMIN && SGM_NEON_PATH_SLIDE && SGM_OPT_FUSE && neon && narrow && D >= 8 && D <= 256 && !opencl_sgm_)
                  << " raw8_window=" << raw8_window << " raw8_bytes=" << (raw8_window ? row : 0)
                  << " raw8_reject=" << raw8_reject << '\n';
    std::array<int, 15> ring_y;
    ring_y.fill(-1);
    auto make_row_impl = [&](auto *ring, auto *vertical, int yy, int slot) {
        auto tic = cpu_row_timers ? Clock::now() : Clock::time_point{};
        int y = std::clamp(yy, 0, H - 1);
        if (SGM_OPT_WINDOW || SGM_WINDOW_REUSE) {
            int cached = -1;
            for (int k = 0; k < K; ++k)
                if (ring_y[k] == y) {
                    cached = k;
                    break;
                }
            if (cached >= 0) {
                const auto *src = ring + std::size_t(cached) * row;
                auto *dst = ring + std::size_t(slot) * row;
                for (std::size_t j = 0; j < row; ++j) {
                    vertical[j] += src[j] - dst[j];
                    dst[j] = src[j];
                }
                ring_y[slot] = y;
                if (raw8_window)
                    ++raw8_cached_rows;
                if (cpu_row_timers)
                    t.window_ms += elapsed(tic);
                return;
            }
        }
        if (raw8_window) {
            ++raw8_bt_rows;
            if constexpr (std::is_same_v<std::remove_pointer_t<decltype(vertical)>, std::int16_t>) {
                for (int x = x0; x < x1; ++x) {
                    std::uint8_t *__restrict dst = raw8_.data() + std::size_t(x - x0) * D;
                    std::size_t ai = std::size_t(y) * W + x, bi = std::size_t(y) * W + W - 1 - x + minD;
                    int d = 0;
#if defined(__aarch64__)
                    const int first[6] = {source[ai],
                                          source[pixels + ai],
                                          source[2 * pixels + ai],
                                          source[3 * pixels + ai],
                                          source[4 * pixels + ai],
                                          source[5 * pixels + ai]};
                    const std::uint8_t *target_ptrs[6];
                    for (int k = 0; k < 6; ++k)
                        target_ptrs[k] = target_features + k * pixels + bi;
                    d = detail::neon_bt8_row_u8(dst, target_ptrs, first, D);
#endif
                    if (d < D) {
                        const int av = source[ai], al = source[pixels + ai], ah = source[2 * pixels + ai];
                        const int gv = source[3 * pixels + ai], gl = source[4 * pixels + ai],
                                  gh = source[5 * pixels + ai];
                        const std::uint8_t *bv = target_features + 0 * pixels + bi;
                        const std::uint8_t *bl = target_features + 1 * pixels + bi;
                        const std::uint8_t *bh = target_features + 2 * pixels + bi;
                        const std::uint8_t *tv = target_features + 3 * pixels + bi;
                        const std::uint8_t *tlow = target_features + 4 * pixels + bi;
                        const std::uint8_t *thigh = target_features + 5 * pixels + bi;
                        bt_row_u8(dst + d, bv + d, bl + d, bh + d, tv + d, tlow + d, thigh + d, av,
                                  al, ah, gv, gl, gh, D - d);
                    }
                }
                if (cpu_row_timers)
                    t.bt_ms += elapsed(tic);
                tic = cpu_row_timers ? Clock::now() : Clock::time_point{};
                auto *target = ring + std::size_t(slot) * row;
                std::int16_t *h16 = horizontal16_.data();
                std::fill(h16, h16 + D, std::int16_t(0));
                for (int k = -r; k <= r; ++k) {
                    const auto *p = raw8_.data() + std::size_t(std::clamp(k, 0, N - 1)) * D;
                    for (int d = 0; d < D; ++d)
                        h16[d] = std::int16_t(h16[d] + p[d]);
                }
                auto window_pixel_u8 = [&](int x, int lx, int rx) {
                    const auto *left = raw8_.data() + std::size_t(lx - x0) * D;
                    const auto *right = raw8_.data() + std::size_t(rx - x0) * D;
                    update_narrow_window_u8(vertical + std::size_t(x) * D,
                                            target + std::size_t(x) * D, h16, left, right, D);
                };
                int x = 0;
                if (SGM_OPT_WINDOW || SGM_WINDOW_EDGES) {
                    for (; x < std::min(r, N); ++x)
                        window_pixel_u8(x, x0, std::min(x0 + x + r + 1, x1 - 1));
                    for (; x < N - r - 1; ++x)
                        window_pixel_u8(x, x0 + x - r, x0 + x + r + 1);
                }
                for (; x < N; ++x)
                    window_pixel_u8(x, std::clamp(x0 + x - r, x0, x1 - 1),
                                    std::clamp(x0 + x + r + 1, x0, x1 - 1));
                ring_y[slot] = y;
                if (cpu_row_timers)
                    t.window_ms += elapsed(tic);
                return;
            }
        }
        if(opencl_){
            const auto* gpu_raw=opencl_->bt_row(y);
            std::copy(gpu_raw,gpu_raw+row,raw_.begin()+std::size_t(x0)*D);
        } else for (int x = x0; x < x1; ++x) {
            int *__restrict dst = raw_.data() + std::size_t(x) * D;
            std::size_t ai = std::size_t(y) * W + x, bi = std::size_t(y) * W + W - 1 - x + minD;
            int d = 0;
#if defined(__aarch64__)
            if (neon) {
                const int first[6] = {source[ai],
                                      source[pixels + ai],
                                      source[2 * pixels + ai],
                                      source[3 * pixels + ai],
                                      source[4 * pixels + ai],
                                      source[5 * pixels + ai]};
                const std::uint8_t *target[6];
                for (int k = 0; k < 6; ++k)
                    target[k] = target_features + k * pixels + bi;
                d = detail::neon_bt8_row(dst, target, first, D);
            }
#endif
            const int av = source[ai], al = source[pixels + ai], ah = source[2 * pixels + ai];
            const int gv = source[3 * pixels + ai], gl = source[4 * pixels + ai],
                      gh = source[5 * pixels + ai];
            const std::uint8_t *bv = target_features + 0 * pixels + bi;
            const std::uint8_t *bl = target_features + 1 * pixels + bi;
            const std::uint8_t *bh = target_features + 2 * pixels + bi;
            const std::uint8_t *tv = target_features + 3 * pixels + bi;
            const std::uint8_t *tlow = target_features + 4 * pixels + bi;
            const std::uint8_t *thigh = target_features + 5 * pixels + bi;
            bt_row(dst + d, bv + d, bl + d, bh + d, tv + d, tlow + d, thigh + d, av, al, ah, gv, gl,
                   gh, D - d);
        }
        if (cpu_row_timers)
            t.bt_ms += elapsed(tic);
        tic = cpu_row_timers ? Clock::now() : Clock::time_point{};
        auto *target = ring + std::size_t(slot) * row;
        // Reuse horizontal vector for window totals.
        std::fill(horizontal_.begin(), horizontal_.begin() + D, 0);
        for (int k = -r; k <= r; ++k) {
            auto *p = raw_.data() + std::size_t(std::clamp(x0 + k, x0, x1 - 1)) * D;
            add_to(horizontal_.data(), p, D);
        }
#if defined(__x86_64__) || defined(__i386__)
        if constexpr (std::is_same_v<std::remove_pointer_t<decltype(vertical)>, int>) {
            if (SGM4_WINDOW && avx) {
                detail::avx_window_row(vertical, target, horizontal_.data(), raw_.data(),
                                       N, D, x0, x1, r);
                ring_y[slot] = y;
                if (cpu_row_timers) t.window_ms += elapsed(tic);
                return;
            }
        }
#endif
        auto window_pixel = [&](int x, int lx, int rx) {
            const auto *left = raw_.data() + std::size_t(lx) * D;
            const auto *right = raw_.data() + std::size_t(rx) * D;
            if constexpr (std::is_same_v<std::remove_pointer_t<decltype(vertical)>, std::int16_t>)
                update_narrow_window(vertical + std::size_t(x) * D, target + std::size_t(x) * D,
                                     horizontal_.data(), left, right, D);
            else
                update_window(vertical + std::size_t(x) * D, target + std::size_t(x) * D,
                              horizontal_.data(), left, right, D, neon, avx);
        };
        int x = 0;
        if (SGM_OPT_WINDOW || SGM_WINDOW_EDGES) {
            for (; x < std::min(r, N); ++x)
                window_pixel(x, x0, std::min(x0 + x + r + 1, x1 - 1));
            for (; x < N - r - 1; ++x)
                window_pixel(x, x0 + x - r, x0 + x + r + 1);
        }
        for (; x < N; ++x)
            window_pixel(x, std::clamp(x0 + x - r, x0, x1 - 1),
                         std::clamp(x0 + x + r + 1, x0, x1 - 1));
        ring_y[slot] = y;
        if (cpu_row_timers)
            t.window_ms += elapsed(tic);
    };
    auto make_row = [&](int yy, int slot) {
        if (narrow_window)
            make_row_impl(ring16_.data(), cost16_.data(), yy, slot);
        else if (SGM_RING16)
            make_row_impl(ring16_.data(), vertical_.data(), yy, slot);
        else
            make_row_impl(ring_.data(), vertical_.data(), yy, slot);
    };
    if(!opencl_sgm_ && config_.kernel!=SgmKernel::OpenClBlock)
        for (int k = 0; k < K; ++k) make_row(k-r,k);
    disp = cv::Mat(H, W, CV_16S, cv::Scalar((minD - 1) * 16));
    if (diagnostics)
        diagnostics->wta = disp.clone();
    if(opencl_sgm_) {
      try {
        if(config_.kernel==SgmKernel::OpenClSgmWtaGpuFeatures||config_.kernel==SgmKernel::OpenClSgmStreaming){
            t.gpu=opencl_sgm_->run_with_gpu_features(a.raw_image_,b.raw_image_,W,H,config_,narrow,disp,debug,diagnostics);
            if(debug){SgmFeatures ca,cb;cv::Mat ia(H,W,CV_8UC1,const_cast<uint8_t*>(a.raw_image_)),ib(H,W,CV_8UC1,const_cast<uint8_t*>(b.raw_image_));ca.prepare_layouts(ia,config_.prefilter_cap,false,false);cb.prepare_layouts(ib,config_.prefilter_cap,false,false);std::vector<uint8_t>ga,gb;opencl_sgm_->debug_read_features(ga,gb,W,H,a.raw_image_,b.raw_image_);if(ga!=ca.planes_||gb!=cb.planes_){for(size_t i=0;i<ga.size();++i)if(ga[i]!=ca.planes_[i]||gb[i]!=cb.planes_[i]){std::cerr<<"feature golden index="<<i<<" A="<<int(ga[i])<<"/"<<int(ca.planes_[i])<<" B="<<int(gb[i])<<"/"<<int(cb.planes_[i])<<"\n";break;}throw std::runtime_error("GPU feature planes differ from CPU golden");}}
        }else t.gpu=opencl_sgm_->run(source,target_features,W,H,config_,narrow,disp,debug,diagnostics);
      } catch (...) {
        opencl_sgm_->drain_after_error();
        throw;
      }
    }
    if(config_.kernel!=SgmKernel::OpenClSgmWta&&config_.kernel!=SgmKernel::OpenClSgmWtaGpuFeatures&&config_.kernel!=SgmKernel::OpenClSgmStreaming)
    for (int y = 0; y < H; ++y) {
        if(!opencl_sgm_ && config_.kernel==SgmKernel::OpenClBlock){const auto*p=opencl_->block_row(y);std::copy(p,p+row,vertical_.begin());}
        else if (!opencl_sgm_ && y) make_row(y+r,(y-1)%K);
        auto tic = cpu_row_timers ? Clock::now() : Clock::time_point{};
        auto aggregate = [&](const auto *cost, auto *scores, auto &prev, auto &curr,
                             auto *horizontal) {
#if defined(__x86_64__) || defined(__i386__)
            if (SGM_AVX_ROW && avx && config_.paths == 3) {
                aggregate_avx_row(cost, scores, prev, curr, horizontal, previous_min_, current_min_,
                                  N, D, y, cpu_config, debug, row_argmin_.data());
                return;
            }
#endif
            if (SGM_PATH3 && config_.paths == 3)
                aggregate_row<std::remove_cv_t<std::remove_pointer_t<decltype(cost)>>, 3>(
                    cost, scores, prev, curr, horizontal, previous_min_, current_min_, N, D, y,
                    cpu_config, debug, row_argmin_.data());
            else
                aggregate_row(cost, scores, prev, curr, horizontal, previous_min_, current_min_, N,
                              D, y, cpu_config, debug, row_argmin_.data());
        };
        if(opencl_sgm_) {
            if(narrow)std::copy(opencl_sgm_->sum16().data()+std::size_t(y)*row,opencl_sgm_->sum16().data()+std::size_t(y+1)*row,sum16_.begin());
            else std::copy(opencl_sgm_->sum32().data()+std::size_t(y)*row,opencl_sgm_->sum32().data()+std::size_t(y+1)*row,sum_.begin());
        } else if (narrow) {
            if (!narrow_window) {
                std::copy(vertical_.begin(), vertical_.end(), cost16_.begin());
                if (cpu_row_timers) { t.convert_ms += elapsed(tic); tic = Clock::now(); }
            }
            aggregate(cost16_.data(), sum16_.data(), previous16_, current16_, horizontal16_.data());
        } else
            aggregate(vertical_.data(), sum_.data(), previous_, current_, horizontal_.data());
        if (cpu_row_timers && !opencl_sgm_)
            t.aggregate_ms += elapsed(tic);
        if (debug && !opencl_sgm_) {
            if (narrow_window)
                std::copy(cost16_.begin(), cost16_.end(), debug->cost.data() + std::size_t(y) * row);
            else
                std::copy(vertical_.begin(), vertical_.end(), debug->cost.data() + std::size_t(y) * row);
            if (narrow)
                std::copy(sum16_.begin(), sum16_.end(), debug->sum.data() + std::size_t(y) * row);
            else
                std::copy(sum_.begin(), sum_.end(), debug->sum.data() + std::size_t(y) * row);
        }
        tic = cpu_row_timers ? Clock::now() : Clock::time_point{};
#if SGM_AVX_SELECT_ROW
#define SGM_SELECT_INLINE __attribute__((always_inline))
#else
#define SGM_SELECT_INLINE
#endif
        auto select_row = [&](const auto *scores) SGM_SELECT_INLINE {
            for (int x = 0; x < N; ++x) {
                const auto *s = scores + std::size_t(x) * D;
                int min_cost, best;
                int fused_competitor = std::numeric_limits<int>::max();
                const bool use_neon_final_argmin =
                    SGM_NEON_FINAL_ARGMIN && SGM_NEON_PATH_SLIDE && SGM_OPT_FUSE && neon &&
                    std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(scores)>>, std::int16_t> &&
                    D >= 8 && D <= 256 && !opencl_sgm_;
#if defined(__x86_64__) || defined(__i386__)
                if (SGM4_WTA && avx) {
                    auto result = detail::avx_wta(s, D);
                    min_cost = result.cost; best = result.index; fused_competitor = result.competitor;
                } else
#endif
                if (SGM_FINAL_ARGMIN || use_neon_final_argmin) {
                    min_cost = row_argmin_[x] >> 8;
                    best = row_argmin_[x] & 255;
                } else if (SGM_OPT_ARGMIN) {
                    std::pair<int, int> result;
#if defined(__x86_64__) || defined(__i386__)
                    if (SGM_AVX_SELECT && avx)
                        result = detail::avx_argmin(s, D);
                    else
#endif
                        result = detail::argmin(s, D, neon);
                    min_cost = result.first;
                    best = result.second;
                } else {
                    min_cost = minimum_value(s, D);
                    best = 0;
                    while (s[best] != min_cost)
                        ++best;
                }
                if (diagnostics)
                    diagnostics->wta.ptr<short>(y)[x + x0] = short((best + minD) * 16);
                // The validated sum bound <=712625 makes the 100x product safe in int32.
                // factor is nonnegative: reducing the eligible competitor costs first is
                // exactly equivalent to multiplying every cost, including uniqueness=100.
                // Exclude best +/- 1, and preserve the no-competitor case for tiny D.
                auto competing = [&](const auto *values, int count) {
#if defined(__x86_64__) || defined(__i386__)
                    if (SGM_AVX_SELECT && avx)
                        return detail::avx_min(values, count);
#endif
                    return detail::competitor_min(values, count, neon);
                };
                int competitor = std::numeric_limits<int>::max();
#if defined(__x86_64__) || defined(__i386__)
                if (SGM4_WTA && avx)
                    competitor = fused_competitor;
                else
#endif
                {
                if (best > 1)
                    competitor = competing(s, best - 1);
                if (best + 2 < D)
                    competitor = std::min(competitor, competing(s + best + 2, D - best - 2));
                }
                const bool unique = competitor == std::numeric_limits<int>::max() ||
                                    competitor * (100 - config_.uniqueness) >= min_cost * 100;
                if (!unique)
                    continue;
                int q = 0;
                if (best > 0 && best + 1 < D) {
                    int denom = std::max(1, s[best - 1] + s[best + 1] - 2 * s[best]);
                    // Signed integer division truncates toward zero; no float rounding.
                    q = std::clamp((s[best - 1] - s[best + 1]) * 8 / denom, -8, 8);
                }
                disp.ptr<short>(y)[x + x0] = short((best + minD) * 16 + q);
            }
        };
#if defined(__x86_64__) || defined(__i386__)
        auto select_avx_row = [&](const auto *scores) SGM_AVX2_TARGET { select_row(scores); };
        if (SGM_AVX_SELECT_ROW && avx) {
            if (narrow)
                select_avx_row(sum16_.data());
            else
                select_avx_row(sum_.data());
        } else
#endif
            if (narrow)
            select_row(sum16_.data());
        else
            select_row(sum_.data());
#undef SGM_SELECT_INLINE
        if (cpu_row_timers)
            t.select_ms += elapsed(tic);
    }
    if (diagnostics)
        diagnostics->unique = disp.clone();
    if (selected)
        *selected = disp.clone();
    auto tic = timing ? Clock::now() : Clock::time_point{};
    const short invalid = short((minD - 1) * 16);
    if (!config_.defer_speckle)
        speckle_.apply(disp, invalid, config_.speckle_size, config_.speckle_range, speckle_opt);
    if(timing) t.speckle_ms=config_.defer_speckle?0.:elapsed(tic);
    if(opencl_) t.gpu=opencl_->finish();
    if (std::getenv("SGBM_DISPATCH_TRACE") && raw8_window)
        std::cerr << "raw8_summary bt_rows=" << raw8_bt_rows << " cached_rows=" << raw8_cached_rows
                  << " raw8_bytes=" << raw8_.capacity() << '\n';
    if (timing) {
        *timing = t;
    }
}
} // namespace ace_unav::sensor
