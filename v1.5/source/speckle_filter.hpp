#pragma once
#include <opencv2/core.hpp>
#include <cstdint>
#include <array>
#include <string>
#include <cstdlib>
#include <vector>

namespace ace_unav::sensor::detail {
// Same row-major seeds, FIFO traversal and left/right/up/down neighbors as the
// original implementation. Only visited storage and address arithmetic change.
inline void speckle_equivalent(cv::Mat& disp, short invalid, int size, int range,
                               std::vector<std::uint8_t>& seen, std::vector<int>& queue) {
    if (!size) return;
    const int W = disp.cols, H = disp.rows;
    seen.assign(disp.total(), 0);
    queue.reserve(disp.total());
    // Production Q4 maps are continuous; retain support for strided test/ROI maps.
    const bool packed = disp.isContinuous();
    auto pixel = [&](int p) -> short& {
        if (packed) return disp.ptr<short>()[p];
        return disp.ptr<short>(p / W)[p % W];
    };
    const int limit = range * 16;
    for (int y = 0; y < H; ++y) {
        const auto* row = disp.ptr<short>(y);
        for (int x = 0; x < W; ++x) {
            const int origin = y * W + x;
            if (seen[origin] || row[x] == invalid) continue;
            queue.clear();
            queue.push_back(origin);
            seen[origin] = 1;
            for (std::size_t i = 0; i < queue.size(); ++i) {
                const int p = queue[i], py = p / W, px = p - py * W;
                const int v = pixel(p);
                auto visit = [&](int n) {
                    if (seen[n]) return;
                    const int z = pixel(n);
                    if (z != invalid && std::abs(v - z) <= limit) {
                        seen[n] = 1;
                        queue.push_back(n);
                    }
                };
                if (px > 0) visit(p - 1);
                if (px + 1 < W) visit(p + 1);
                if (py > 0) visit(p - W);
                if (py + 1 < H) visit(p + W);
            }
            if (queue.size() <= std::size_t(size))
                for (int p : queue) pixel(p) = invalid;
        }
    }
}
// Runtime option is sampled by the submitting thread, never by the worker.
inline bool speckle_optimized() {
    const char* value = std::getenv("V24_SPECKLE_OPT");
#ifndef AI1_SPECKLE_OPT
#define AI1_SPECKLE_OPT 0
#endif
    return value ? std::string(value) == "1" : AI1_SPECKLE_OPT != 0;
}
struct SpeckleWorkspace {
    std::vector<int> labels, queue;
    std::vector<std::uint8_t> seen;
    void prepare(std::size_t pixels, bool optimized) {
        if (optimized) {
            // A serial runtime switch must not retain the unused old labels.
            if (!labels.empty()) std::vector<int>().swap(labels);
            seen.resize(pixels);
        } else {
            if (!seen.empty()) std::vector<std::uint8_t>().swap(seen);
            labels.assign(pixels, 0);
        }
        queue.clear(); queue.reserve(pixels);
    }
    std::size_t bytes() const {
        return sizeof(int)*(labels.capacity()+queue.capacity())+seen.capacity();
    }
    void apply(cv::Mat& disp, short invalid, int size, int range, bool optimized) {
        if (optimized) { speckle_equivalent(disp, invalid, size, range, seen, queue); return; }
        const int W=disp.cols, H=disp.rows;
        if (size)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int origin = y * W + x;
                if (labels[origin] || disp.ptr<short>(y)[x] == invalid)
                    continue;
                queue.clear();
                queue.push_back(origin);
                labels[origin] = 1;
                for (std::size_t i = 0; i < queue.size(); ++i) {
                    int p = queue[i], py = p / W, px = p % W;
                    short v = disp.ptr<short>(py)[px];
                    for (auto delta :
                         std::array<std::pair<int, int>, 4>{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}}) {
                        int nx = px + delta.first, ny = py + delta.second;
                        if (nx < 0 || nx >= W || ny < 0 || ny >= H)
                            continue;
                        int n = ny * W + nx;
                        short z = disp.ptr<short>(ny)[nx];
                        if (!labels[n] && z != invalid &&
                            std::abs(int(v) - z) <= range * 16) {
                            labels[n] = 1;
                            queue.push_back(n);
                        }
                    }
                }
                if (queue.size() <= std::size_t(size))
                    for (int p : queue)
                        disp.ptr<short>(p / W)[p % W] = invalid;
            }
    }
};
} // namespace ace_unav::sensor::detail
