#pragma once
#include <opencv2/core.hpp>
#include <cstdint>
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
} // namespace ace_unav::sensor::detail
