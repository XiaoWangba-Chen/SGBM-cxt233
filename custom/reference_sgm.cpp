#include "custom_sgbm.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace ace_unav::sensor {
// Deliberately independent: full cost/path volumes, direct box sums,
// direct mathematical recurrence. No calls to production feature/step/filter code.
void reference_sgm(const cv::Mat &a, const cv::Mat &b, const CustomSgbmConfig &c, cv::Mat &output,
                   SgmDebug *debug, std::size_t *workspace, cv::Mat *selected,
                   cv::Mat *three_path_output, cv::Mat *three_path_selected) {
    const int w = a.cols, h = a.rows, D = c.disparities, r = c.block_size / 2;
    const int begin = std::max(0, c.minimum_disparity + D - 1),
              end = std::min(w, w + c.minimum_disparity), n = end - begin;
    if (n <= 0)
        throw std::invalid_argument("reference image too narrow");
    const std::size_t count = std::size_t(h) * n * D, plane = std::size_t(w) * h;
    std::vector<int> feature(12 * plane), cost(count), total(count, 0), path(count);
    std::vector<int> raw(count), horizontal(count);
    auto clamp = [](int x, int hi) { return std::max(0, std::min(x, hi - 1)); };
    for (int camera = 0; camera < 2; ++camera) {
        const cv::Mat &image = camera ? b : a;
        auto px = [&](int y, int x) {
            return int(image.ptr<unsigned char>(clamp(y, h))[clamp(x, w)]);
        };
        auto grad = [&](int y, int x) {
            y = clamp(y, h);
            x = clamp(x, w);
            int g = 2 * (px(y, x + 1) - px(y, x - 1)) + px(y - 1, x + 1) - px(y - 1, x - 1) +
                    px(y + 1, x + 1) - px(y + 1, x - 1);
            return std::max(-c.prefilter_cap, std::min(g, c.prefilter_cap)) + c.prefilter_cap;
        };
        for (int channel = 0; channel < 2; ++channel)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    int v = channel ? grad(y, x) : px(y, x);
                    int left = (v + (channel ? grad(y, x - 1) : px(y, x - 1))) / 2;
                    int right = (v + (channel ? grad(y, x + 1) : px(y, x + 1))) / 2;
                    auto i = std::size_t(camera * 6 + channel * 3) * plane + std::size_t(y) * w + x;
                    feature[i] = v;
                    feature[i + plane] = std::min(v, std::min(left, right));
                    feature[i + 2 * plane] = std::max(v, std::max(left, right));
                }
    }
    // Full-volume, direct separable box definition. Unlike production this
    // retains every raw/horizontal row and sums each neighbor explicitly.
    for (int y = 0; y < h; ++y)
        for (int xx = 0; xx < n; ++xx) {
            int x = begin + xx;
            for (int di = 0; di < D; ++di) {
                int target = x - c.minimum_disparity - di, matching = 0;
                for (int ch = 0; ch < 2; ++ch) {
                    std::size_t l = std::size_t(ch * 3) * plane + std::size_t(y) * w + x;
                    std::size_t rr = std::size_t(6 + ch * 3) * plane + std::size_t(y) * w + target;
                    int e1 = std::max(0, std::max(feature[l] - feature[rr + 2 * plane],
                                                  feature[rr + plane] - feature[l]));
                    int e2 = std::max(0, std::max(feature[rr] - feature[l + 2 * plane],
                                                  feature[l + plane] - feature[rr]));
                    int value = std::min(e1, e2);
                    matching += ch ? value : value / 4;
                }
                raw[(std::size_t(y) * n + xx) * D + di] = matching;
            }
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < n; ++x)
            for (int dx = -r; dx <= r; ++dx) {
                auto target = (std::size_t(y) * n + x) * D;
                auto source = (std::size_t(y) * n + clamp(x + dx, n)) * D;
                for (int d = 0; d < D; ++d)
                    horizontal[target + d] += raw[source + d];
            }
    for (int y = 0; y < h; ++y)
        for (int dy = -r; dy <= r; ++dy) {
            auto target = std::size_t(y) * n * D, source = std::size_t(clamp(y + dy, h)) * n * D;
            for (std::size_t i = 0; i < std::size_t(n) * D; ++i)
                cost[target + i] += horizontal[source + i];
        }
    if (debug) {
        debug->cost = cost;
        debug->directions.clear();
    }
    std::vector<unsigned char> visited(plane, 0);
    std::vector<int> component;
    component.reserve(plane);
    auto select_and_filter = [&](cv::Mat &output, cv::Mat *selected) {
        const int invalid = (c.minimum_disparity - 1) * 16;
        output = cv::Mat(h, w, CV_16S, cv::Scalar(invalid));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < n; ++x) {
                std::size_t offset = (std::size_t(y) * n + x) * D;
                int chosen = 0;
                for (int d = 1; d < D; ++d)
                    if (total[offset + d] < total[offset + chosen])
                        chosen = d;
                bool reject = false;
                for (int d = 0; d < D; ++d)
                    if (std::abs(d - chosen) > 1 &&
                        std::int64_t(total[offset + d]) * (100 - c.uniqueness) <
                            std::int64_t(total[offset + chosen]) * 100)
                        reject = true;
                if (reject)
                    continue;
                int fraction = 0;
                if (chosen > 0 && chosen < D - 1) {
                    int left = total[offset + chosen - 1], middle = total[offset + chosen],
                        right = total[offset + chosen + 1];
                    int curvature = std::max(1, left + right - 2 * middle);
                    fraction = std::max(-8, std::min(8, 8 * (left - right) / curvature));
                }
                output.ptr<short>(y)[x + begin] =
                    short(16 * (chosen + c.minimum_disparity) + fraction);
            }
        if (selected)
            *selected = output.clone();
        std::fill(visited.begin(), visited.end(), 0);
        // Independent stack-based connected-component enumeration.
        if (c.speckle_size)
            for (int root = 0; root < w * h; ++root) {
                if (visited[root] || output.ptr<short>(root / w)[root % w] == invalid)
                    continue;
                component.clear();
                component.push_back(root);
                visited[root] = 1;
                for (std::size_t index = 0; index < component.size(); ++index) {
                    int node = component[index], y = node / w, x = node % w;
                    int neighbors[4] = {x ? node - 1 : -1, x + 1 < w ? node + 1 : -1,
                                        y ? node - w : -1, y + 1 < h ? node + w : -1};
                    for (int next : neighbors)
                        if (next >= 0 && !visited[next]) {
                            int value = output.ptr<short>(next / w)[next % w];
                            if (value != invalid &&
                                std::abs(value - output.ptr<short>(y)[x]) <= 16 * c.speckle_range) {
                                visited[next] = 1;
                                component.push_back(next);
                            }
                        }
                }
                if (component.size() <= std::size_t(c.speckle_size))
                    for (int node : component)
                        output.ptr<short>(node / w)[node % w] = short(invalid);
            }
    };
    const std::array<std::pair<int, int>, 5> predecessor{
        {{-1, 0}, {1, 0}, {0, -1}, {-1, -1}, {1, -1}}};
    for (int k = 0; k < c.paths; ++k) {
        for (int y = 0; y < h; ++y)
            for (int scan = 0; scan < n; ++scan) {
                int x = k == 1 ? n - 1 - scan : scan;
                auto idx = (std::size_t(y) * n + x) * D;
                int px = x + predecessor[k].first, py = y + predecessor[k].second;
                if (px < 0 || px >= n || py < 0)
                    for (int d = 0; d < D; ++d)
                        path[idx + d] = cost[idx + d];
                else {
                    auto prior = (std::size_t(py) * n + px) * D;
                    int minimum = path[prior];
                    for (int d = 1; d < D; ++d)
                        minimum = std::min(minimum, path[prior + d]);
                    for (int d = 0; d < D; ++d) {
                        std::int64_t choice = std::min(path[prior + d], minimum + c.p2);
                        if (d > 0)
                            choice = std::min(choice, std::int64_t(path[prior + d - 1]) + c.p1);
                        if (d + 1 < D)
                            choice = std::min(choice, std::int64_t(path[prior + d + 1]) + c.p1);
                        path[idx + d] = int(cost[idx + d] + choice - minimum);
                    }
                }
                for (int d = 0; d < D; ++d)
                    total[idx + d] += path[idx + d];
            }
        if (debug)
            debug->directions.push_back(path);
        if (k == 2 && c.paths == 5 && three_path_output)
            select_and_filter(*three_path_output, three_path_selected);
    }
    if (debug)
        debug->sum = total;
    select_and_filter(output, selected);
    if (workspace)
        *workspace = sizeof(int) * (feature.capacity() + cost.capacity() + total.capacity() +
                                    path.capacity() + component.capacity() + raw.capacity() +
                                    horizontal.capacity()) +
                     visited.capacity();
}
} // namespace ace_unav::sensor
