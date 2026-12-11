#include "kb_sgm.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
namespace kb_sgm {
namespace {
constexpr float bad = 1000;
constexpr double pi = 3.14159265358979323846;
double radius(const Camera &c, double t) {
    double q = t * t;
    return t * (1 + q * (c.k[0] + q * (c.k[1] + q * (c.k[2] + q * c.k[3]))));
}
// Prove positivity of derivative by interval subdivision in q=theta^2.
// Each monomial is bounded independently; conservative rejection is intentional.
bool positive_derivative(const Camera &c, double a, double b, int depth) {
    double lo = 1;
    for (int i = 0; i < 4; ++i) {
        double coefficient = (2 * i + 3) * c.k[i];
        lo += coefficient * std::pow(coefficient >= 0 ? a : b, i + 1);
    }
    if (lo > 1e-9)
        return true;
    if (!depth)
        return false;
    double m = (a + b) / 2;
    return positive_derivative(c, a, m, depth - 1) && positive_derivative(c, m, b, depth - 1);
}
struct Rays {
        int w, h;
        std::vector<Eigen::Vector3d> r;
        cv::Mat mask;
        Camera camera;
        cv::Mat source_mask;
        Rays(const Camera &c, const cv::Mat &input)
            : w(c.width), h(c.height), r(w * h, Eigen::Vector3d::Zero()),
              mask(h, w, CV_8U, cv::Scalar(0)), camera(c), source_mask(input.clone()) {
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    if (input.at<unsigned char>(y, x) && c.unproject(x, y, r[y * w + x]))
                        mask.at<unsigned char>(y, x) = 255;
        }
};
// Two immutable camera/mask entries per calling thread. Geometry is reused across
// frames only after exact calibration and mask equality; never cache image data.
std::shared_ptr<const Rays> prepared_rays(const Camera &c, const cv::Mat &mask) {
    static thread_local std::vector<std::shared_ptr<const Rays>> cache;
    for (const auto &item : cache) {
        const auto &a = item->camera;
        if (a.width == c.width && a.height == c.height && a.fx == c.fx && a.fy == c.fy &&
            a.cx == c.cx && a.cy == c.cy && a.k == c.k && a.max_theta == c.max_theta &&
            cv::norm(item->source_mask, mask, cv::NORM_INF) == 0)
            return item;
    }
    auto entry = std::make_shared<const Rays>(c, mask);
    if (cache.size() == 2)
        cache.erase(cache.begin());
    cache.push_back(entry);
    return entry;
}
float ncc(double a, double aa, double b, double bb, double ab, const Options &o) {
    double va = std::max(0., aa - a * a / ((2 * o.window_radius + 1) * (2 * o.window_radius + 1))),
           vb = std::max(0., bb - b * b / ((2 * o.window_radius + 1) * (2 * o.window_radius + 1)));
    if (va < ((2 * o.window_radius + 1) * (2 * o.window_radius + 1)) * o.texture_std *
                 o.texture_std ||
        vb <
            ((2 * o.window_radius + 1) * (2 * o.window_radius + 1)) * o.texture_std * o.texture_std)
        return bad;
    return float(1 -
                 std::clamp((ab - a * b / ((2 * o.window_radius + 1) * (2 * o.window_radius + 1))) /
                                std::sqrt(va * vb),
                            -1., 1.));
}
void path(const float *c, const float *prev, float *out, int d, const Options &o, int outputs = -1) {
    if (outputs < 0) outputs = d;
    if (!prev || *std::min_element(c, c + d) >= bad) {
        std::copy_n(c, d, out);
        return;
    }
    float m = *std::min_element(prev, prev + d);
    // No predecessor state: restart instead of subtracting two invalid sentinels.
    if (m >= bad) {
        std::copy_n(c, d, out);
        return;
    }
    for (int i = 0; i < d; ++i) {
        float v = std::min(prev[i], m + o.p2);
        if (i > 0 && i < outputs)
            v = std::min(v, prev[i - 1] + o.p1);
        if (i + 1 < outputs)
            v = std::min(v, prev[i + 1] + o.p1);
        out[i] = c[i] + v - m;
    }
}
void check_input(const cv::Mat &im, const cv::Mat &mask, const Camera &c) {
    c.validate();
    if (im.type() != CV_8U || mask.type() != CV_8U || im.size() != mask.size() ||
        im.cols != c.width || im.rows != c.height)
        throw std::invalid_argument("Expected same-size gray8 image, mask and camera");
}
}
void Camera::validate() const {
    if (width < 5 || height < 5 || !std::isfinite(fx) || !std::isfinite(fy) || fx <= 0 || fy <= 0 ||
        !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(max_theta) || max_theta <= 0 ||
        max_theta >= pi)
        throw std::invalid_argument("Invalid KB camera");
    for (double v : k)
        if (!std::isfinite(v))
            throw std::invalid_argument("Invalid KB coefficient");
    if (!positive_derivative(*this, 0, max_theta * max_theta, 22))
        throw std::invalid_argument("KB model not provably monotone in angular domain");
}
Camera Camera::scaled(int w, int h) const {
    validate();
    Camera c = *this;
    double sx = double(w) / width, sy = double(h) / height;
    c.width = w;
    c.height = h;
    c.fx *= sx;
    c.fy *= sy;
    // OpenCV resize samples pixel centers at (dst+.5)/scale-.5.
    c.cx = (cx + .5) * sx - .5;
    c.cy = (cy + .5) * sy - .5;
    c.validate();
    return c;
}
bool Camera::project(const Eigen::Vector3d &p, Eigen::Vector2d &uv) const {
    if (!p.allFinite() || p.squaredNorm() < 1e-24)
        return false;
    double r = std::hypot(p.x(), p.y()), t = std::atan2(r, p.z());
    if (t > max_theta)
        return false;
    if (r < 1e-12) {
        if (p.z() <= 0)
            return false;
        uv = {cx, cy};
    } else {
        double s = radius(*this, t) / r;
        uv = {fx * s * p.x() + cx, fy * s * p.y() + cy};
    }
    if (uv.x() < -1e-9 || uv.y() < -1e-9 || uv.x() > width - 1 + 1e-9 || uv.y() > height - 1 + 1e-9)
        return false;
    uv.x() = std::clamp(uv.x(), 0., double(width - 1));
    uv.y() = std::clamp(uv.y(), 0., double(height - 1));
    return true;
}
bool Camera::unproject(double u, double v, Eigen::Vector3d &ray) const {
    if (!std::isfinite(u) || !std::isfinite(v) || u < 0 || v < 0 || u > width - 1 || v > height - 1)
        return false;
    double x = (u - cx) / fx, y = (v - cy) / fy, r = std::hypot(x, y);
    if (r > radius(*this, max_theta))
        return false;
    double lo = 0, hi = max_theta;
    for (int i = 0; i < 55; ++i) {
        double m = (lo + hi) / 2;
        if (radius(*this, m) < r)
            lo = m;
        else
            hi = m;
    }
    double t = (lo + hi) / 2, s = r > 1e-15 ? std::sin(t) / r : 1;
    ray = {s * x, s * y, std::cos(t)};
    return true;
}
void Options::validate() const {
    if (labels < 3 || tile_rows < 1 || window_radius < 1 || window_radius > 4 ||
        !std::isfinite(min_range) || !std::isfinite(max_range) || min_range <= 0 ||
        max_range <= min_range || !std::isfinite(texture_std) || texture_std <= 0 ||
        !std::isfinite(max_cost) || max_cost <= 0 || max_cost >= 2 || !std::isfinite(uniqueness) ||
        uniqueness <= 0 || !std::isfinite(p1) || !std::isfinite(p2) || p1 < 0 || p2 < p1 ||
        !std::isfinite(min_angle_deg) || min_angle_deg < 1 || min_angle_deg >= 90 ||
        !std::isfinite(lr_original_px) || lr_original_px <= 0)
        throw std::invalid_argument("Invalid KB SGM options");
}
std::vector<RayRangeM> Options::candidates() const {
    validate();
    std::vector<RayRangeM> r;
    for (int i = 0; i < labels; ++i)
        r.push_back({1 / (1 / max_range + i * (1 / min_range - 1 / max_range) / (labels - 1))});
    return r;
}
bool sample(const cv::Mat &im, const cv::Mat &mask, double u, double v, double &value) {
    if (!std::isfinite(u) || !std::isfinite(v) || u < 0 || v < 0 || u >= im.cols - 1 ||
        v >= im.rows - 1)
        return false;
    int x = int(u), y = int(v);
    if (!mask.at<unsigned char>(y, x) || !mask.at<unsigned char>(y, x + 1) ||
        !mask.at<unsigned char>(y + 1, x) || !mask.at<unsigned char>(y + 1, x + 1))
        return false;
    double a = u - x, b = v - y;
    value = (1 - b) * ((1 - a) * im.at<unsigned char>(y, x) + a * im.at<unsigned char>(y, x + 1)) +
            b * ((1 - a) * im.at<unsigned char>(y + 1, x) + a * im.at<unsigned char>(y + 1, x + 1));
    return true;
}
bool sample_cubic(const cv::Mat &image, const cv::Mat &mask, double u, double v, double &value) {
    if (!std::isfinite(u) || !std::isfinite(v) || u < 1 || v < 1 || u >= image.cols - 2 ||
        v >= image.rows - 2)
        return false;
    int x = int(u), y = int(v);
    double a = u - x, b = v - y;
    auto weights = [](double t) {
        return std::array<double, 4>{
            -.5 * t + t * t - .5 * t * t * t, 1 - 2.5 * t * t + 1.5 * t * t * t,
            .5 * t + 2 * t * t - 1.5 * t * t * t, -.5 * t * t + .5 * t * t * t};
    };
    auto wx = weights(a), wy = weights(b);
    value = 0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
            if (!mask.at<unsigned char>(y + j - 1, x + i - 1))
                return false;
            value += wy[j] * wx[i] * image.at<unsigned char>(y + j - 1, x + i - 1);
        }
    return true;
}
namespace {
constexpr int reason_count = int(Reject::Count);
std::uint32_t bit(Reject r) { return r == Reject::Accepted ? 0u : 1u << (int(r) - 1); }
void initialize_diagnostics(Diagnostics *d, int w, int h, int labels) {
    if (!d)
        return;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    d->first_reject = cv::Mat(h, w, CV_8U, cv::Scalar(int(Reject::NoCandidate)));
    d->flags = cv::Mat::zeros(h, w, CV_32S);
    d->evaluated = cv::Mat::zeros(h, w, CV_32S);
    d->candidate_counts = cv::Mat::zeros(h, w, CV_32SC(reason_count));
    d->raw_winner = cv::Mat(h, w, CV_16S, cv::Scalar(-1));
    d->winner = d->raw_winner.clone();
    d->selected_cost = cv::Mat(h, w, CV_32F, cv::Scalar(nan));
    d->margin = d->selected_cost.clone();
    d->competition_raw_margin = d->selected_cost.clone();
    d->competition_aggregate_margin = d->selected_cost.clone();
    d->competition_raw_index = d->winner.clone();
    d->competition_aggregate_index = d->winner.clone();
    d->left_error = d->selected_cost.clone();
    d->right_error = d->selected_cost.clone();
    d->candidate_totals.assign(reason_count, 0);
    d->candidate_first_totals.assign(reason_count, 0);
    for (auto &p : d->probes) {
        if (p.x < 0 || p.x >= w || p.y < 0 || p.y >= h)
            throw std::invalid_argument("Probe outside image");
        p.cost.assign(labels, bad);
        p.left = p.right = p.vertical = p.cost;
    }
}
std::uint32_t texture_flags(double a, double aa, double b, double bb, const Options &o) {
    std::uint32_t f = 0;
    if (std::max(0., aa - a * a / ((2 * o.window_radius + 1) * (2 * o.window_radius + 1))) <
        ((2 * o.window_radius + 1) * (2 * o.window_radius + 1)) * o.texture_std * o.texture_std)
        f |= bit(Reject::LeftTexture);
    if (std::max(0., bb - b * b / ((2 * o.window_radius + 1) * (2 * o.window_radius + 1))) <
        ((2 * o.window_radius + 1) * (2 * o.window_radius + 1)) * o.texture_std * o.texture_std)
        f |= bit(Reject::RightTexture);
    return f;
}
Reject first_flag(std::uint32_t f) {
    for (int i = 1; i < reason_count; ++i)
        if (f & bit(Reject(i)))
            return Reject(i);
    return Reject::Accepted;
}
bool adequate_angle(const Eigen::Vector3d &direction, const Eigen::Vector3d &point,
                    const Options &o) {
    return direction.dot(point) <= std::cos(o.min_angle_deg * pi / 180) * point.norm();
}
}
const char *reject_name(Reject r) {
    static const char *names[] = {"accepted",
                                  "source_window",
                                  "target_projection",
                                  "target_sample",
                                  "left_texture",
                                  "right_texture",
                                  "ncc",
                                  "uniqueness",
                                  "global_boundary",
                                  "local_boundary",
                                  "triangulation",
                                  "other_unreliable",
                                  "left_reprojection",
                                  "right_reprojection",
                                  "plane_degenerate",
                                  "no_candidate",
                                  "discontinuity",
                                  "range_competition"};
    return int(r) < reason_count ? names[int(r)] : "invalid_reason";
}
std::vector<float> sgm_path_step(const std::vector<float> &c, const std::vector<float> &previous,
                                 const Options &o, int output_labels) {
    o.validate();
    if (c.empty() || (!previous.empty() && previous.size() != c.size()))
        throw std::invalid_argument("Invalid path vector");
    std::vector<float> result(c.size());
    path(c.data(), previous.empty() ? nullptr : previous.data(), result.data(), int(c.size()), o, output_labels);
    return result;
}
bool project_hypothesis(const Camera &camera, const Eigen::Vector3d &ray,
                        const Eigen::Vector3d &translation, double rho, Eigen::Vector2d &uv) {
    if (!std::isfinite(rho) || rho < 0 || !ray.allFinite() || !translation.allFinite())
        throw std::invalid_argument("Invalid rejection projection");
    return camera.project(ray + rho * translation, uv);
}
RangeImage one_way(const cv::Mat &src, const cv::Mat &dst, const cv::Mat &sm, const cv::Mat &dm,
                   const Camera &sc, const Camera &dc, const Eigen::Isometry3d &t, const Options &o,
                   bool scalar, const Experiment &experiment, Diagnostics *diagnostics) {
    check_input(src, sm, sc);
    check_input(dst, dm, dc);
    o.validate();
    if (!t.matrix().allFinite() ||
        (t.matrix().row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-12 ||
        (t.linear().transpose() * t.linear() - Eigen::Matrix3d::Identity()).norm() > 1e-7 ||
        std::abs(t.linear().determinant() - 1) > 1e-7 || t.translation().norm() < 1e-6)
        throw std::invalid_argument("Invalid stereo transform");
    const auto candidates = o.candidates();
    const int nc = int(experiment.rejection_hypotheses.size()), stride = o.labels + nc;
    if ((experiment.competition == CompetitionStage::Disabled) != (nc == 0))
        throw std::invalid_argument("Competition stage and hypotheses disagree");
    if (nc && (experiment.geometry_before_cost || experiment.window != WindowModel::Sphere))
        throw std::invalid_argument("Competition currently requires sphere windows without geometry pruning");
    for (const auto &hypothesis : experiment.rejection_hypotheses) {
        double rho = hypothesis.inverse_range;
        bool valid = std::isfinite(rho) &&
            ((hypothesis.kind == HypothesisKind::Infinity && rho == 0) ||
             (hypothesis.kind == HypothesisKind::NearOutside && rho > 1 / o.min_range) ||
             (hypothesis.kind == HypothesisKind::FarOutside && rho > 0 && rho < 1 / o.max_range));
        if (!valid) throw std::invalid_argument("Rejection hypothesis is not outside output range");
    }
    const int w = sc.width, h = sc.height, d = o.labels, radius = o.window_radius,
              side = 2 * radius + 1, patch_count = side * side;
    if (experiment.window == WindowModel::OraclePlane &&
        (!experiment.allow_oracle || experiment.normal_left.type() != CV_32FC3 ||
         experiment.normal_left.size() != src.size()))
        throw std::invalid_argument(
            "Oracle plane requires explicit synthetic permission and a normal map");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    RangeImage out{cv::Mat(h, w, CV_32F, cv::Scalar(nan)), cv::Mat::zeros(h, w, CV_8U),
                   cv::Mat::zeros(h, w, CV_32F), cv::Mat(h, w, CV_32F, cv::Scalar(nan)),
                   cv::Mat::zeros(h, w, CV_8U)};
    initialize_diagnostics(diagnostics, w, h, d);
    if (diagnostics)
        for (auto &p : diagnostics->probes) {
            p.competitor_cost.assign(nc, bad);
            p.competitor_left = p.competitor_right = p.competitor_vertical = p.competitor_cost;
        }
    auto source_geometry = prepared_rays(sc, sm), target_geometry = prepared_rays(dc, dm);
    const Rays &rays = *source_geometry;
    const Rays &target_rays = *target_geometry;
    std::vector<Eigen::Vector3d> rotated(w * h);
    for (int i = 0; i < w * h; ++i)
        rotated[i] = t.linear() * rays.r[i];
    cv::Mat complete;
    cv::erode(rays.mask, complete, cv::Mat::ones(side, side, CV_8U), {-1, -1}, 1,
              cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat source64, source_sum, source_squared_sum, source_low;
    src.convertTo(source64, CV_64F);
    cv::boxFilter(source64, source_sum, -1, {side, side}, {-1, -1}, false, cv::BORDER_CONSTANT);
    cv::boxFilter(source64.mul(source64), source_squared_sum, -1, {side, side}, {-1, -1}, false,
                  cv::BORDER_CONSTANT);
    cv::compare(source_squared_sum - source_sum.mul(source_sum) / patch_count,
                ((2 * o.window_radius + 1) * (2 * o.window_radius + 1)) * o.texture_std *
                    o.texture_std,
                source_low, cv::CMP_LT);
    std::vector<float> vertical(w * stride), left(w * stride), right(w * stride), current(w * stride);
    for (int y0 = 0; y0 < h; y0 += o.tile_rows) {
        int rows = std::min(o.tile_rows, h - y0), a = std::max(0, y0 - radius),
            b = std::min(h, y0 + rows + radius);
        std::vector<float> costs(size_t(rows) * w * d, bad);
        // Rejection hypotheses have their own storage and never enter candidate ledgers.
        std::vector<float> competitor_costs(size_t(rows) * w * nc, bad);
        // Evaluated tests are separate from failures: an unavailable NCC is not a failed NCC.
        const bool retain_failures = diagnostics || experiment.defer_texture;
        std::vector<std::uint32_t> failures(retain_failures ? size_t(rows) * w * d : 0),
            evaluated(diagnostics ? failures.size() : 0);
        std::vector<unsigned char> feasible(size_t(rows) * w * d, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int k = 0; k < stride; ++k) {
            const bool competitor = k >= d;
            const double rho = competitor ? experiment.rejection_hypotheses[k-d].inverse_range
                                          : 1 / candidates[k].value;
            const double range = !competitor ? candidates[k].value : rho > 0 ? 1 / rho : 1; // infinity uses directional projection below
            cv::Mat total, projection_bad, sample_bad;
            const bool direct = scalar || experiment.window != WindowModel::Sphere;
            if (!direct) {
                cv::Mat sums(b - a, w, CV_64FC(6), cv::Scalar::all(0));
                if (diagnostics) {
                    projection_bad = cv::Mat::zeros(b - a, w, CV_64F);
                    sample_bad = projection_bad.clone();
                }
                for (int y = a; y < b; ++y)
                    for (int x = 0; x < w; ++x) {
                        if (!rays.mask.at<unsigned char>(y, x))
                            continue;
                        Eigen::Vector2d uv;
                        double v;
                        if (!(competitor ? project_hypothesis(dc, rotated[y*w+x], t.translation(), rho, uv)
                                         : dc.project(rotated[y*w+x]*range+t.translation(),uv))) {
                            if (diagnostics)
                                projection_bad.at<double>(y - a, x) = 1;
                            continue;
                        }
                        if (!(experiment.cubic_samples
                                  ? sample_cubic(dst, target_rays.mask, uv.x(), uv.y(), v)
                                  : sample(dst, target_rays.mask, uv.x(), uv.y(), v))) {
                            if (diagnostics)
                                sample_bad.at<double>(y - a, x) = 1;
                            continue;
                        }
                        double u = src.at<unsigned char>(y, x);
                        sums.at<cv::Vec<double, 6>>(y - a, x) = {u, u * u, v, v * v, u * v, 1};
                    }
                cv::boxFilter(sums, total, -1, {side, side}, {-1, -1}, false, cv::BORDER_CONSTANT);
                if (diagnostics) {
                    cv::boxFilter(projection_bad, projection_bad, -1, {side, side}, {-1, -1}, false,
                                  cv::BORDER_CONSTANT);
                    cv::boxFilter(sample_bad, sample_bad, -1, {side, side}, {-1, -1}, false,
                                  cv::BORDER_CONSTANT);
                }
            }
            for (int y = y0; y < y0 + rows; ++y)
                for (int x = 0; x < w; ++x) {
                    size_t pos = (size_t(y - y0) * w + x) * d + k;
                    float &cost = competitor ? competitor_costs[(size_t(y-y0)*w+x)*nc+k-d] : costs[pos];
                    std::uint32_t f = 0, e = bit(Reject::SourceWindow);
                    bool full = complete.at<unsigned char>(y, x) != 0;
                    if (!full)
                        f |= bit(Reject::SourceWindow);
                    bool angle = false;
                    if (rays.mask.at<unsigned char>(y, x) &&
                        (diagnostics || experiment.geometry_before_cost ||
                         experiment.guard_local_boundary)) {
                        e |= bit(Reject::Triangulation);
                        angle = adequate_angle(rotated[y * w + x],
                                               rotated[y * w + x] * range + t.translation(), o);
                        if (!angle)
                            f |= bit(Reject::Triangulation);
                    }
                    bool geometry_ok = full;
                    double sa = 0, saa = 0, sb = 0, sbb = 0, sab = 0;
                    if (full) {
                        e |= bit(Reject::LeftTexture);
                        if (source_low.at<unsigned char>(y, x))
                            f |= bit(Reject::LeftTexture);
                        e |= bit(Reject::TargetProjection) | bit(Reject::TargetSample);
                        if (direct) {
                            Eigen::Vector3d normal = rays.r[y * w + x];
                            if (experiment.window == WindowModel::OraclePlane) {
                                auto n = experiment.normal_left.at<cv::Vec3f>(y, x);
                                normal = Eigen::Vector3d(n[0], n[1], n[2]);
                            }
                            for (int dy = -radius; dy <= radius; ++dy)
                                for (int dx = -radius; dx <= radius; ++dx) {
                                    int yy = y + dy, xx = x + dx;
                                    double support_range = range;
                                    if (experiment.window != WindowModel::Sphere) {
                                        double numerator = normal.dot(rays.r[y * w + x]) * range,
                                               denominator = normal.dot(rays.r[yy * w + xx]);
                                        if (!normal.allFinite() || std::abs(denominator) < 1e-10 ||
                                            !std::isfinite(numerator / denominator) ||
                                            numerator / denominator <= 0) {
                                            f |= bit(Reject::PlaneDegenerate);
                                            geometry_ok = false;
                                            continue;
                                        }
                                        support_range = numerator / denominator;
                                    }
                                    Eigen::Vector2d uv;
                                    double v;
                                    if (!(competitor ? project_hypothesis(dc, rotated[yy*w+xx], t.translation(), rho, uv)
                                                      : dc.project(rotated[yy*w+xx]*support_range+t.translation(), uv))) {
                                        f |= bit(Reject::TargetProjection);
                                        geometry_ok = false;
                                        continue;
                                    }
                                    if (!(experiment.cubic_samples
                                              ? sample_cubic(dst, target_rays.mask, uv.x(), uv.y(),
                                                             v)
                                              : sample(dst, target_rays.mask, uv.x(), uv.y(), v))) {
                                        f |= bit(Reject::TargetSample);
                                        geometry_ok = false;
                                        continue;
                                    }
                                    double u = src.at<unsigned char>(yy, xx);
                                    sa += u;
                                    saa += u * u;
                                    sb += v;
                                    sbb += v * v;
                                    sab += u * v;
                                }
                        } else {
                            auto sum = total.at<cv::Vec<double, 6>>(y - a, x);
                            geometry_ok = sum[5] == patch_count;
                            sa = sum[0];
                            saa = sum[1];
                            sb = sum[2];
                            sbb = sum[3];
                            sab = sum[4];
                            if (diagnostics) {
                                if (projection_bad.at<double>(y - a, x) > 0)
                                    f |= bit(Reject::TargetProjection);
                                if (sample_bad.at<double>(y - a, x) > 0)
                                    f |= bit(Reject::TargetSample);
                            }
                        }
                        if (geometry_ok) {
                            e |= bit(Reject::LeftTexture) | bit(Reject::RightTexture);
                            f |= texture_flags(sa, saa, sb, sbb, o);
                            if (!(f & (bit(Reject::LeftTexture) | bit(Reject::RightTexture))) ||
                                !experiment.filter_texture || experiment.defer_texture) {
                                e |= bit(Reject::Ncc);
                                Options photometric = o;
                                if (!experiment.filter_texture || experiment.defer_texture)
                                    photometric.texture_std = 1e-6;
                                cost = ncc(sa, saa, sb, sbb, sab, photometric);
                                if (cost > o.max_cost)
                                    f |= bit(Reject::Ncc);
                            }
                        }
                    }
                    if (competitor) continue;
                    feasible[pos] = geometry_ok && angle;
                    if (experiment.geometry_before_cost && !angle)
                        costs[pos] = bad;
                    if (retain_failures)
                        failures[pos] = f;
                    if (diagnostics)
                        evaluated[pos] = e;
                }
        }
        for (int y = y0; y < y0 + rows; ++y) {
            const float *c = costs.data() + size_t(y - y0) * w * d;
            std::vector<float> packed(size_t(w)*stride, bad);
            for (int x=0; x<w; ++x) {
                std::copy_n(c+x*d, d, packed.data()+x*stride);
                if (nc) std::copy_n(competitor_costs.data()+(size_t(y-y0)*w+x)*nc,
                                    nc, packed.data()+x*stride+d);
            }
            int path_size=experiment.competition==CompetitionStage::Aggregated ? stride : d;
            for (int x=0; x<w; ++x)
                for (int j=d; j<stride; ++j)
                    left[x*stride+j]=right[x*stride+j]=current[x*stride+j]=packed[x*stride+j];
            for (int x=0; x<w; ++x)
                path(packed.data()+x*stride, x ? left.data()+(x-1)*stride : nullptr,
                     left.data()+x*stride, path_size, o, d);
            for (int x=w-1; x>=0; --x)
                path(packed.data()+x*stride, x+1<w ? right.data()+(x+1)*stride : nullptr,
                     right.data()+x*stride, path_size, o, d);
            for (int x=0; x<w; ++x)
                path(packed.data()+x*stride, y ? vertical.data()+x*stride : nullptr,
                     current.data()+x*stride, path_size, o, d);
            vertical.swap(current);
            for (int x = 0; x < w; ++x) {
                const size_t start = (size_t(y - y0) * w + x) * d;
                int raw = int(std::min_element(c + x * d, c + (x + 1) * d) - (c + x * d));
                auto score = [&](int k) {
                    return experiment.aggregate
                               ? left[x * stride + k] + right[x * stride + k] + vertical[x * stride + k]
                               : 3 * c[x * d + k];
                };
                int winner = 0;
                float best = bad * 10;
                for (int k = 0; k < d; ++k)
                    if (score(k) < best) {
                        best = score(k);
                        winner = k;
                    }
                float second = bad * 10;
                for (int k = 0; k < d; ++k)
                    if (std::abs(k - winner) > 1)
                        second = std::min(second, score(k));
                double margin = (second - best) / 3;
                int first = -1, last = -1;
                for (int k = 0; k < d; ++k)
                    if (feasible[start + k]) {
                        if (first < 0)
                            first = k;
                        last = k;
                    }
                bool no_candidate = c[x * d + winner] >= bad;
                std::uint32_t f = retain_failures ? failures[start + winner] : 0,
                              e = diagnostics ? evaluated[start + winner] : 0;
                if (!complete.at<unsigned char>(y, x))
                    f |= bit(Reject::SourceWindow);
                if (no_candidate) {
                    if (diagnostics) {
                        f = ~std::uint32_t(0);
                        e = ~std::uint32_t(0);
                        for (int k = 0; k < d; ++k) {
                            f &= failures[start + k];
                            e &= evaluated[start + k];
                        }
                    } else
                        f = 0;
                    f |= bit(Reject::NoCandidate);
                    e |= bit(Reject::NoCandidate);
                    if (!complete.at<unsigned char>(y, x))
                        f |= bit(Reject::SourceWindow);
                }
                if (!no_candidate) {
                    e |= bit(Reject::GlobalBoundary) | bit(Reject::LocalBoundary) |
                         bit(Reject::Uniqueness) | bit(Reject::Ncc) | bit(Reject::Triangulation);
                    if (winner == 0 || winner == d - 1)
                        f |= bit(Reject::GlobalBoundary);
                    if (winner == first || winner == last)
                        f |= bit(Reject::LocalBoundary);
                    if (c[x * d + winner] > o.max_cost)
                        f |= bit(Reject::Ncc);
                    if (margin < o.uniqueness)
                        f |= bit(Reject::Uniqueness);
                    if (!adequate_angle(
                            rotated[y * w + x],
                            rotated[y * w + x] * candidates[winner].value + t.translation(), o))
                        f |= bit(Reject::Triangulation);
                }
                if (nc && !no_candidate) {
                    float raw_comp = bad, agg_comp = bad*10;
                    int ri=-1, ai=-1;
                    for (int j=0; j<nc; ++j) {
                        float value = packed[x*stride+d+j];
                        if (value < raw_comp) { raw_comp=value; ri=j; }
                        float agg = left[x*stride+d+j]+right[x*stride+d+j]+vertical[x*stride+d+j];
                        if (value < bad && agg < agg_comp) { agg_comp=agg; ai=j; }
                    }
                    float output_agg = bad*10;
                    for (int k=0; k<d; ++k)
                        output_agg=std::min(output_agg, left[x*stride+k]+right[x*stride+k]+vertical[x*stride+k]);
                    float rm=raw_comp-c[x*d+raw], am=(agg_comp-output_agg)/3;
                    e |= bit(Reject::RangeCompetition);
                    // Unresolved ties remain unknown; no reassignment to a feasible output label.
                    if ((experiment.competition == CompetitionStage::Raw && ri>=0 && rm<=o.uniqueness) ||
                        (experiment.competition == CompetitionStage::Aggregated && ai>=0 && am<=o.uniqueness))
                        f |= bit(Reject::RangeCompetition);
                    if (diagnostics) {
                        if (ri>=0) diagnostics->competition_raw_margin.at<float>(y,x)=rm;
                        if (ai>=0) diagnostics->competition_aggregate_margin.at<float>(y,x)=am;
                        diagnostics->competition_raw_index.at<short>(y,x)=ri;
                        diagnostics->competition_aggregate_index.at<short>(y,x)=ai;
                    }
                }
                Reject rejection = Reject::Accepted;
                if (f & bit(Reject::SourceWindow))
                    rejection = Reject::SourceWindow;
                else if (no_candidate) {
                    rejection = Reject::NoCandidate;
                    if (diagnostics) {
                        // Name a common upstream failure only when it affected every label.
                        for (Reject r :
                             {Reject::TargetProjection, Reject::TargetSample, Reject::LeftTexture,
                              Reject::RightTexture, Reject::PlaneDegenerate}) {
                            bool all = true;
                            for (int k = 0; k < d; ++k)
                                all &= (failures[start + k] & bit(r)) != 0;
                            if (all) {
                                rejection = r;
                                break;
                            }
                        }
                    }
                } else if (f & bit(Reject::GlobalBoundary))
                    rejection = Reject::GlobalBoundary;
                else if (experiment.guard_local_boundary && (f & bit(Reject::LocalBoundary)))
                    rejection = Reject::LocalBoundary;
                else if (experiment.filter_texture && experiment.defer_texture &&
                         (f & bit(Reject::LeftTexture)))
                    rejection = Reject::LeftTexture;
                else if (experiment.filter_texture && experiment.defer_texture &&
                         (f & bit(Reject::RightTexture)))
                    rejection = Reject::RightTexture;
                else if (experiment.filter_cost && (f & bit(Reject::Ncc)))
                    rejection = Reject::Ncc;
                else if (experiment.filter_uniqueness && (f & bit(Reject::Uniqueness)))
                    rejection = Reject::Uniqueness;
                else if (f & bit(Reject::Triangulation))
                    rejection = Reject::Triangulation;
                else if (f & bit(Reject::RangeCompetition))
                    rejection = Reject::RangeCompetition;
                if (diagnostics) {
                    diagnostics->first_reject.at<unsigned char>(y, x) = int(rejection);
                    diagnostics->flags.at<int>(y, x) = int(f);
                    diagnostics->evaluated.at<int>(y, x) = int(e);
                    diagnostics->raw_winner.at<short>(y, x) = c[x * d + raw] < bad ? raw : -1;
                    diagnostics->winner.at<short>(y, x) = no_candidate ? -1 : winner;
                    if (!no_candidate) {
                        diagnostics->selected_cost.at<float>(y, x) = c[x * d + winner];
                        diagnostics->margin.at<float>(y, x) = margin;
                    }
                    auto *counts = diagnostics->candidate_counts.ptr<int>(y) + x * reason_count;
                    for (int k = 0; k < d; ++k) {
                        auto flags = failures[start + k];
                        int first_reason = int(first_flag(flags));
                        ++diagnostics->candidate_first_totals[first_reason];
                        if (!flags) {
                            ++counts[0];
                            ++diagnostics->candidate_totals[0];
                        }
                        for (int r = 1; r < reason_count; ++r)
                            if (flags & bit(Reject(r))) {
                                ++counts[r];
                                ++diagnostics->candidate_totals[r];
                            }
                    }
                    for (auto &p : diagnostics->probes)
                        if (p.x == x && p.y == y)
                            for (int k = 0; k < d; ++k) {
                                p.cost[k] = c[x * d + k];
                                p.left[k] = left[x * stride + k];
                                p.right[k] = right[x * stride + k];
                                p.vertical[k] = vertical[x * stride + k];
                            }
                }
                if (diagnostics)
                    for (auto &p : diagnostics->probes)
                        if (p.x==x && p.y==y)
                            for (int j=0; j<nc; ++j) {
                                p.competitor_cost[j]=packed[x*stride+d+j];
                                p.competitor_left[j]=left[x*stride+d+j];
                                p.competitor_right[j]=right[x*stride+d+j];
                                p.competitor_vertical[j]=vertical[x*stride+d+j];
                            }
                if (rejection != Reject::Accepted)
                    continue;
                out.valid.at<unsigned char>(y, x) = 255;
                out.meters.at<float>(y, x) = float(candidates[winner].value);
                out.confidence.at<float>(y, x) =
                    float(std::clamp(margin / (o.p2 + o.uniqueness), 0., 1.));
            }
        }
    }
    out.pre_lr = out.valid.clone();
    if (diagnostics)
        diagnostics->oneway_range = out.meters.clone();
    return out;
}
void check_consistency(RangeImage &a, const RangeImage &b, const Camera &ac, const Camera &bc,
                       const Eigen::Isometry3d &t, const Options &o, double sx, double sy,
                       LrSampling sampling, Diagnostics *diagnostics) {
    if (sx <= 0 || sy <= 0 || !std::isfinite(sx) || !std::isfinite(sy))
        throw std::invalid_argument("Invalid LR scale");
    for (int y = 0; y < ac.height; ++y)
        for (int x = 0; x < ac.width; ++x) {
            if (!a.pre_lr.at<unsigned char>(y, x))
                continue;
            Eigen::Vector3d ray;
            ac.unproject(x, y, ray);
            Eigen::Vector3d p = t * (ray * a.meters.at<float>(y, x));
            Eigen::Vector2d uv;
            bool ok = bc.project(p, uv);
            double le = std::numeric_limits<double>::quiet_NaN(), re = le;
            Eigen::Vector3d other;
            Eigen::Vector2d observed_uv;
            Reject consistency_failure = Reject::OtherUnreliable;
            if (ok) {
                bool interpolated = false;
                if (sampling != LrSampling::Nearest && uv.x() < bc.width - 1 &&
                    uv.y() < bc.height - 1) {
                    int xx = int(uv.x()), yy = int(uv.y());
                    double inv[4];
                    bool continuous = true;
                    for (int j = 0; j < 4; ++j) {
                        int px = xx + (j % 2), py = yy + (j / 2);
                        continuous &= b.pre_lr.at<unsigned char>(py, px) != 0;
                        float range = b.meters.at<float>(py, px);
                        continuous &= std::isfinite(range) && range > 0;
                        inv[j] = 1. / range;
                    }
                    double delta = (1 / o.min_range - 1 / o.max_range) / (o.labels - 1);
                    if (continuous) {
                        if (diagnostics)
                            diagnostics->evaluated.at<int>(y, x) |= bit(Reject::Discontinuity);
                        if (*std::max_element(inv, inv + 4) - *std::min_element(inv, inv + 4) >
                            2 * delta)
                            consistency_failure = Reject::Discontinuity;
                    }
                    continuous &=
                        *std::max_element(inv, inv + 4) - *std::min_element(inv, inv + 4) <=
                        2 * delta;
                    if (continuous) {
                        double u = uv.x() - xx, v = uv.y() - yy,
                               range = 1 / ((1 - v) * ((1 - u) * inv[0] + u * inv[1]) +
                                            v * ((1 - u) * inv[2] + u * inv[3]));
                        Eigen::Vector3d br;
                        bc.unproject(uv.x(), uv.y(), br);
                        other = br * range;
                        observed_uv = uv;
                        interpolated = true;
                    }
                }
                if (!interpolated && sampling == LrSampling::StrictSurface) {
                    ok = false;
                    if (diagnostics)
                        diagnostics->flags.at<int>(y, x) |= bit(consistency_failure);
                }
                if (!interpolated && ok) {
                    int xx = int(std::lround(uv.x())), yy = int(std::lround(uv.y()));
                    ok = xx >= 0 && xx < bc.width && yy >= 0 && yy < bc.height &&
                         b.pre_lr.at<unsigned char>(yy, xx);
                    if (ok) {
                        Eigen::Vector3d br;
                        bc.unproject(xx, yy, br);
                        other = br * b.meters.at<float>(yy, xx);
                        observed_uv = Eigen::Vector2d(xx, yy);
                    }
                }
                if (ok) {
                    Eigen::Vector3d q = t.inverse() * other;
                    Eigen::Vector2d back, forward;
                    ok = ac.project(q, back) && bc.project(t * (ray * q.norm()), forward);
                    if (ok) {
                        le = std::hypot((back.x() - x) / sx, (back.y() - y) / sy);
                        re = std::hypot((forward.x() - observed_uv.x()) / sx,
                                        (forward.y() - observed_uv.y()) / sy);
                    }
                }
            }
            if (ok)
                a.lr_error.at<float>(y, x) = float(std::max(le, re));
            if (diagnostics) {
                diagnostics->left_error.at<float>(y, x) = le;
                diagnostics->right_error.at<float>(y, x) = re;
                auto &flags = diagnostics->flags.at<int>(y, x);
                auto &evaluated = diagnostics->evaluated.at<int>(y, x);
                evaluated |= bit(Reject::OtherUnreliable);
                if (!ok)
                    flags |= bit(consistency_failure);
                if (ok) {
                    evaluated |= bit(Reject::LeftReprojection) | bit(Reject::RightReprojection);
                    if (le > o.lr_original_px)
                        flags |= bit(Reject::LeftReprojection);
                    if (re > o.lr_original_px)
                        flags |= bit(Reject::RightReprojection);
                }
                diagnostics->first_reject.at<unsigned char>(y, x) =
                    int(!ok                     ? consistency_failure
                        : le > o.lr_original_px ? Reject::LeftReprojection
                        : re > o.lr_original_px ? Reject::RightReprojection
                                                : Reject::Accepted);
            }
            if (!ok || le > o.lr_original_px || re > o.lr_original_px) {
                a.valid.at<unsigned char>(y, x) = 0;
                a.confidence.at<float>(y, x) = 0;
            }
        }
}
StereoResult compute(const cv::Mat &l, const cv::Mat &r, const cv::Mat &lm, const cv::Mat &rm,
                     const Camera &lc, const Camera &rc, const Eigen::Isometry3d &t,
                     const Options &o, double sx, double sy, bool scalar,
                     const Experiment &experiment, StereoDiagnostics *diagnostics) {
    if (!std::isfinite(sx) || !std::isfinite(sy) || sx <= 0 || sy <= 0)
        throw std::invalid_argument("Invalid original image scale");
    StereoResult out;
    Experiment reverse = experiment;
    reverse.normal_left = experiment.normal_right;
    reverse.normal_right = experiment.normal_left;
    out.left = one_way(l, r, lm, rm, lc, rc, t, o, scalar, experiment,
                       diagnostics ? &diagnostics->left : nullptr);
    out.right = one_way(r, l, rm, lm, rc, lc, t.inverse(), o, scalar, reverse,
                        diagnostics ? &diagnostics->right : nullptr);
    check_consistency(out.left, out.right, lc, rc, t, o, sx, sy, experiment.lr_sampling,
                      diagnostics ? &diagnostics->left : nullptr);
    check_consistency(out.right, out.left, rc, lc, t.inverse(), o, sx, sy, experiment.lr_sampling,
                      diagnostics ? &diagnostics->right : nullptr);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    out.points_c0 = cv::Mat(l.size(), CV_32FC3, cv::Scalar::all(nan));
    for (int y = 0; y < l.rows; ++y)
        for (int x = 0; x < l.cols; ++x) {
            if (out.left.valid.at<unsigned char>(y, x)) {
                Eigen::Vector3d ray;
                lc.unproject(x, y, ray);
                Eigen::Vector3d p = ray * out.left.meters.at<float>(y, x);
                out.points_c0.at<cv::Vec3f>(y, x) = {float(p.x()), float(p.y()), float(p.z())};
            } else
                out.left.meters.at<float>(y, x) = nan;
        }
    out.right.meters.setTo(nan, out.right.valid == 0);
    return out;
}
}
