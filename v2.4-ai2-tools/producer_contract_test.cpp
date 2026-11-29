#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "ace_unav/sensor/stereo_depth_adapter.hpp"
#include "calibration.hpp"
#include "uav_nav/framework/application/uav_application.hpp"

namespace {

using Steady = std::chrono::steady_clock;

void require_true(bool cond, const std::string &msg) {
    if (!cond) {
        throw std::runtime_error("CONTRACT_TEST_FAIL: " + msg);
    }
}

ace_unav::sensor::ImmutableImage make_synthetic_image(int w, int h, uint8_t seed) {
    cv::Mat mat(h, w, CV_8UC1);
    for (int y = 0; y < h; ++y) {
        auto *row = mat.ptr<uint8_t>(y);
        for (int x = 0; x < w; ++x) {
            row[x] = static_cast<uint8_t>((x * 7 + y * 13 + seed * 31) & 0xFF);
        }
    }
    ace_unav::sensor::ImmutableImage out;
    out.width = static_cast<uint32_t>(w);
    out.height = static_cast<uint32_t>(h);
    out.row_stride = static_cast<size_t>(w);
    out.pixels = std::make_shared<const std::vector<uint8_t>>(mat.data, mat.data + mat.total());
    return out;
}

ace_unav::sensor::StereoImagePair make_pair(const unav_vio::data::CalibrationSnapshot &calib,
                                            const ace_unav::sensor::ImmutableImage &img0,
                                            const ace_unav::sensor::ImmutableImage &img1,
                                            uint64_t seq, uav_nav::TimePoint exp0,
                                            uav_nav::TimePoint exp1) {
    ace_unav::sensor::StereoImagePair p;
    p.frame_sequence = seq;
    p.camera0_image_sequence = seq;
    p.camera1_image_sequence = seq;
    p.camera0_exposure_time = exp0;
    p.camera1_exposure_time = exp1;
    p.calibration_version = calib.version;
    p.camera0 = img0;
    p.camera1 = img1;
    return p;
}

bool drain_scheduler_task(uav_nav::framework::UavApplication &app, uav_nav::TaskId task_id,
                          std::chrono::milliseconds timeout) {
    const auto deadline = Steady::now() + timeout;
    while (Steady::now() < deadline) {
        const auto st = app.stats(task_id);
        if (st.has_value() && !st->queued && !st->running) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto st = app.stats(task_id);
    return st.has_value() && !st->queued && !st->running;
}

// Scenario 1: Deterministic single-pending replacement & exact per-frame attribution.
// Hold frame 1 inside consumer on the single Background worker thread while the producer
// independently submits frames 2, 3, 4, 5 without waiting for output.
// Frame 2 enters pending; 3 overwrites 2; 4 overwrites 3; 5 overwrites 4.
// Once frame 1 finishes, only frame 5 runs and produces.
void test_deterministic_single_pending_replacement() {
    cv::setNumThreads(1);
    const double scale = 0.25; // 204x152 fast deterministic CPU test
    const auto calib = calibration(scale);
    const auto img0 = make_synthetic_image(calib.camera0.image_width, calib.camera0.image_height, 1);
    const auto img1 = make_synthetic_image(calib.camera1.image_width, calib.camera1.image_height, 2);

    uav_nav::framework::UavApplication app{};
    std::promise<void> frame1_in_consumer;
    std::promise<void> release_frame1;
    auto frame1_entered_fut = frame1_in_consumer.get_future();
    auto release_frame1_fut = release_frame1.get_future();

    std::vector<uint64_t> produced_seqs;
    auto trigger = [&app](uav_nav::TaskId id) { return app.trigger(id); };
    auto consumer = [&](ace_unav::navigation::DepthFrame f) {
        produced_seqs.push_back(f.frame_sequence);
        if (f.frame_sequence == 1) {
            frame1_in_consumer.set_value();
            release_frame1_fut.wait();
        }
        return true;
    };

    ace_unav::sensor::StereoDepthAdapterConfig cfg;
    cfg.backend = ace_unav::sensor::StereoDepthBackend::CustomSgbm;
    cfg.custom_kernel = 0; // Scalar CPU
    cfg.custom_paths = 3;
    cfg.number_of_disparities = 32;
    cfg.block_size = 3;
    cfg.speckle_window_size = 10;
    cfg.speckle_range = 1;
    cfg.sample_step = 4;

    auto &adapter = app.add<ace_unav::sensor::StereoDepthAdapter>(
        ace_unav::navigation::kModuleStereoDepthAdapter, app.clock(), calib, cfg, trigger, consumer);
    require_true(app.start(), "Scenario 1 app.start()");

    struct InputTrack {
        uint64_t seq{};
        bool accepted{};
        bool overwrote_prev{};
        bool overwritten_by_later{false};
    };
    std::vector<InputTrack> tracks;
    std::optional<size_t> pending_idx;

    auto submit_one = [&](uint64_t seq) {
        const auto exp = app.clock().now();
        const uint64_t prev_ow = adapter.stats().overwritten_pairs;
        const auto res = adapter.submit(make_pair(calib, img0, img1, seq, exp, exp));
        const uint64_t after_ow = adapter.stats().overwritten_pairs;
        const bool ow_delta = (after_ow > prev_ow);
        require_true(after_ow - prev_ow <= 1, "overwritten_pairs delta must be 0 or 1");
        if (res.accepted()) {
            if (ow_delta) {
                require_true(pending_idx.has_value(), "ow_delta=1 requires prior pending frame");
                tracks[*pending_idx].overwritten_by_later = true;
            }
            pending_idx = tracks.size();
        }
        tracks.push_back({seq, res.accepted(), ow_delta, false});
    };

    // Submit frame 1 and wait deterministically until worker is inside frame 1's callback.
    submit_one(1);
    require_true(frame1_entered_fut.wait_for(std::chrono::seconds(10)) == std::future_status::ready,
                 "Frame 1 must enter consumer");

    // Now worker is busy in frame 1. Submit frames 2, 3, 4, 5 independently without waiting!
    submit_one(2); // Enters empty pending_ -> ow_delta == false
    submit_one(3); // Overwrites 2 -> ow_delta == true
    submit_one(4); // Overwrites 3 -> ow_delta == true
    submit_one(5); // Overwrites 4 -> ow_delta == true

    // Release frame 1 and drain only existing scheduled tasks.
    release_frame1.set_value();
    require_true(drain_scheduler_task(app, ace_unav::sensor::StereoDepthAdapter::kTaskId,
                                      std::chrono::seconds(15)),
                 "Scenario 1 drain");
    app.stop();

    const auto st = adapter.stats();
    require_true(st.submitted_pairs == 5, "submitted == 5");
    require_true(st.accepted_pairs == 5, "accepted == 5");
    require_true(st.rejected_pairs == 0, "rejected == 0");
    require_true(st.overwritten_pairs == 3, "overwritten == 3");
    require_true(st.produced_frames == 2, "produced == 2");
    require_true(st.processing_failures == 0 && st.output_failures == 0, "zero failures");
    require_true((produced_seqs == std::vector<uint64_t>{1, 5}), "produced_seqs must be {1, 5}");

    // Verify exact per-frame overwritten attribution: frames 2, 3, 4 overwritten; 1, 5 not.
    const std::vector<bool> expected_ow{false, true, true, true, false};
    for (size_t i = 0; i < 5; ++i) {
        require_true(tracks[i].overwritten_by_later == expected_ow[i],
                     "per-frame overwritten attribution mismatch at index " + std::to_string(i));
    }
    // Conservation check: accepted == overwritten + failed + produced + unfinished(0)
    require_true(st.accepted_pairs ==
                     st.overwritten_pairs + st.processing_failures + st.produced_frames,
                 "Scenario 1 conservation");
    std::cout << "PASS Scenario 1: deterministic single-pending replacement {2,3,4} overwritten, {1,5} produced\n";
}

// Scenario 2: Submit rejections, consumer rejections, and warmup/measured supply-stage boundary.
void test_rejections_and_warmup_boundary() {
    cv::setNumThreads(1);
    const double scale = 0.25;
    const auto calib = calibration(scale);
    const auto img0 = make_synthetic_image(calib.camera0.image_width, calib.camera0.image_height, 3);
    const auto img1 = make_synthetic_image(calib.camera1.image_width, calib.camera1.image_height, 4);

    uav_nav::framework::UavApplication app{};
    std::promise<void> seq3_in_consumer;
    std::promise<void> release_seq3;
    auto seq3_entered = seq3_in_consumer.get_future();
    auto seq3_go = release_seq3.get_future();

    struct OutRec {
        uint64_t seq{};
        bool accepted_by_consumer{};
    };
    std::vector<OutRec> outputs;

    auto trigger = [&app](uav_nav::TaskId id) { return app.trigger(id); };
    auto consumer = [&](ace_unav::navigation::DepthFrame f) {
        if (f.frame_sequence == 3) {
            seq3_in_consumer.set_value();
            seq3_go.wait();
        }
        // Reject sequence 6 at consumer to verify output_failures accounting.
        const bool ok = (f.frame_sequence != 6);
        outputs.push_back({f.frame_sequence, ok});
        return ok;
    };

    ace_unav::sensor::StereoDepthAdapterConfig cfg;
    cfg.backend = ace_unav::sensor::StereoDepthBackend::CustomSgbm;
    cfg.custom_kernel = 0;
    cfg.custom_paths = 3;
    cfg.number_of_disparities = 32;
    cfg.block_size = 3;
    cfg.speckle_window_size = 10;
    cfg.speckle_range = 1;
    cfg.sample_step = 4;

    auto &adapter = app.add<ace_unav::sensor::StereoDepthAdapter>(
        ace_unav::navigation::kModuleStereoDepthAdapter, app.clock(), calib, cfg, trigger, consumer);
    require_true(app.start(), "Scenario 2 app.start()");

    // Warmup supplies: seq 1, 2 (bad unsynchronized -> rejected!), 3 (last warmup, held into measured window!)
    // Measured supplies: seq 4 (enters pending), seq 5 (overwrites 4!), seq 5 duplicate (regression -> rejected!), seq 6 (produced, consumer rejects!)
    struct SupplyRec {
        uint64_t seq;
        bool is_measured;
        bool accepted;
        bool overwritten_by_later{false};
    };
    std::vector<SupplyRec> supplies;
    std::optional<size_t> pending_idx;

    auto do_submit = [&](ace_unav::sensor::StereoImagePair pair, bool is_measured) {
        const uint64_t seq = pair.frame_sequence;
        const uint64_t prev_ow = adapter.stats().overwritten_pairs;
        const auto res = adapter.submit(std::move(pair));
        const uint64_t after_ow = adapter.stats().overwritten_pairs;
        if (res.accepted()) {
            if (after_ow > prev_ow) {
                require_true(pending_idx.has_value(), "Scenario 2 ow_delta requires pending");
                supplies[*pending_idx].overwritten_by_later = true;
            }
            pending_idx = supplies.size();
        }
        supplies.push_back({seq, is_measured, res.accepted(), false});
        return res;
    };

    // 1. Warmup seq=1 (valid, drain so seq=3 starts cleanly later)
    {
        const auto exp = app.clock().now();
        auto r1 = do_submit(make_pair(calib, img0, img1, 1, exp, exp), false);
        require_true(r1.accepted(), "seq 1 accepted");
        require_true(drain_scheduler_task(app, ace_unav::sensor::StereoDepthAdapter::kTaskId,
                                          std::chrono::seconds(10)),
                     "drain seq 1");
    }
    // 2. Warmup seq=2 (NotSynchronized -> submit rejected!)
    {
        const auto exp = app.clock().now();
        auto r2 = do_submit(
            make_pair(calib, img0, img1, 2, exp,
                      uav_nav::TimePoint::from_nanoseconds(exp.ns - 1000)),
            false);
        require_true(!r2.accepted() &&
                         r2.status == ace_unav::sensor::StereoDepthSubmitStatus::NotSynchronized,
                     "seq 2 rejected NotSynchronized");
    }
    // 3. Warmup seq=3 (valid, held in consumer while measured supplies arrive!)
    {
        const auto exp = app.clock().now();
        auto r3 = do_submit(make_pair(calib, img0, img1, 3, exp, exp), false);
        require_true(r3.accepted(), "seq 3 accepted");
        require_true(seq3_entered.wait_for(std::chrono::seconds(10)) == std::future_status::ready,
                     "seq 3 entered consumer");
    }
    // 4. Measured seq=4 (accepted into pending while warmup seq=3 is still finishing!)
    {
        const auto exp = app.clock().now();
        auto r4 = do_submit(make_pair(calib, img0, img1, 4, exp, exp), true);
        require_true(r4.accepted(), "seq 4 accepted");
    }
    // 5. Measured seq=5 (overwrites measured seq=4 in pending!)
    {
        const auto exp = app.clock().now();
        auto r5 = do_submit(make_pair(calib, img0, img1, 5, exp, exp), true);
        require_true(r5.accepted(), "seq 5 accepted");
    }
    // 6. Measured duplicate seq=5 (SequenceRegression -> submit rejected, must NOT overwrite pending seq=5!)
    {
        const auto exp = app.clock().now();
        auto r5_dup = do_submit(make_pair(calib, img0, img1, 5, exp, exp), true);
        require_true(!r5_dup.accepted() &&
                         r5_dup.status ==
                             ace_unav::sensor::StereoDepthSubmitStatus::SequenceRegression,
                     "duplicate seq 5 rejected SequenceRegression");
    }

    // Release warmup seq=3; scheduler drains pending seq=5!
    release_seq3.set_value();
    require_true(drain_scheduler_task(app, ace_unav::sensor::StereoDepthAdapter::kTaskId,
                                      std::chrono::seconds(10)),
                 "drain seq 3 and seq 5");

    // 7. Measured seq=6 (accepted, produced, rejected by consumer -> output_failures == 1!)
    {
        const auto exp = app.clock().now();
        auto r6 = do_submit(make_pair(calib, img0, img1, 6, exp, exp), true);
        require_true(r6.accepted(), "seq 6 accepted");
    }
    require_true(drain_scheduler_task(app, ace_unav::sensor::StereoDepthAdapter::kTaskId,
                                      std::chrono::seconds(10)),
                 "drain seq 6");
    app.stop();

    const auto st = adapter.stats();
    require_true(st.submitted_pairs == 7, "submitted == 7");
    require_true(st.rejected_pairs == 2, "rejected == 2");
    require_true(st.accepted_pairs == 5, "accepted == 5");
    require_true(st.overwritten_pairs == 1, "overwritten == 1 (seq 4)");
    require_true(st.produced_frames == 4, "produced == 4 (seqs 1, 3, 5, 6)");
    require_true(st.output_failures == 1, "output_failures == 1 (seq 6)");
    require_true(st.processing_failures == 0, "processing_failures == 0");

    // Verify supply-stage warmup vs measured classification:
    // Warmup sequences <= 3: supplied=3, rejected=1(seq2), accepted=2(seq1,seq3), overwritten=0, produced=2(seq1,seq3)
    // Measured sequences >= 4: supplied=4, rejected=1(dup5), accepted=3(seq4,seq5,seq6), overwritten=1(seq4), produced=2(seq5,seq6), consumer_rejected=1(seq6)
    uint64_t meas_supplied = 0, meas_rejected = 0, meas_accepted = 0, meas_overwritten = 0;
    for (const auto &s : supplies) {
        if (s.is_measured) {
            ++meas_supplied;
            if (s.accepted) {
                ++meas_accepted;
                if (s.overwritten_by_later) ++meas_overwritten;
            } else {
                ++meas_rejected;
            }
        }
    }
    uint64_t meas_produced = 0, meas_consumer_rejected = 0, warm_produced = 0;
    for (const auto &o : outputs) {
        if (o.seq >= 4) {
            ++meas_produced;
            if (!o.accepted_by_consumer) ++meas_consumer_rejected;
        } else {
            ++warm_produced;
        }
    }
    require_true(warm_produced == 2, "warmup produced == 2 (seq 3 stayed warmup even though finishing during measured supply!)");
    require_true(meas_supplied == 4 && meas_rejected == 1 && meas_accepted == 3, "measured supply counts");
    require_true(meas_overwritten == 1 && meas_produced == 2 && meas_consumer_rejected == 1, "measured outcome counts");
    require_true(meas_accepted == meas_overwritten + meas_produced, "measured conservation");
    std::cout << "PASS Scenario 2: submit rejections, consumer rejections, and supply-stage warmup/measured conservation\n";
}

// Scenario 3: Real steady_clock independent periodic producer at 80 FPS against ~8ms scalar frames,
// verifying non-blocking producer lateness and exact conservation under natural async contention.
void test_steady_clock_async_producer_loop() {
    cv::setNumThreads(1);
    const double scale = 0.25;
    const auto calib = calibration(scale);
    const auto img0 = make_synthetic_image(calib.camera0.image_width, calib.camera0.image_height, 7);
    const auto img1 = make_synthetic_image(calib.camera1.image_width, calib.camera1.image_height, 8);

    uav_nav::framework::UavApplication app{};
    std::vector<uint64_t> out_seqs;
    auto trigger = [&app](uav_nav::TaskId id) { return app.trigger(id); };
    auto consumer = [&](ace_unav::navigation::DepthFrame f) {
        out_seqs.push_back(f.frame_sequence);
        return true;
    };

    ace_unav::sensor::StereoDepthAdapterConfig cfg;
    cfg.backend = ace_unav::sensor::StereoDepthBackend::CustomSgbm;
    cfg.custom_kernel = 0;
    cfg.custom_paths = 3;
    cfg.number_of_disparities = 32;
    cfg.block_size = 3;
    cfg.speckle_window_size = 10;
    cfg.speckle_range = 1;
    cfg.sample_step = 4;

    auto &adapter = app.add<ace_unav::sensor::StereoDepthAdapter>(
        ace_unav::navigation::kModuleStereoDepthAdapter, app.clock(), calib, cfg, trigger, consumer);
    require_true(app.start(), "Scenario 3 app.start()");

    constexpr size_t kWarmup = 4;
    constexpr size_t kMeasured = 16;
    constexpr size_t kTotal = kWarmup + kMeasured;
    constexpr double kFps = 100.0; // 10ms period
    const auto start_tp = Steady::now() + std::chrono::milliseconds(5);
    uint64_t observed_overwrites = 0;
    double max_submit_call_ms = 0.0;

    for (size_t i = 0; i < kTotal; ++i) {
        const auto planned_tp =
            start_tp + std::chrono::duration_cast<Steady::duration>(
                           std::chrono::duration<double>(static_cast<double>(i) / kFps));
        std::this_thread::sleep_until(planned_tp);
        const auto exp = app.clock().now();
        const auto t_call0 = Steady::now();
        const uint64_t prev_ow = adapter.stats().overwritten_pairs;
        const auto res = adapter.submit(make_pair(calib, img0, img1, i + 1, exp, exp));
        const double call_ms = std::chrono::duration<double, std::milli>(Steady::now() - t_call0).count();
        max_submit_call_ms = std::max(max_submit_call_ms, call_ms);
        const uint64_t after_ow = adapter.stats().overwritten_pairs;
        require_true(res.accepted(), "Scenario 3 submit accepted");
        observed_overwrites += (after_ow - prev_ow);
    }

    require_true(drain_scheduler_task(app, ace_unav::sensor::StereoDepthAdapter::kTaskId,
                                      std::chrono::seconds(15)),
                 "Scenario 3 drain");
    app.stop();

    const auto st = adapter.stats();
    require_true(st.submitted_pairs == kTotal && st.accepted_pairs == kTotal, "Scenario 3 supplied/accepted");
    require_true(observed_overwrites == st.overwritten_pairs, "Scenario 3 overwrite delta sum == stats");
    require_true(out_seqs.size() == st.produced_frames, "Scenario 3 consumer count == stats.produced");
    require_true(st.accepted_pairs == st.overwritten_pairs + st.produced_frames,
                 "Scenario 3 exact conservation");
    // Monotonic output sequences (latest-wins never reorders frames)
    for (size_t i = 1; i < out_seqs.size(); ++i) {
        require_true(out_seqs[i] > out_seqs[i - 1], "Scenario 3 output sequences strictly increasing");
    }
    std::cout << "PASS Scenario 3: steady_clock 100 FPS async loop total=" << kTotal
              << " produced=" << st.produced_frames << " overwritten=" << st.overwritten_pairs
              << " max_submit_call_ms=" << max_submit_call_ms << "\n";
}

} // namespace

int main() {
    try {
        test_deterministic_single_pending_replacement();
        test_rejections_and_warmup_boundary();
        test_steady_clock_async_producer_loop();
        std::cout << "ALL PASS ai2_producer_contract_test (3/3 deterministic + steady_clock scenarios)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
