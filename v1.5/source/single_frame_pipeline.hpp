#pragma once
#include "fixed_worker.hpp"
#include <algorithm>
#include <chrono>
namespace ace_unav::sensor {
struct PipelineTiming { double worker_wait_ms{}, host_overlap_ms{}; };
// One frame, one CPU workspace, no GPU calls on the worker. All captures are
// drained on success and exceptions before returning to the adapter.
template<class LeftMatch, class RightMatch, class LeftPost, class RightPost>
PipelineTiming run_single_frame_pipeline(FixedWorker& worker, LeftMatch left_match,
    RightMatch right_match, LeftPost left_post, RightPost right_post) {
    using Clock=std::chrono::steady_clock;
    left_match();
    Clock::time_point post_begin, post_end;
    worker.submit([&, left_post]() mutable {
        post_begin=Clock::now();
        left_post();
        post_end=Clock::now();
    });
    const auto right_begin=Clock::now();
    std::exception_ptr error;
    try { right_match(); } catch (...) { error=std::current_exception(); }
    const auto right_end=Clock::now(), wait_begin=right_end;
    try { worker.wait(); } catch (...) { if(!error) error=std::current_exception(); }
    const auto wait_end=Clock::now();
    if(error) std::rethrow_exception(error);
    right_post();
    const auto overlap=std::min(post_end,right_end)-std::max(post_begin,right_begin);
    return {std::chrono::duration<double,std::milli>(wait_end-wait_begin).count(),
        std::max(0.,std::chrono::duration<double,std::milli>(overlap).count())};
}
}
