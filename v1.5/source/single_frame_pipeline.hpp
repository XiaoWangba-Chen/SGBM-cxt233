#pragma once
#include "fixed_worker.hpp"
#include <algorithm>
#include <chrono>
namespace ace_unav::sensor {
struct PipelineTiming { double worker_wait_ms{}, host_overlap_ms{}, post_overlap_ms{}, post_tail_ms{}; };
// One frame, one CPU workspace, no GPU calls on the worker. All captures are
// drained on success and exceptions before returning to the adapter.
template<class LeftMatch, class RightMatch, class LeftPost, class RightPost>
PipelineTiming run_single_frame_pipeline(FixedWorker& worker, LeftMatch left_match,
    RightMatch right_match, LeftPost left_post, RightPost right_post, bool parallel=false) {
    using Clock=std::chrono::steady_clock;
    left_match();
    Clock::time_point post_begin, post_end, left_failure, right_failure;
    std::exception_ptr left_error,right_error;
    worker.submit([&, left_post]() mutable {
        post_begin=Clock::now();
        try { left_post(); } catch (...) {
            left_failure=Clock::now();
            left_error=std::current_exception();
        }
        post_end=Clock::now();
    });
    const auto right_begin=Clock::now();
    Clock::time_point right_end, right_post_begin, right_post_end;
    try {
        right_match();
        right_end=Clock::now();
        if(parallel){
            right_post_begin=right_end;
            right_post();
            right_post_end=Clock::now();
        }
    } catch (...) {
        right_failure=Clock::now();
        right_error=std::current_exception();
    }
    const auto wait_begin=Clock::now();
    worker.wait(); // also synchronizes the left exception and timestamps
    const auto wait_end=Clock::now();
    if(left_error && (!right_error || left_failure<=right_failure))
        std::rethrow_exception(left_error);
    if(right_error) std::rethrow_exception(right_error);
    if(!parallel){
        right_post_begin=wait_end;
        right_post();
        right_post_end=Clock::now();
    }
    auto ms=[](auto d){return std::max(0.,std::chrono::duration<double,std::milli>(d).count());};
    return {ms(wait_end-wait_begin),
            ms(std::min(post_end,right_end)-std::max(post_begin,right_begin)),
            ms(std::min(post_end,right_post_end)-std::max(post_begin,right_post_begin)),
            ms(std::max(wait_end,right_post_end)-right_end)};
}
}
