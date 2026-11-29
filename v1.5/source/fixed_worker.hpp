#pragma once
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <stdexcept>
namespace ace_unav::sensor {
#ifdef SGBM_AI1_SAFETY_TEST
void ai1_worker_stopping();
void ai1_worker_before_take(); // Test binary only; gate before the first job is taken.
#endif
// One persistent worker, one outstanding job; errors rethrow on the submitting thread.
class FixedWorker {
    std::mutex mutex_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::exception_ptr error_;
    bool stopping_{false}, pending_{false};
    std::thread thread_;
public:
    FixedWorker() : thread_([this] {
#ifdef SGBM_AI1_SAFETY_TEST
        ai1_worker_before_take();
#endif
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            cv_.wait(lock, [this] { return pending_ || stopping_; });
            if (stopping_ && !pending_) return;
            auto job = std::move(job_);
            lock.unlock();
            std::exception_ptr error;
            try { job(); } catch (...) { error = std::current_exception(); }
            lock.lock();
            error_ = error;
            pending_ = false;
            cv_.notify_all();
        }
    }) {}
    ~FixedWorker() {
        { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
#ifdef SGBM_AI1_SAFETY_TEST
        ai1_worker_stopping();
#endif
        cv_.notify_all();
        thread_.join();
    }
    void submit(std::function<void()> job) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_) throw std::logic_error("worker already busy");
        job_ = std::move(job); error_ = nullptr; pending_ = true;
        cv_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return !pending_; });
        if (error_) std::rethrow_exception(error_);
    }
    FixedWorker(const FixedWorker &) = delete;
    FixedWorker &operator=(const FixedWorker &) = delete;
};
// Always drains the right job before any captured per-frame buffers leave scope.
template<class Left, class Right>
void run_pair(FixedWorker *right_worker, FixedWorker *left_worker, Left left, Right right) {
    if (!right_worker) { left(); right(); return; }
    right_worker->submit(right);
    std::exception_ptr error;
    try {
        if (left_worker) { left_worker->submit(left); left_worker->wait(); }
        else left();
    } catch (...) { error = std::current_exception(); }
    try { right_worker->wait(); } catch (...) { if (!error) error = std::current_exception(); }
    if (error) std::rethrow_exception(error);
}
}
