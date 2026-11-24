#include "uav_nav/core/runtime/scheduler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

namespace uav_nav {
namespace {

constexpr std::size_t kPriorityCount = 3;

[[nodiscard]] constexpr std::size_t
priority_index(PriorityClass priority) noexcept {
    switch (priority) {
    case PriorityClass::Realtime:
        return 0;
    case PriorityClass::Normal:
        return 1;
    case PriorityClass::Background:
        return 2;
    }
    return 1;
}

// 返回两个时间点之间的非负差值
[[nodiscard]] Duration nonnegative_difference(TimePoint later,
                                              TimePoint earlier) noexcept {
    return later >= earlier ? later - earlier : Duration{};
}

[[nodiscard]] bool valid_task_spec(const TaskSpec &spec,
                                   const TaskCallback &callback) {
    if (!callback || spec.name.empty() || spec.period.ns < 0 ||
        spec.initial_delay.ns < 0 || spec.deadline.ns < 0 ||
        spec.wcet_budget.ns < 0) {
        return false;
    }

    if (spec.trigger == TriggerType::Periodic) {
        return spec.period.ns > 0 && !spec.event_key.has_value();
    }

    if (spec.period.ns != 0 || spec.initial_delay.ns != 0) {
        return false;
    }

    if (spec.trigger == TriggerType::Event ||
        spec.trigger == TriggerType::Request) {
        return spec.event_key.has_value();
    }
    return !spec.event_key.has_value();
}

} // namespace

// Impl 为核心层
class Scheduler::Impl {
public:
    Impl(Clock &clock, SchedulerConfig config)
        : clock_(clock), config_(config) {}

    ~Impl() { stop(); }

    [[nodiscard]] bool register_task(TaskSpec spec, TaskCallback callback) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (started_once_ || !valid_task_spec(spec, callback) ||
            tasks_.find(spec.id) != tasks_.end()) {
            return false;
        }

        TaskRecord record;
        record.stats.task_id = spec.id;
        record.stats.owner_id = spec.owner_id;
        record.spec = std::move(spec);
        record.callback = std::move(callback);
        tasks_.emplace(record.spec.id, std::move(record));
        return true;
    }

    [[nodiscard]] bool start() {
        std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (started_once_ || config_.realtime_workers == 0 ||
                config_.normal_workers == 0 ||
                config_.background_workers == 0) {
                return false;
            }

            started_once_ = true;
            running_ = true;
            stopping_ = false;
            const TimePoint now = clock_.now();
            for (auto &entry : tasks_) {
                TaskRecord &task = entry.second;
                if (task.spec.trigger == TriggerType::Periodic) {
                    task.next_release = now + task.spec.initial_delay;
                }
            }
        }

        try {
            create_workers(PriorityClass::Realtime, config_.realtime_workers);
            create_workers(PriorityClass::Normal, config_.normal_workers);
            create_workers(PriorityClass::Background,
                           config_.background_workers);
            timer_thread_ = std::thread([this]() { timer_loop(); });
        } catch (...) {
            request_stop();
            join_threads();
            return false;
        }
        return true;
    }

    void stop() {
        // 至少遵循 start 后才允许 stop
        std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
        request_stop();
        join_threads();
    }

    /**
     * @brief 匹配、入队、唤醒
     * @param event 事件
     * @return 触发的任务数量
     * @note
     * 遍历所有已注册任务，只有任务能被时间触发且事件类型和任务类型匹配才会进入后续入队
     * / 合并和唤醒
     */
    [[nodiscard]] std::size_t notify(const Event &event) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!running_ || stopping_) {
            return 0;
        }

        std::size_t accepted = 0;
        for (auto &entry : tasks_) {
            TaskRecord &task = entry.second;
            if ((task.spec.trigger != TriggerType::Event &&
                 task.spec.trigger != TriggerType::Request) ||
                task.spec.event_key != event.key) {
                continue;
            }

            TaskContext context;
            context.task_id = task.spec.id;
            context.trigger = task.spec.trigger;
            context.released_at = clock_.now();
            context.event = event;
            release_locked(task, std::move(context));
            ++accepted;
        }
        return accepted;
    }

    // 手动触发任务
    [[nodiscard]] bool trigger(TaskId task_id) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto found = tasks_.find(task_id);
        if (!running_ || stopping_ || found == tasks_.end() ||
            found->second.spec.trigger != TriggerType::Manual) {
            return false;
        }

        TaskContext context;
        context.task_id = task_id;
        context.trigger = TriggerType::Manual;
        context.released_at = clock_.now();
        release_locked(found->second, std::move(context));
        return true;
    }

    void notify_clock_changed() {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            ++clock_revision_;
        }
        timer_cv_.notify_one();
    }

    [[nodiscard]] ClockStepResult
    notify_clock_changed_and_wait(std::chrono::nanoseconds wall_timeout) {

        ClockStepResult result;
        std::unique_lock<std::mutex> lock(state_mutex_);
        if (!clock_.requires_clock_notification()) {

            result.status = ClockStepStatus::UnsupportedClock;
            return result;
        }
        if (!running_ || stopping_) {

            return result;
        }

        const std::uint64_t failures_before = callback_failure_count_;
        result.revision = ++ clock_revision_;
        timer_cv_.notify_one();

        const bool finished = clock_step_cv_.wait_for(
            lock, wall_timeout, [this, revision = result.revision]() {
                return stopping_ ||
                       (processed_clock_revision_ >= revision && idle_locked());
            });

        result.callback_failure_count =
            callback_failure_count_ - failures_before;
        if (!finished) {

            result.status = ClockStepStatus::Timeout;
        } else if (stopping_) {

            result.status = ClockStepStatus::NotRunning;
        } else if (result.callback_failure_count != 0) {

            result.status = ClockStepStatus::TaskFailed;
        } else {

            result.status = ClockStepStatus::Completed;
        }
        return result;
    }

    [[nodiscard]] std::optional<TaskStats> stats(TaskId task_id) const {
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto found = tasks_.find(task_id);
        if (found == tasks_.end()) {
            return std::nullopt;
        }
        return found->second.stats;
    }

    [[nodiscard]] std::vector<TaskStats> all_stats() const {
        std::lock_guard<std::mutex> lock(state_mutex_);
        std::vector<TaskStats> result;
        result.reserve(tasks_.size());
        for (const auto &entry : tasks_) {
            result.push_back(entry.second.stats);
        }
        return result;
    }

    [[nodiscard]] bool is_running() const {
        std::lock_guard<std::mutex> lock(state_mutex_);
        return running_ && !stopping_;
    }

private:
    // 任务记录，包含任务的规范、回调和统计信息
    struct TaskRecord {
        TaskSpec spec;
        TaskCallback callback;
        TaskStats stats;
        std::optional<TaskContext> pending_context;
        TimePoint next_release{};
        bool rerun_requested{false};
    };

    void create_workers(PriorityClass priority, std::size_t count) {
        for (std::size_t index = 0; index < count; ++index) {
            worker_threads_.emplace_back(
                [this, priority]() { worker_loop(priority); });
        }
    }

    void request_stop() {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (!started_once_ && worker_threads_.empty() &&
                !timer_thread_.joinable()) {
                return;
            }

            running_ = false;
            stopping_ = true;
            ++clock_revision_;
            for (auto &queue : ready_queues_) {
                queue.clear();
            }
            for (auto &entry : tasks_) {
                TaskRecord &task = entry.second;
                task.stats.queued = false;
                task.rerun_requested = false;
                task.pending_context.reset();
            }
        }

        timer_cv_.notify_all();
        clock_step_cv_.notify_all();
        for (auto &cv : worker_cvs_) {
            cv.notify_all();
        }
    }

    void join_threads() {
        if (timer_thread_.joinable()) {
            timer_thread_.join();
        }
        for (auto &worker : worker_threads_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        worker_threads_.clear();
    }

    void release_locked(TaskRecord &task, TaskContext context) {
        ++task.stats.trigger_count;
        task.stats.last_release_time = context.released_at;

        if (task.stats.queued || task.stats.running) {
            ++task.stats.merged_trigger_count;
            task.pending_context = std::move(context); // 覆盖上下文信息
            if (task.stats
                    .running) { // 非空闲，表示任务跑完后再重新发起请求跑下一个任务
                task.rerun_requested = true;
            }
            return;
        }

        task.pending_context =
            std::move(context); // 入队，空闲时等待 Worker执行即可
        enqueue_locked(task);
    }

    void enqueue_locked(TaskRecord &task) {
        const std::size_t index = priority_index(task.spec.priority);
        ready_queues_[index].push_back(task.spec.id);
        task.stats.queued = true;
        ++task.stats.enqueue_count;
        worker_cvs_[index].notify_one(); // 唤醒等待的 Worker
    }

    void worker_loop(PriorityClass priority) {
        const std::size_t index = priority_index(priority);
        while (true) {
            TaskRecord *task = nullptr;
            TaskContext context;
            {
                std::unique_lock<std::mutex> lock(state_mutex_);
                // 等待 Worker 被唤醒，等待任务入队或停止
                worker_cvs_[index].wait(lock, [this, index]() {
                    return stopping_ || !ready_queues_[index].empty();
                });

                if (stopping_) {
                    return;
                }

                const TaskId task_id = ready_queues_[index].front();
                ready_queues_[index].pop_front();
                auto found = tasks_.find(task_id);
                if (found == tasks_.end() ||
                    !found->second.pending_context.has_value()) {
                    continue;
                }

                // 消费任务，准备执行
                task = &found->second;
                context = std::move(*task->pending_context);
                task->pending_context.reset();
                task->stats.queued = false;
                task->stats.running = true;
                context.started_at = clock_.now();
                task->stats.last_start_time = context.started_at;
            }

            bool callback_failed = false;
            try {
                // 执行任务回调
                task->callback(context);
            } catch (...) {
                callback_failed = true;
            }
            const TimePoint finished_at = clock_.now();

            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                TaskStats &stats = task->stats;
                stats.running = false;
                ++stats.execution_count;
                if (callback_failed) {
                    ++stats.exception_count;
                    ++callback_failure_count_;
                }

                // 计算执行时间和响应时间
                const Duration execution =
                    nonnegative_difference(finished_at, context.started_at);
                const Duration response =
                    nonnegative_difference(finished_at, context.released_at);
                stats.last_execution_time = execution;
                stats.max_execution_time =
                    std::max(stats.max_execution_time, execution);
                stats.last_response_time = response;
                stats.max_response_time =
                    std::max(stats.max_response_time, response);
                stats.last_finish_time = finished_at;
                if (task->spec.deadline.ns > 0 &&
                    response > task->spec.deadline) {
                    ++stats.deadline_miss_count;
                }
                if (task->spec.wcet_budget.ns > 0 &&
                    execution > task->spec.wcet_budget) {
                    ++stats.wcet_overrun_count;
                }

                // 处理重跑请求
                if (!stopping_ && task->rerun_requested &&
                    task->pending_context.has_value()) {
                    task->rerun_requested = false;
                    enqueue_locked(*task);
                } else {
                    task->rerun_requested = false;
                    if (stopping_) {
                        task->pending_context.reset();
                    }
                }
            }
            clock_step_cv_.notify_all();
        }
    }

    [[nodiscard]] bool idle_locked() const noexcept {

        for (const auto &queue : ready_queues_) {

            if (!queue.empty()) {

                return false;
            }
        }
        for (const auto &entry : tasks_) {

            const TaskRecord &task = entry.second;
            if (task.stats.queued || task.stats.running ||
                task.pending_context.has_value() || task.rerun_requested) {

                return false;
            }
        }
        return true;
    }

    // 定时器循环，周期性触发周期任务
    void timer_loop() {
        std::unique_lock<std::mutex> lock(state_mutex_);
        while (!stopping_) {

            std::uint64_t revision_to_process = 0;
            if (clock_.requires_clock_notification()) {

                timer_cv_.wait(lock, [this]() {
                    return stopping_ ||
                           clock_revision_ != processed_clock_revision_;
                });
                if (stopping_) {

                    break;
                }
                revision_to_process = clock_revision_;
            }

            const TimePoint now = clock_.now();
            std::optional<TimePoint> next_wakeup;

            for (auto &entry : tasks_) {
                TaskRecord &task = entry.second;
                if (task.spec.trigger != TriggerType::Periodic) {
                    continue;
                }

                if (task.next_release <= now) {
                    TaskContext context;
                    context.task_id = task.spec.id;
                    context.trigger = TriggerType::Periodic;
                    context.released_at = task.next_release;
                    release_locked(task, std::move(context));

                    // 延迟多个周期时只释放一次，并跳到未来最近周期。
                    do {
                        task.next_release += task.spec.period;
                    } while (task.next_release <= now);
                }

                if (!next_wakeup.has_value() ||
                    task.next_release < *next_wakeup) {
                    next_wakeup = task.next_release;
                }
            }

            if (stopping_) {
                break;
            }

            if (clock_.requires_clock_notification()) {
                processed_clock_revision_ = revision_to_process;
                clock_step_cv_.notify_all();
                continue;
            }

            // 等待时钟更新，避免虚假唤醒
            const std::uint64_t observed_revision = clock_revision_;
            if (!next_wakeup.has_value()) {
                timer_cv_.wait(lock, [this, observed_revision]() {
                    return stopping_ || clock_revision_ != observed_revision;
                });
                continue;
            }

            const Duration remaining = *next_wakeup - clock_.now();
            if (remaining.ns <= 0) {
                continue;
            }
            // 等待剩余时间，避免虚假唤醒
            timer_cv_.wait_for(lock, std::chrono::nanoseconds(remaining.ns),
                               [this, observed_revision]() {
                                   return stopping_ ||
                                          clock_revision_ != observed_revision;
                               });
        }
    }

    Clock &clock_;
    SchedulerConfig config_;
    mutable std::mutex state_mutex_;
    std::mutex lifecycle_mutex_;
    std::array<std::condition_variable, kPriorityCount> worker_cvs_;
    std::condition_variable timer_cv_;
    std::condition_variable clock_step_cv_;
    std::array<std::deque<TaskId>, kPriorityCount> ready_queues_;
    std::map<TaskId, TaskRecord> tasks_;
    std::vector<std::thread> worker_threads_;
    std::thread timer_thread_;
    std::uint64_t clock_revision_{0};
    std::uint64_t processed_clock_revision_{0};
    std::uint64_t callback_failure_count_{0};
    bool started_once_{false};
    bool running_{false};
    bool stopping_{false};
};

// 配置转发层，Scheduler 外壳层转发至核心层 Impl
Scheduler::Scheduler(Clock &clock, SchedulerConfig config)
    : impl_(std::make_unique<Impl>(clock, config)) {}

Scheduler::~Scheduler() = default;

bool Scheduler::register_task(TaskSpec spec, TaskCallback callback) {
    return impl_->register_task(std::move(spec), std::move(callback));
}

bool Scheduler::start() { return impl_->start(); }

void Scheduler::stop() { impl_->stop(); }

std::size_t Scheduler::notify(const Event &event) {
    return impl_->notify(event);
}

bool Scheduler::trigger(TaskId task_id) { return impl_->trigger(task_id); }

void Scheduler::notify_clock_changed() { impl_->notify_clock_changed(); }

ClockStepResult Scheduler::notify_clock_changed_and_wait(
    std::chrono::nanoseconds wall_timeout) {
    return impl_->notify_clock_changed_and_wait(wall_timeout);
}

std::optional<TaskStats> Scheduler::stats(TaskId task_id) const {
    return impl_->stats(task_id);
}

std::vector<TaskStats> Scheduler::all_stats() const {
    return impl_->all_stats();
}

bool Scheduler::is_running() const { return impl_->is_running(); }

} // namespace uav_nav
