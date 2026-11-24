#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "uav_nav/core/runtime/task.hpp"
#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

// Scheduler 配置，指定了实时、普通和后台工作线程的数量。
struct SchedulerConfig {
    std::size_t realtime_workers{1};
    std::size_t normal_workers{1};
    std::size_t background_workers{1};
};

enum class ClockStepStatus : std::uint8_t {
    Completed,
    Timeout,
    TaskFailed,
    NotRunning,
    UnsupportedClock,
};

struct ClockStepResult {
    ClockStepStatus status{ClockStepStatus::NotRunning};
    std::uint64_t revision{0};
    std::uint64_t callback_failure_count{0};

    [[nodiscard]] bool completed() const noexcept {
        return status == ClockStepStatus::Completed;
    }
};

// Scheduler 固定执行资源，并将周期、事件、请求和手动任务统一变为 Ready。
class Scheduler {
public:
    explicit Scheduler(Clock &clock, SchedulerConfig config = {});
    ~Scheduler();

    Scheduler(const Scheduler &) = delete;
    Scheduler &operator=(const Scheduler &) = delete;
    Scheduler(Scheduler &&) = delete;
    Scheduler &operator=(Scheduler &&) = delete;

    // 任务只允许在首次 start 前注册，使运行期资源数量保持固定。
    [[nodiscard]] bool register_task(TaskSpec spec, TaskCallback callback);
    [[nodiscard]] bool start();
    void stop();

    // notify 返回匹配并接受此次事件的任务数。
    [[nodiscard]] std::size_t notify(const Event &event);
    [[nodiscard]] bool trigger(TaskId task_id);

    // 外部推进的 Clock 前进后调用此函数，唤醒周期释放线程重新检查时间。
    void notify_clock_changed();

    // 通知一次外部时钟推进，并用宿主机单调时间等待本轮调度工作排空。
    [[nodiscard]] ClockStepResult
    notify_clock_changed_and_wait(std::chrono::nanoseconds wall_timeout);

    [[nodiscard]] std::optional<TaskStats> stats(TaskId task_id) const;
    [[nodiscard]] std::vector<TaskStats> all_stats() const;
    [[nodiscard]] bool is_running() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace uav_nav
