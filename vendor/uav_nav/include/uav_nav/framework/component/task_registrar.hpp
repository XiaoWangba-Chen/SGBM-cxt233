#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include "uav_nav/core/runtime/scheduler.hpp"
#include "uav_nav/framework/component/descriptor.hpp"

namespace uav_nav::framework {

enum class TaskRegistrationStatus : std::uint8_t {
    Registered,         // 任务已成功注册
    UnknownTask,        // 未知任务
    DescriptorMismatch, // 描述符不匹配
    DuplicateTask,      // 重复任务
    SchedulerRejected,  // 调度器拒绝
};

struct TaskRegistrationResult {
    TaskRegistrationStatus status{TaskRegistrationStatus::SchedulerRejected};

    [[nodiscard]] constexpr bool ok() const noexcept {
        return status == TaskRegistrationStatus::Registered;
    }

    [[nodiscard]] constexpr operator bool() const noexcept { return ok(); }
};

// TaskRegistrar 只在启动阶段把组件声明转换成核心 TaskSpec。
class TaskRegistrar {
  public:
    TaskRegistrar(Scheduler &scheduler, ModuleId owner_id,
                  ComponentDescriptor descriptor)
        : scheduler_(scheduler), owner_id_(owner_id),
          descriptor_(std::move(descriptor)) {}

    TaskRegistrar(const TaskRegistrar &) = delete;
    TaskRegistrar &operator=(const TaskRegistrar &) = delete;
    TaskRegistrar(TaskRegistrar &&) = delete;
    TaskRegistrar &operator=(TaskRegistrar &&) = delete;

    // 注册任务
    template <typename Callback>
    [[nodiscard]] TaskRegistrationResult register_task(TaskSpec spec,
                                                       Callback &&callback) {
        if (registered_ids_.find(spec.id) != registered_ids_.end()) {
            return TaskRegistrationResult{
                TaskRegistrationStatus::DuplicateTask};
        }

        const TaskDescriptor *descriptor = find_task(spec.id);
        if (descriptor == nullptr) {
            return TaskRegistrationResult{TaskRegistrationStatus::UnknownTask};
        }
        spec.owner_id = owner_id_;
        if (!matches_task_descriptor(*descriptor, spec)) {
            return TaskRegistrationResult{
                TaskRegistrationStatus::DescriptorMismatch};
        }

        if (!scheduler_.register_task(
                std::move(spec),
                TaskCallback{std::forward<Callback>(callback)})) {
            return TaskRegistrationResult{
                TaskRegistrationStatus::SchedulerRejected};
        }

        registered_ids_.insert(descriptor->id);
        return TaskRegistrationResult{TaskRegistrationStatus::Registered};
    }

    // 事件触发的注册任务
    template <typename Callback>
    [[nodiscard]] TaskRegistrationResult
    event(TaskId id, std::string_view name, PriorityClass priority,
          EventKey event_key, Callback &&callback, Duration deadline = {},
          Duration wcet_budget = {}) {
        TaskSpec spec;
        spec.id = id;
        spec.name = std::string{name};
        spec.trigger = TriggerType::Event;
        spec.priority = priority;
        spec.event_key = event_key;
        spec.deadline = deadline;
        spec.wcet_budget = wcet_budget;
        return register_task(std::move(spec), std::forward<Callback>(callback));
    }

    // 请求触发的注册任务
    template <typename Callback>
    [[nodiscard]] TaskRegistrationResult
    request(TaskId id, std::string_view name, PriorityClass priority,
            EventKey event_key, Callback &&callback, Duration deadline = {},
            Duration wcet_budget = {}) {
        TaskSpec spec;
        spec.id = id;
        spec.name = std::string{name};
        spec.trigger = TriggerType::Request;
        spec.priority = priority;
        spec.event_key = event_key;
        spec.deadline = deadline;
        spec.wcet_budget = wcet_budget;
        return register_task(std::move(spec), std::forward<Callback>(callback));
    }

    // 定时触发的注册任务
    template <typename Callback>
    [[nodiscard]] TaskRegistrationResult
    periodic(TaskId id, std::string_view name, PriorityClass priority,
             Duration period, Callback &&callback, Duration initial_delay = {},
             Duration deadline = {}, Duration wcet_budget = {}) {
        TaskSpec spec;
        spec.id = id;
        spec.name = std::string{name};
        spec.trigger = TriggerType::Periodic;
        spec.priority = priority;
        spec.period = period;
        spec.initial_delay = initial_delay;
        spec.deadline = deadline;
        spec.wcet_budget = wcet_budget;
        return register_task(std::move(spec), std::forward<Callback>(callback));
    }

    // 手动触发的注册任务
    template <typename Callback>
    [[nodiscard]] TaskRegistrationResult
    manual(TaskId id, std::string_view name, PriorityClass priority,
           Callback &&callback, Duration deadline = {},
           Duration wcet_budget = {}) {
        TaskSpec spec;
        spec.id = id;
        spec.name = std::string{name};
        spec.trigger = TriggerType::Manual;
        spec.priority = priority;
        spec.deadline = deadline;
        spec.wcet_budget = wcet_budget;
        return register_task(std::move(spec), std::forward<Callback>(callback));
    }

    // 注册任务完成后检查
    [[nodiscard]] bool finalize() const noexcept {
        for (const TaskDescriptor &descriptor : descriptor_.tasks) {
            if (descriptor.required &&
                registered_ids_.find(descriptor.id) == registered_ids_.end()) {
                return false;
            }
        }
        return true;
    }

    // 已注册任务数量
    [[nodiscard]] std::size_t registered_task_count() const noexcept {
        return registered_ids_.size();
    }

    // 组件的任务回调可以通过这个稳定引用把“数据已写入”事件交回 Scheduler。
    // 这里只转发唤醒元信息，不传递业务数据。
    [[nodiscard]] std::size_t notify(const Event &event) const {
        return scheduler_.notify(event);
    }

    [[nodiscard]] Scheduler &scheduler() const noexcept { return scheduler_; }

  private:
    [[nodiscard]] const TaskDescriptor *find_task(TaskId id) const noexcept {
        for (const TaskDescriptor &descriptor : descriptor_.tasks) {
            if (descriptor.id == id) {
                return &descriptor;
            }
        }
        return nullptr;
    }

    Scheduler &scheduler_;
    ModuleId owner_id_{0};
    ComponentDescriptor descriptor_;
    std::set<TaskId> registered_ids_;
};

} // namespace uav_nav::framework
