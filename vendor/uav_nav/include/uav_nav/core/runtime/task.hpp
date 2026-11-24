#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "uav_nav/core/runtime/event.hpp"
#include "uav_nav/core/runtime/module.hpp"
#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

using TaskId = std::uint32_t;

enum class TriggerType : std::uint8_t {
    Event,    // 事件触发
    Request,  // 请求触发
    Periodic, // 周期触发
    Manual,   // 手动触发
};

// 不同等级使用相互隔离的 Ready Queue 和 Worker。
enum class PriorityClass : std::uint8_t {
    Realtime,   // 实时
    Normal,     // 普通
    Background, // 后台
};

// 类似注册表，创建时设置一次
struct TaskSpec {
    TaskId id{0};
    ModuleId owner_id{0};
    std::string name;
    TriggerType trigger{TriggerType::Manual};
    PriorityClass priority{PriorityClass::Normal};
    std::optional<EventKey> event_key;
    Duration period{};
    Duration initial_delay{};
    Duration deadline{};
    Duration wcet_budget{};
};

// Context 只带调度元信息；模块运行后仍需主动读取业务数据容器，传给回调
struct TaskContext {
    TaskId task_id{0};
    TriggerType trigger{TriggerType::Manual};
    TimePoint released_at{};
    TimePoint started_at{};
    std::optional<Event> event;
};

using TaskCallback = std::function<void(const TaskContext &)>;

struct TaskStats {
    TaskId task_id{0};
    ModuleId owner_id{0};
    std::uint64_t trigger_count{0};
    std::uint64_t enqueue_count{0};
    std::uint64_t merged_trigger_count{0};
    std::uint64_t execution_count{0};
    std::uint64_t deadline_miss_count{0};
    std::uint64_t wcet_overrun_count{0};
    std::uint64_t exception_count{0};
    Duration last_execution_time{};
    Duration max_execution_time{};
    Duration last_response_time{};
    Duration max_response_time{};
    TimePoint last_release_time{};
    TimePoint last_start_time{};
    TimePoint last_finish_time{};
    bool queued{false};
    bool running{false};
};

} // namespace uav_nav
