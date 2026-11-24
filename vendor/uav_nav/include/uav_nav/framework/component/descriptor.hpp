#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "uav_nav/core/runtime/task.hpp"
#include "uav_nav/framework/channel/channel.hpp"

// ============================================================================
// descriptor：组件的元数据（信息元），不是组件本身，也不执行任何行为。
//
// 身份：
//   - ComponentDescriptor：组件的完整自我介绍（名称、输入、输出、任务）；
//   - PortDescriptor：一个端口的声明（名字、方向、绑定 Channel、是否必需）；
//   - TaskDescriptor：一个任务的声明（触发方式、优先级、事件键、周期、预算）。
//   全部为纯数据结构，不持有容器、不注册任务、不连接端口。
//
// 作用：
//   它是启动组装阶段“声明 -> 校验 -> 注册”流程的依据，注册动作由他人执行：
//   - Component::describe() 生成它；
//   - ComponentContext 按它连接并校验端口（Channel/类型/存储/访问语义）；
//   - TaskRegistrar 按它注册并校验任务（UnknownTask/DescriptorMismatch）；
//   - 运行阶段不再使用，绑定成功后 Port 直接持有容器引用，零查找。
//
// 核心意图：声明与事实分离。组件“嘴上说的”（descriptor）与“实际做的”
//   （连接与注册）不一致时，在启动期确定性失败，而不是运行期才暴露。
// ============================================================================

namespace uav_nav::framework {

enum class PortDirection : std::uint8_t {
    Read,
    Write,
};

// 描述 Port 的名字、类型和是否必需。
struct PortDescriptor {
    std::string name;
    PortDirection direction{PortDirection::Read};
    ChannelTypeInfo channel{};
    bool required{true};
};

template <typename Channel>
[[nodiscard]] inline PortDescriptor read_port_descriptor(std::string_view name,
                                                         bool required = true) {
    return PortDescriptor{
        std::string{name},
        PortDirection::Read,
        channel_type_info<Channel>(),
        required,
    };
}

template <typename Channel>
[[nodiscard]] inline PortDescriptor
write_port_descriptor(std::string_view name, bool required = true) {
    return PortDescriptor{
        std::string{name},
        PortDirection::Write,
        channel_type_info<Channel>(),
        required,
    };
}

// 描述任务的名称、触发类型、优先级和事件键等信息。
struct TaskDescriptor {
    TaskId id{0};
    std::string name;
    TriggerType trigger{TriggerType::Manual};
    PriorityClass priority{PriorityClass::Normal};
    std::optional<EventKey> event_key;
    Duration period{};
    Duration initial_delay{};
    Duration deadline{};
    Duration wcet_budget{};
    bool required{true};
};

struct ComponentDescriptor {
    std::string name;
    std::vector<PortDescriptor> inputs;
    std::vector<PortDescriptor> outputs;
    std::vector<TaskDescriptor> tasks;
};

[[nodiscard]] inline bool
matches_task_descriptor(const TaskDescriptor &descriptor,
                        const TaskSpec &spec) noexcept {
    return descriptor.id == spec.id && descriptor.name == spec.name &&
           descriptor.trigger == spec.trigger &&
           descriptor.priority == spec.priority &&
           descriptor.event_key == spec.event_key &&
           descriptor.period == spec.period &&
           descriptor.initial_delay == spec.initial_delay &&
           descriptor.deadline == spec.deadline &&
           descriptor.wcet_budget == spec.wcet_budget;
}

} // namespace uav_nav::framework
