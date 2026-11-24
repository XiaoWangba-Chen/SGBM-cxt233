#pragma once

#include <string>
#include <utility>

#include "uav_nav/core/runtime/module.hpp"
#include "uav_nav/framework/component/context.hpp"
#include "uav_nav/framework/component/task_registrar.hpp"

namespace uav_nav::framework {

// Component 是用户层的逻辑对象，不拥有线程；执行资源仍由核心 Scheduler 管理。
class Component : public ::uav_nav::Module {
    public:
        Component(ModuleId id, std::string name)
            : ::uav_nav::Module(id, std::move(name)) {}

        ~Component() override = default;

        // 描述组件的输入/输出端口和任务，用于启动阶段的连接和任务注册。
        [[nodiscard]] virtual ComponentDescriptor describe() const = 0;

        // 启动阶段连接 Port；默认实现适用于没有 Port 的组件。
        virtual bool configure(ComponentContext &context) {
            return static_cast<bool>(context.validate());
        }

        // 启动阶段注册 Task；默认实现适用于只被其他组件直接调用的组件。
        virtual bool register_tasks(TaskRegistrar &registrar) {
            return registrar.finalize();
        }

        virtual bool on_start() { return true; }
        virtual void on_stop() noexcept {}
};

} // namespace uav_nav::framework
