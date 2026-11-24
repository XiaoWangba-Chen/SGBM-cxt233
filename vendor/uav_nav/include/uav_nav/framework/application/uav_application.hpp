#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "uav_nav/core/runtime/scheduler.hpp"
#include "uav_nav/core/time/time.hpp"
#include "uav_nav/framework/application/system_data.hpp"
#include "uav_nav/framework/component/component.hpp"

namespace uav_nav::framework {

struct UavApplicationConfig {
    SchedulerConfig scheduler{};
    bool declare_standard_channels{true}; // 是否自动声明标准通道
};

enum class UavApplicationStatus : std::uint8_t {
    Created,
    Configured,
    Running,
    Stopped,
    Failed,
};

// UavApplication 管理一次单进程应用的启动和停止边界。
// 它拥有 SystemData、Scheduler 和用户 Component，但不改变 Runtime 的
// Worker 模型；组件仍然只是逻辑对象。
class UavApplication {
    public:
        explicit UavApplication(UavApplicationConfig config = {})
            : owned_clock_{}, clock_(&owned_clock_), system_data_{},
            scheduler_{*clock_, config.scheduler}, config_(config) {
            if (config_.declare_standard_channels) {
                system_data_.declare_standard_channels();
            }
        }

        explicit UavApplication(Clock &clock, UavApplicationConfig config = {})
            : owned_clock_{}, clock_(&clock), system_data_{},
            scheduler_{*clock_, config.scheduler}, config_(config) {
            if (config_.declare_standard_channels) {
                system_data_.declare_standard_channels();
            }
        }

        ~UavApplication() { stop(); }

        UavApplication(const UavApplication &) = delete;
        UavApplication &operator=(const UavApplication &) = delete;
        UavApplication(UavApplication &&) = delete;
        UavApplication &operator=(UavApplication &&) = delete;

        // 模板参数包声明，表示有多个未定参数
        template <typename ComponentType, typename... Arguments>
        // 表示传参可以传多个未定参数，用于适配不同 Component
        [[nodiscard]] ComponentType &add(Arguments &&...arguments) {
            static_assert(std::is_base_of_v<Component, ComponentType>,
                        "UavApplication::add requires a framework Component");
            if (status_ != UavApplicationStatus::Created) {
                throw std::logic_error(
                    "Components must be added before application configure");
            }

            // 包里的元素逐一展开用逗号分隔
            auto component = std::make_unique<ComponentType>(
                std::forward<Arguments>(arguments)...);
            ComponentType &reference = *component;
            components_.push_back(std::move(component));
            return reference;
        }

        // 配置应用程序，包括组件的连接和任务注册。
        [[nodiscard]] bool configure();
        [[nodiscard]] bool start();

        // 停止应用程序，清理资源。
        void stop() noexcept;
        void join() noexcept;

        [[nodiscard]] std::size_t notify(const Event &event) {
            return scheduler_.notify(event);
        }

        [[nodiscard]] bool trigger(TaskId task_id) {
            return scheduler_.trigger(task_id);
        }

        [[nodiscard]] std::optional<TaskStats> stats(TaskId task_id) const {
            return scheduler_.stats(task_id);
        }

        [[nodiscard]] bool is_running() const { return scheduler_.is_running(); }

        [[nodiscard]] UavApplicationStatus status() const noexcept {
            return status_;
        }

        [[nodiscard]] Clock &clock() noexcept { return *clock_; }
        [[nodiscard]] const Clock &clock() const noexcept { return *clock_; }
        [[nodiscard]] Scheduler &scheduler() noexcept { return scheduler_; }
        [[nodiscard]] const Scheduler &scheduler() const noexcept {
            return scheduler_;
        }
        [[nodiscard]] SystemData &system_data() noexcept { return system_data_; }
        [[nodiscard]] const SystemData &system_data() const noexcept {
            return system_data_;
        }
        [[nodiscard]] PortBindingTable &bindings() noexcept { return bindings_; }
        [[nodiscard]] const PortBindingTable &bindings() const noexcept {
            return bindings_;
        }
        [[nodiscard]] std::size_t component_count() const noexcept {
            return components_.size();
        }

    private:
        SteadyClock owned_clock_;
        Clock *clock_{nullptr};
        SystemData system_data_;
        Scheduler scheduler_;
        UavApplicationConfig config_;
        PortBindingTable bindings_;
        std::vector<std::unique_ptr<Component>> components_;
        UavApplicationStatus status_{UavApplicationStatus::Created};
        std::size_t started_component_count_{0};
};

} // namespace uav_nav::framework
