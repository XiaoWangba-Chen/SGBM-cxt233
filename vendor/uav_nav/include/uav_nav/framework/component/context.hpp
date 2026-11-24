#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "uav_nav/framework/component/descriptor.hpp"
#include "uav_nav/framework/port/bindings.hpp"

namespace uav_nav::framework {

enum class ComponentContextStatus : std::uint8_t {
    Valid,
    MissingRequiredPort,
};

struct ComponentContextResult {
    ComponentContextStatus status{ComponentContextStatus::MissingRequiredPort};

    [[nodiscard]] constexpr bool ok() const noexcept {
        return status == ComponentContextStatus::Valid;
    }

    [[nodiscard]] constexpr operator bool() const noexcept { return ok(); }
};

// ComponentContext 只负责启动阶段的端口绑定和完整性检查。
// 绑定完成后，业务代码直接使用 Port，不再经过这个 Context 查找数据。
class ComponentContext {
    public:
        // 构造函数，初始化组件描述符和端口绑定表。
        ComponentContext(ComponentDescriptor descriptor, PortBindingTable &bindings)
            : descriptor_(std::move(descriptor)),
            connected_(port_count(descriptor_), false), bindings_(bindings) {}

        ComponentContext(const ComponentContext &) = delete;
        ComponentContext &operator=(const ComponentContext &) = delete;
        ComponentContext(ComponentContext &&) = delete;
        ComponentContext &operator=(ComponentContext &&) = delete;

        template <typename Channel>
        /**
         * @brief 绑定一个读端口到指定名称的端口上。
         * @param name 端口名称。
         * @param port 读端口引用。
         * @return PortBindResult 绑定结果。
         */
        [[nodiscard]] PortBindResult connect_read(std::string_view name,
                                                ReadPort<Channel> &port) {
            const auto found = find_port(name, PortDirection::Read);
            if (!found.has_value()) {
                return PortBindResult{PortBindStatus::UnknownPort};
            }

            const PortDescriptor &declaration = descriptor_port(*found);
            // 验证通道绑定兼容性。
            const PortBindStatus compatibility = validate_channel_binding(
                declaration.channel, channel_type_info<Channel>());
            if (compatibility != PortBindStatus::Bound) {
                return PortBindResult{compatibility};
            }

            const PortBindResult result = bindings_.bind(port);
            if (result) {
                connected_[*found] = true;
            }
            return result;
        }

        template <typename Channel>
        [[nodiscard]] PortBindResult connect_write(std::string_view name,
                                                WritePort<Channel> &port) {
            const auto found = find_port(name, PortDirection::Write);
            if (!found.has_value()) {
                return PortBindResult{PortBindStatus::UnknownPort};
            }

            const PortDescriptor &declaration = descriptor_port(*found);
            const PortBindStatus compatibility = validate_channel_binding(
                declaration.channel, channel_type_info<Channel>());
            if (compatibility != PortBindStatus::Bound) {
                return PortBindResult{compatibility};
            }

            const PortBindResult result = bindings_.bind(port);
            if (result) {
                connected_[*found] = true;
            }
            return result;
        }

        [[nodiscard]] ComponentContextResult validate() const noexcept {
            for (std::size_t index = 0; index < connected_.size(); ++index) {
                if (descriptor_port(index).required && !connected_[index]) {
                    return ComponentContextResult{
                        ComponentContextStatus::MissingRequiredPort};
                }
            }
            return ComponentContextResult{ComponentContextStatus::Valid};
        }

        [[nodiscard]] const ComponentDescriptor &descriptor() const noexcept {
            return descriptor_;
        }

        [[nodiscard]] std::size_t connected_port_count() const noexcept {
            std::size_t count = 0;
            for (const bool connected : connected_) {
                if (connected) {
                    ++count;
                }
            }
            return count;
        }

    private:
        [[nodiscard]] static std::size_t
        port_count(const ComponentDescriptor &descriptor) noexcept {
            return descriptor.inputs.size() + descriptor.outputs.size();
        }

        [[nodiscard]] const PortDescriptor &
        descriptor_port(std::size_t index) const noexcept {
            if (index < descriptor_.inputs.size()) {
                return descriptor_.inputs[index];
            }
            return descriptor_.outputs[index - descriptor_.inputs.size()];
        }

        [[nodiscard]] std::optional<std::size_t>
        find_port(std::string_view name, PortDirection direction) const noexcept {
            for (std::size_t index = 0; index < connected_.size(); ++index) {
                const PortDescriptor &port = descriptor_port(index);
                if (port.direction == direction && port.name == name) {
                    return index;
                }
            }
            return std::nullopt;
        }

        ComponentDescriptor descriptor_;
        std::vector<bool> connected_;
        PortBindingTable &bindings_;
};

} // namespace uav_nav::framework
