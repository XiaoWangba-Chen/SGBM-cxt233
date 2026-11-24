#pragma once

#include <cstdint>

namespace uav_nav {

// EventKey 是核心层唯一认识的事件标识；具体领域事件名称由上层契约定义。
class EventKey {
public:
    constexpr EventKey() noexcept = default;

    friend constexpr bool operator==(EventKey lhs, EventKey rhs) noexcept {
        return lhs.value_ == rhs.value_;
    }

    friend constexpr bool operator!=(EventKey lhs, EventKey rhs) noexcept {
        return !(lhs == rhs);
    }

private:
    constexpr explicit EventKey(std::uint32_t value) noexcept : value_(value) {}

    std::uint32_t value_{0};

    friend constexpr EventKey make_event_key(std::uint32_t value) noexcept;
};

// 只提供构造不透明键的入口，不向核心运行时暴露领域名称或路由表。
constexpr EventKey make_event_key(std::uint32_t value) noexcept {
    return EventKey{value};
}

} // namespace uav_nav
