#pragma once

#include <cstdint>

#include "uav_nav/core/runtime/event_key.hpp"

namespace uav_nav::framework {

// 领域事件只描述唤醒原因；完整业务数据仍由对应 Channel 持有。
enum class EventType : std::uint8_t {
    NewImu = 1,
    NewCameraFrame = 2,
    TrajectoryRequestAvailable = 3,
    // 兼容 V0.1 旧名称，新代码应使用 TrajectoryRequestAvailable。
    TrajectoryRequest = TrajectoryRequestAvailable,
    Custom = 255,
};

[[nodiscard]] constexpr EventKey to_event_key(EventType type) noexcept {
    return make_event_key(static_cast<std::uint32_t>(type));
}

} // namespace uav_nav::framework

// 旧 runtime/event.hpp 的兼容名称；实际事件契约只保留一份。
namespace uav_nav {

using framework::EventType;
using framework::to_event_key;

} // namespace uav_nav
