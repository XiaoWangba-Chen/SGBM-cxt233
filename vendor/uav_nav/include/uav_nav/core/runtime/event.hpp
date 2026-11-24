#pragma once

#include <cstdint>

#include "uav_nav/core/data/sequence.hpp"
#include "uav_nav/core/runtime/event_key.hpp"
#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

// Event 只表达唤醒原因，不携带由数据容器持有的业务数据。
struct Event {
    EventKey key{};
    std::uint32_t source_id{0};
    Sequence sequence{0};
    TimePoint time{};
};

} // namespace uav_nav
