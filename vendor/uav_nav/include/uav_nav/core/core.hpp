#pragma once

#include <string_view>

#include "uav_nav/core/data/current_object.hpp"
#include "uav_nav/core/data/latest_value.hpp"
#include "uav_nav/core/data/request_mailbox.hpp"
#include "uav_nav/core/data/ring_buffer.hpp"
#include "uav_nav/core/data/sequence.hpp"
#include "uav_nav/core/runtime/event.hpp"
#include "uav_nav/core/runtime/event_key.hpp"
#include "uav_nav/core/runtime/module.hpp"
#include "uav_nav/core/runtime/scheduler.hpp"
#include "uav_nav/core/runtime/task.hpp"
#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

// [[nodiscard]] 表示必须利用返回值，否则会出警告
[[nodiscard]] std::string_view framework_name() noexcept;
[[nodiscard]] std::string_view framework_version() noexcept;

} // namespace uav_nav
