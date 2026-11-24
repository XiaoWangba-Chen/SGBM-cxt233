#include "uav_nav/core/time/time.hpp"

#include <chrono>

namespace uav_nav {

TimePoint SteadyClock::now() const noexcept {
    // 编译器断言 获取当前时间点，使用 steady_clock 确保时间不会倒退
    static_assert(std::chrono::steady_clock::is_steady,
                  "steady_clock must not go backwards");

    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    const auto nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    return TimePoint{static_cast<TimeRep>(nanoseconds)};
}

} // namespace uav_nav
