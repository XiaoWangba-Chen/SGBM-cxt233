#pragma once

#include <atomic>
#include <cstdint>

namespace uav_nav {

using TimeRep = std::int64_t;

// 时间单位常量
inline constexpr TimeRep kNanosecondsPerMicrosecond = 1'000;
inline constexpr TimeRep kNanosecondsPerMillisecond = 1'000'000;
inline constexpr TimeRep kNanosecondsPerSecond = 1'000'000'000;

// Duration 表示时间间隔，使用纳秒作为单位
struct Duration {
    TimeRep ns{0};

    // from_ 表示从指定单位转换为 Duration 所用单位(ns)
    [[nodiscard]] static constexpr Duration
    from_nanoseconds(TimeRep value) noexcept {
        return Duration{value};
    }

    [[nodiscard]] static constexpr Duration
    from_microseconds(TimeRep value) noexcept {
        return Duration{value * kNanosecondsPerMicrosecond};
    }

    [[nodiscard]] static constexpr Duration
    from_milliseconds(TimeRep value) noexcept {
        return Duration{value * kNanosecondsPerMillisecond};
    }

    [[nodiscard]] static constexpr Duration
    from_seconds(TimeRep value) noexcept {
        return Duration{value * kNanosecondsPerSecond};
    }

    // to_ 表示将 Duration 所用单位(ns)转换为指定单位
    [[nodiscard]] constexpr TimeRep to_nanoseconds() const noexcept {
        return ns;
    }

    [[nodiscard]] constexpr TimeRep to_microseconds() const noexcept {
        return ns / kNanosecondsPerMicrosecond;
    }

    [[nodiscard]] constexpr TimeRep to_milliseconds() const noexcept {
        return ns / kNanosecondsPerMillisecond;
    }

    [[nodiscard]] constexpr double to_seconds() const noexcept {
        return static_cast<double>(ns) /
               static_cast<double>(kNanosecondsPerSecond);
    }
};

// TimePoint 表示系统统一时间轴上的时间点，使用纳秒作为单位
struct TimePoint {
    TimeRep ns{0};

    [[nodiscard]] static constexpr TimePoint
    from_nanoseconds(TimeRep value) noexcept {
        return TimePoint{value};
    }

    [[nodiscard]] constexpr TimeRep to_nanoseconds() const noexcept {
        return ns;
    }
};

[[nodiscard]] constexpr bool operator==(Duration lhs, Duration rhs) noexcept {
    return lhs.ns == rhs.ns;
}

[[nodiscard]] constexpr bool operator!=(Duration lhs, Duration rhs) noexcept {
    return !(lhs == rhs);
}

[[nodiscard]] constexpr bool operator<(Duration lhs, Duration rhs) noexcept {
    return lhs.ns < rhs.ns;
}

[[nodiscard]] constexpr bool operator<=(Duration lhs, Duration rhs) noexcept {
    return !(rhs < lhs);
}

[[nodiscard]] constexpr bool operator>(Duration lhs, Duration rhs) noexcept {
    return rhs < lhs;
}

[[nodiscard]] constexpr bool operator>=(Duration lhs, Duration rhs) noexcept {
    return !(lhs < rhs);
}

[[nodiscard]] constexpr Duration operator+(Duration lhs,
                                           Duration rhs) noexcept {
    return Duration{lhs.ns + rhs.ns};
}

[[nodiscard]] constexpr Duration operator-(Duration lhs,
                                           Duration rhs) noexcept {
    return Duration{lhs.ns - rhs.ns};
}

[[nodiscard]] constexpr Duration operator-(Duration value) noexcept {
    return Duration{-value.ns};
}

constexpr Duration &operator+=(Duration &lhs, Duration rhs) noexcept {
    lhs.ns += rhs.ns;
    return lhs;
}

constexpr Duration &operator-=(Duration &lhs, Duration rhs) noexcept {
    lhs.ns -= rhs.ns;
    return lhs;
}

[[nodiscard]] constexpr bool operator==(TimePoint lhs, TimePoint rhs) noexcept {
    return lhs.ns == rhs.ns;
}

[[nodiscard]] constexpr bool operator!=(TimePoint lhs, TimePoint rhs) noexcept {
    return !(lhs == rhs);
}

[[nodiscard]] constexpr bool operator<(TimePoint lhs, TimePoint rhs) noexcept {
    return lhs.ns < rhs.ns;
}

[[nodiscard]] constexpr bool operator<=(TimePoint lhs, TimePoint rhs) noexcept {
    return !(rhs < lhs);
}

[[nodiscard]] constexpr bool operator>(TimePoint lhs, TimePoint rhs) noexcept {
    return rhs < lhs;
}

[[nodiscard]] constexpr bool operator>=(TimePoint lhs, TimePoint rhs) noexcept {
    return !(lhs < rhs);
}

[[nodiscard]] constexpr TimePoint operator+(TimePoint time,
                                            Duration duration) noexcept {
    return TimePoint{time.ns + duration.ns};
}

[[nodiscard]] constexpr TimePoint operator+(Duration duration,
                                            TimePoint time) noexcept {
    return time + duration;
}

[[nodiscard]] constexpr TimePoint operator-(TimePoint time,
                                            Duration duration) noexcept {
    return TimePoint{time.ns - duration.ns};
}

[[nodiscard]] constexpr Duration operator-(TimePoint lhs,
                                           TimePoint rhs) noexcept {
    return Duration{lhs.ns - rhs.ns};
}

constexpr TimePoint &operator+=(TimePoint &time, Duration duration) noexcept {
    time.ns += duration.ns;
    return time;
}

constexpr TimePoint &operator-=(TimePoint &time, Duration duration) noexcept {
    time.ns -= duration.ns;
    return time;
}

class Clock {
public:
    virtual ~Clock() = default;

    [[nodiscard]] virtual TimePoint now() const noexcept = 0;

    // 外部推进的逻辑时钟在时间变化后需要显式唤醒 Scheduler。
    [[nodiscard]] virtual bool requires_clock_notification() const noexcept {
        return false;
    }
};

// Linux 实机使用的单调时钟，不代表 Unix 时间。
class SteadyClock final : public Clock {
public:
    [[nodiscard]] TimePoint now() const noexcept override;
};

// 仿真和单元测试显式推进时间，拒绝向过去回退。
class MockClock final : public Clock {
public:
    explicit MockClock(TimePoint initial = {}) noexcept : now_ns_(initial.ns) {}

    [[nodiscard]] TimePoint now() const noexcept override {
        return TimePoint{now_ns_.load(std::memory_order_relaxed)};
    }

    [[nodiscard]] bool requires_clock_notification() const noexcept override {
        return true;
    }

    // set 表示将时钟设置为指定时间点，返回是否成功
    [[nodiscard]] bool set(TimePoint value) noexcept {
        TimeRep observed = now_ns_.load(std::memory_order_relaxed);
        while (value.ns >= observed) {
            if (now_ns_.compare_exchange_weak(observed, value.ns,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    }

    // advance 表示向前推进指定时间间隔，返回是否成功
    [[nodiscard]] bool advance(Duration delta) noexcept {
        if (delta.ns < 0) {
            return false;
        }
        now_ns_.fetch_add(delta.ns, std::memory_order_relaxed);
        return true;
    }

private:
    std::atomic<TimeRep> now_ns_;
};

} // namespace uav_nav
