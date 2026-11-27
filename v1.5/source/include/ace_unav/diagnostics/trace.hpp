#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string_view>

namespace ace_unav::diagnostics {

// All ace_unav components use this process-wide boundary for structured trace
// lines. A function-local static in an inline function denotes one mutex across
// translation units, so a complete line cannot interleave with another
// ace_unav component's line.
inline std::mutex &trace_mutex() {

    static std::mutex mutex;
    return mutex;
}

// 逐帧/逐 tick 的传感器与规划器 trace 占验收日志约 92% 的字节量（Phase 9.4 实测
// 18.6 MB 中 planner/stereo/depth/map 四类的合计），而 §19 的若干判据要靠数这些行
// 复核，所以默认仍是全量输出。设 ACE_UNAV_TRACE=summary 才丢弃这类行，只留决策行
// （nav_trace / goal_manager_trace / guard）与末尾汇总。
inline bool trace_summary_only() {

    static const bool summary_only = [] {
        const char *value = std::getenv("ACE_UNAV_TRACE");
        return value != nullptr && std::string_view{value} == "summary";
    }();
    return summary_only;
}

[[nodiscard]] inline bool is_chatty_trace(std::string_view line) {

    static constexpr std::string_view kChattyPrefixes[] = {
        "stereo_depth_trace",        "depth_integrator_trace", "map_owner_trace",
        "ace_unav_phase9_4_planner", "ace_unav_phase9_4_map",
    };
    for (const std::string_view prefix : kChattyPrefixes) {
        if (line.size() > prefix.size() && line.compare(0, prefix.size(), prefix) == 0 &&
            line[prefix.size()] == ' ') {
            return true;
        }
    }
    return false;
}

// 被丢弃的行数必须自己留证据，否则"没有逐帧行"既可能是精简也可能是链路没跑。
inline std::atomic<std::uint64_t> &suppressed_trace_count() {

    static std::atomic<std::uint64_t> count{0};
    return count;
}

[[nodiscard]] inline std::uint64_t suppressed_trace_count_value() {

    return suppressed_trace_count().load(std::memory_order_relaxed);
}

inline void trace_line(std::string_view line) {

    if (trace_summary_only() && is_chatty_trace(line)) {
        
        suppressed_trace_count().fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // 单次 fwrite 避免分段 operator<<；进程级锁把所有 ace_unav 组件的完整行
    // 放在同一个同步边界内。chatty 行不主动 flush；决策行主动落盘，以保留
    // 故障处置证据。
    std::lock_guard<std::mutex> lock{trace_mutex()};
    (void)std::fwrite(line.data(), sizeof(char), line.size(), stdout);
    if (!is_chatty_trace(line)) {
        
        (void)std::fflush(stdout);
    }
}

inline void error_line(std::string_view line) {

    std::lock_guard<std::mutex> lock{trace_mutex()};
    (void)std::fwrite(line.data(), sizeof(char), line.size(), stderr);
    (void)std::fflush(stderr);
}

} // namespace ace_unav::diagnostics
