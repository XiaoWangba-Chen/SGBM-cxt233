#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

struct LatestValueStats {
    std::uint64_t version{0};
    std::uint64_t publish_count{0};
    std::uint64_t read_count{0};
    std::uint64_t overwrite_count{0};
    TimePoint last_publish_time{};
    bool has_value{false};
};

template <typename T> struct LatestValueSnapshot {
    T value;
    std::uint64_t version{0};
    TimePoint published_at{};
};

// 单 Writer、多 Reader；Reader 始终取得完整的小对象快照。
template <typename T> class LatestValue {
public:
    using Snapshot = LatestValueSnapshot<T>;

    // 创建新 LatestValue 实例
    [[nodiscard]] std::uint64_t publish(T value, TimePoint published_at) {
        std::lock_guard<std::mutex> lock(mutex_);

        if (value_.has_value()) {
            ++overwrite_count_; // 覆盖计数
        }
        value_.emplace(std::move(value)); // emplace 表示在容器内构造新内存空间
        ++version_;
        ++publish_count_;
        last_publish_time_ = published_at;
        return version_;
    }

    // 读取最新值
    [[nodiscard]] std::optional<Snapshot> read() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!value_.has_value()) {
            return std::nullopt;
        }

        Snapshot snapshot{*value_, version_, last_publish_time_};
        ++read_count_;
        return snapshot;
    }

    // 获取当前对象的统计信息
    [[nodiscard]] LatestValueStats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return LatestValueStats{
            version_,         publish_count_,     read_count_,
            overwrite_count_, last_publish_time_, value_.has_value(),
        };
    }

private:
    mutable std::mutex mutex_;
    std::optional<T> value_;
    std::uint64_t version_{0};
    std::uint64_t publish_count_{0};
    mutable std::uint64_t read_count_{0};
    std::uint64_t overwrite_count_{0};
    TimePoint last_publish_time_{};
};

} // namespace uav_nav
