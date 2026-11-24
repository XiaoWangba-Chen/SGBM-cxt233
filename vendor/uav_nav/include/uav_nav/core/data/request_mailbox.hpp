#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

struct RequestMailboxStats {
    std::uint64_t latest_version{0};
    std::uint64_t last_consumed_version{0};
    std::uint64_t publish_count{0};
    std::uint64_t consume_count{0};
    std::uint64_t superseded_count{0};
    TimePoint last_publish_time{};
    bool has_pending{false};
};

template <typename T> struct RequestMailboxSnapshot {
    T value;
    std::uint64_t version{0};
    TimePoint published_at{};
};

// 单槽请求邮箱：处理中到达的多个新请求只保留最新一个，读取后销毁
template <typename T> class LatestRequestMailbox {
public:
    using Snapshot = RequestMailboxSnapshot<T>;

    [[nodiscard]] std::uint64_t publish(T value, TimePoint published_at) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_.has_value()) {
            ++superseded_count_;
        }

        pending_.emplace(std::move(value));
        ++latest_version_;
        ++publish_count_;
        pending_version_ = latest_version_;
        last_publish_time_ = published_at;
        return latest_version_;
    }

    [[nodiscard]] std::optional<Snapshot> take_latest() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!pending_.has_value()) {
            return std::nullopt;
        }

        Snapshot snapshot{
            std::move(*pending_),
            pending_version_,
            last_publish_time_,
        };
        pending_.reset(); // 销毁剩余对象
        last_consumed_version_ = pending_version_;
        ++consume_count_;
        return snapshot;
    }

    [[nodiscard]] RequestMailboxStats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return RequestMailboxStats{
            latest_version_,      last_consumed_version_, publish_count_,
            consume_count_,       superseded_count_,      last_publish_time_,
            pending_.has_value(),
        };
    }

private:
    mutable std::mutex mutex_;
    std::optional<T> pending_;
    std::uint64_t latest_version_{0};
    std::uint64_t pending_version_{0};
    std::uint64_t last_consumed_version_{0};
    std::uint64_t publish_count_{0};
    std::uint64_t consume_count_{0};
    std::uint64_t superseded_count_{0};
    TimePoint last_publish_time_{};
};

} // namespace uav_nav
