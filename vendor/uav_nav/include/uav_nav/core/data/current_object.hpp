#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

template <typename T> class CurrentObject;

// 对外隐藏具体共享所有权实现，只提供不可变对象访问。
template <typename T> class ObjectHandle {
public:
    ObjectHandle() = default;

    [[nodiscard]] const T *get() const noexcept {
        return object_
            .get(); // get()
                    // 返回共享指针的不可变原始指针，但是不改变所有权，也不改变计数
    }

    [[nodiscard]] const T &operator*() const noexcept { return *object_; }

    [[nodiscard]] const T *operator->() const noexcept { return object_.get(); }

    [[nodiscard]] explicit operator bool() const noexcept {
        return static_cast<bool>(object_); // true 则表示指向某个对象
    }

private:
    explicit ObjectHandle(std::shared_ptr<const T> object) noexcept
        : object_(std::move(object)) {}

    std::shared_ptr<const T>
        object_; // 意味着该对象仅能使用 const 成员函数，也不可修改

    template <typename> friend class CurrentObject;
};

// CurrentObjectStats
// 存储当前对象的统计信息，包括版本、发布计数、读取计数、替换计数和最后发布时间
struct CurrentObjectStats {
    std::uint64_t version{0};
    std::uint64_t publish_count{0};
    std::uint64_t read_count{0};
    std::uint64_t replacement_count{0};
    TimePoint last_publish_time{};
    bool has_value{false};
};

// CurrentObjectSnapshot 存储当前对象的快照，包括对象句柄、版本和发布时间
template <typename T> struct CurrentObjectSnapshot {
    ObjectHandle<T> object;
    std::uint64_t version{0};
    TimePoint published_at{};
};

// CurrentObject 是一个泛型类，用于管理当前对象的创建、替换、发布和读取
template <typename T> class CurrentObject {
public:
    using Snapshot = CurrentObjectSnapshot<T>;

    // 创建不可变对象
    [[nodiscard]] std::uint64_t publish(T value, TimePoint published_at) {
        auto immutable = std::make_shared<const T>(std::move(value));

        std::lock_guard<std::mutex> lock(mutex_);
        if (current_) {
            // 非初次，为替换
            ++replacement_count_;
        }
        current_ = std::move(immutable);
        ++version_;
        ++publish_count_;
        last_publish_time_ = published_at;
        return version_;
    }

    // 读取当前对象的快照并返回
    [[nodiscard]] std::optional<Snapshot> read() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!current_) {
            return std::nullopt;
        }

        Snapshot snapshot{
            ObjectHandle<T>{current_}, // 复制 shared_ptr 而非 std::move
                                       // 也非直接复制整个对象
            version_,
            last_publish_time_,
        };
        ++read_count_;
        return snapshot;
    }

    // 获取当前对象的统计信息
    [[nodiscard]] CurrentObjectStats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return CurrentObjectStats{
            version_,           publish_count_,     read_count_,
            replacement_count_, last_publish_time_, static_cast<bool>(current_),
        };
    }

private:
    mutable std::mutex mutex_;
    std::shared_ptr<const T> current_;
    std::uint64_t version_{0};
    std::uint64_t publish_count_{0};
    mutable std::uint64_t read_count_{0};
    std::uint64_t replacement_count_{0};
    TimePoint last_publish_time_{};
};

} // namespace uav_nav
