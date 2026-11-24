#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "uav_nav/core/data/sequence.hpp"
#include "uav_nav/core/time/time.hpp"

namespace uav_nav {

// 环形缓冲区的推送结果
enum class RingBufferPushResult {
    Inserted,        // 正常插入
    OverwroteOldest, // 满了，覆盖最旧数据
    Duplicate,       // 重复数据
    OutOfOrder,      // 乱序数据
};

struct RingBufferStats {
    std::uint64_t version{0};
    std::uint64_t accepted_count{0};
    std::uint64_t read_count{0};
    std::uint64_t overwrite_count{0};
    std::uint64_t duplicate_count{0};
    std::uint64_t out_of_order_count{0};
    Sequence last_sequence{0};
    TimePoint last_sample_time{};
    TimePoint last_publish_time{};
    std::size_t size{0};
    bool has_data{false};
};

// 固定容量时间序列；T 需要提供 sequence 和 time 字段。
template <typename T, std::size_t Capacity> // Capacity 表示多槽容量
class RingBuffer {
    static_assert(Capacity > 0,
                  "RingBuffer capacity must be greater than zero");

public:
    [[nodiscard]] RingBufferPushResult push(T value) {
        // 默认以 value 的时间戳作为时间点推进容器
        const TimePoint published_at = value.time;
        return push(std::move(value), published_at);
    }

    [[nodiscard]] RingBufferPushResult push(T value, TimePoint published_at) {
        std::lock_guard<std::mutex> lock(mutex_);

        // 检查是否有最后一个样本，用于判断重复和乱序
        if (has_last_) {
            if (value.sequence == last_sequence_) {
                ++duplicate_count_;
                return RingBufferPushResult::Duplicate;
            }
            if (value.sequence < last_sequence_ ||
                value.time < last_sample_time_) {
                ++out_of_order_count_;
                return RingBufferPushResult::OutOfOrder;
            }
        }

        const Sequence sequence = value.sequence;
        const TimePoint sample_time = value.time;
        const bool overwrites = size_ == Capacity; // 是否覆盖最旧数据
        const std::size_t write_index =
            overwrites ? head_ : (head_ + size_) % Capacity;

        slots_[write_index].emplace(std::move(value));
        if (overwrites) {
            head_ = (head_ + 1) % Capacity;
            ++overwrite_count_;
        } else {
            ++size_;
        }

        has_last_ = true;
        last_sequence_ = sequence;
        last_sample_time_ = sample_time;
        last_publish_time_ = published_at;
        ++version_;
        ++accepted_count_;

        return overwrites ? RingBufferPushResult::OverwroteOldest
                          : RingBufferPushResult::Inserted;
    }

    // 基本返回副本的原因是环形缓冲区容易被频繁 push 覆盖旧数据导致引用失效
    [[nodiscard]] std::optional<T> oldest() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (size_ == 0) {
            return std::nullopt;
        }
        ++read_count_;
        return slots_[head_];
    }

    [[nodiscard]] std::optional<T> latest() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (size_ == 0) {
            return std::nullopt;
        }
        const std::size_t index = (head_ + size_ - 1) % Capacity;
        ++read_count_;
        return slots_[index];
    }

    [[nodiscard]] std::vector<T> snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<T> result;
        result.reserve(size_);
        for (std::size_t logical_index = 0; logical_index < size_;
             ++logical_index) {
            result.push_back(*slots_[physical_index(logical_index)]);
        }
        ++read_count_;
        return result;
    }

    // 从指定的 sequence 开始读取，返回包含该 sequence 之后所有样本的快照
    [[nodiscard]] std::vector<T> read_after(Sequence sequence_exclusive) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<T> result;
        result.reserve(size_);
        for (std::size_t logical_index = 0; logical_index < size_;
             ++logical_index) {
            const T &value = *slots_[physical_index(logical_index)];
            if (value.sequence > sequence_exclusive) {
                result.push_back(value);
            }
        }
        ++read_count_;
        return result;
    }

    [[nodiscard]] std::vector<T>
    read_sequence_range(Sequence first_inclusive,
                        Sequence last_inclusive) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<T> result;
        if (last_inclusive < first_inclusive) {
            ++read_count_;
            return result;
        }

        result.reserve(size_);
        for (std::size_t logical_index = 0; logical_index < size_;
             ++logical_index) {
            const T &value = *slots_[physical_index(logical_index)];
            if (value.sequence >= first_inclusive &&
                value.sequence <= last_inclusive) {
                result.push_back(value);
            }
        }
        ++read_count_;
        return result;
    }

    // 对应 t_after < t_i <= t_through 的时间窗口。
    [[nodiscard]] std::vector<T>
    read_time_range(TimePoint after_exclusive,
                    TimePoint through_inclusive) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<T> result;
        if (through_inclusive < after_exclusive) {
            ++read_count_;
            return result;
        }

        result.reserve(size_);
        for (std::size_t logical_index = 0; logical_index < size_;
             ++logical_index) {
            const T &value = *slots_[physical_index(logical_index)];
            if (value.time > after_exclusive &&
                value.time <= through_inclusive) {
                result.push_back(value);
            }
        }
        ++read_count_;
        return result;
    }

    [[nodiscard]] std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return size_;
    }

    [[nodiscard]] static constexpr std::size_t capacity() noexcept {
        return Capacity;
    }

    [[nodiscard]] bool empty() const { return size() == 0; }

    [[nodiscard]] RingBufferStats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return RingBufferStats{
            version_,           accepted_count_,
            read_count_,        overwrite_count_,
            duplicate_count_,   out_of_order_count_,
            last_sequence_,     last_sample_time_,
            last_publish_time_, size_,
            has_last_,
        };
    }

private:
    // 将逻辑索引转换为物理索引，用于访问环形缓冲区中的数据
    [[nodiscard]] std::size_t
    physical_index(std::size_t logical_index) const noexcept {
        return (head_ + logical_index) % Capacity;
    }

    mutable std::mutex mutex_;
    std::array<std::optional<T>, Capacity> slots_{};
    std::size_t head_{0};
    std::size_t size_{0};
    bool has_last_{false};
    Sequence last_sequence_{0};
    TimePoint last_sample_time_{};
    TimePoint last_publish_time_{};
    std::uint64_t version_{0};
    std::uint64_t accepted_count_{0};
    mutable std::uint64_t read_count_{0};
    std::uint64_t overwrite_count_{0};
    std::uint64_t duplicate_count_{0};
    std::uint64_t out_of_order_count_{0};
};

} // namespace uav_nav
