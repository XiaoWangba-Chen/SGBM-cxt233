#pragma once

#include <cassert>
#include <cstdint>
#include <utility>

#include "uav_nav/core/data/sequence.hpp"
#include "uav_nav/core/time/time.hpp"
#include "uav_nav/framework/channel/channel.hpp"

namespace uav_nav::framework {

class PortBindingTable;

enum class PortBindStatus : std::uint8_t {
    Bound,              // 通道绑定成功。
    MissingChannel,     // 通道缺失。例：想绑 Imu 通道，但组装时从未注册过 Imu 容器。
    DuplicateChannel,   // 通道重复。例：Imu 容器在 PortBindingTable 里注册了两次。
    AlreadyBound,       // 通道已绑定。例：同一个 ReadPort 被 connect 了两次。
    ChannelMismatch,    // 通道不匹配。例：声明端口绑 Imu，实际连接的却是 State。
    TypeMismatch,       // 类型不匹配。例：期望容器 ImuBuffer，实际容器是 StateStore。
    StorageMismatch,    // 存储不匹配。例：期望 History 语义，实际通道是 LatestValue。
    AccessMismatch,     // 访问不匹配。例：期望单写多读，实际通道声明为单写单读。
    DuplicateWriter,    // 重复写入。例：State 已有唯一 Writer，第二个组件又想写。
    DuplicateReader,    // 重复读取。例：FlightSetpoint 是单写单读，已有读者再连。
    UnknownPort,        // 未知端口。例：connect_read("imu_in")，但描述里没有该端口。
};

struct PortBindResult {
    PortBindStatus status{PortBindStatus::UnknownPort};

    [[nodiscard]] constexpr bool ok() const noexcept {
        return status == PortBindStatus::Bound;
    }

    [[nodiscard]] constexpr operator bool() const noexcept { return ok(); }
};

// 依赖类型的假值，用于 SFINAE 禁用模板特化
template <typename> inline constexpr bool dependent_false_v = false;

template <typename Channel> class ReadPort {
    public:
        using channel_type = Channel;
        using value_type = typename Channel::value_type;
        using container_type = typename Channel::container_type;

        ReadPort() = default;

        [[nodiscard]] bool is_bound() const noexcept {
            return container_ != nullptr;
        }

        // template <typename C = Channel> 带默认参数的成员函数模板
        template <typename C = Channel> [[nodiscard]] auto read() const {
            static_assert(C::storage == ChannelStorage::LatestValue ||
                            C::storage == ChannelStorage::CurrentObject,
                        "read() is only available for value/object Channels");
            if constexpr (C::storage == ChannelStorage::LatestValue ||
                        C::storage == ChannelStorage::CurrentObject) {
                ensure_bound();
                return container_->read();
            }
        }

        // Read the value after a given sequence (exclusive)
        template <typename C = Channel>
        [[nodiscard]] auto read_after(Sequence sequence_exclusive) const {
            static_assert(C::storage == ChannelStorage::History,
                        "read_after() is only available for History Channels");
            if constexpr (C::storage == ChannelStorage::History) {
                ensure_bound();
                return container_->read_after(sequence_exclusive);
            }
        }

        template <typename C = Channel> [[nodiscard]] auto snapshot() const {
            static_assert(C::storage == ChannelStorage::History,
                        "snapshot() is only available for History Channels");
            if constexpr (C::storage == ChannelStorage::History) {
                ensure_bound();
                return container_->snapshot();
            }
        }

        // 读后消费
        template <typename C = Channel> [[nodiscard]] auto take_latest() {
            static_assert(C::storage == ChannelStorage::LatestRequest,
                        "take_latest() is only available for request Channels");
            if constexpr (C::storage == ChannelStorage::LatestRequest) {
                ensure_bound();
                return container_->take_latest();
            }
        }

    private:
        void ensure_bound() const {
            // 启动期 bind 成功后容器引用始终有效；未连接是组件作者错误。
            assert(container_ != nullptr && "ReadPort is not connected");
        }

        void bind(container_type &container) noexcept { container_ = &container; }

        container_type *container_{nullptr};

        friend class PortBindingTable;
};

// 地图读取是 Provider 持有的只读语义视图，不是可发布的数据快照。
template <> class ReadPort<MapReadChannel> {
    public:
        using channel_type = MapReadChannel;
        using value_type = typename MapReadChannel::value_type;
        using container_type = typename MapReadChannel::container_type;

        ReadPort() = default;

        [[nodiscard]] bool is_bound() const noexcept {
            return view_ != nullptr;
        }

        [[nodiscard]] MapRevision revision() const noexcept {
            ensure_bound();
            return view_->revision();
        }

        [[nodiscard]] FrameId frame() const noexcept {
            ensure_bound();
            return view_->frame();
        }

        [[nodiscard]] MapQueryResult
        state_at(Vector3 position_enu_m) const noexcept {
            ensure_bound();
            return view_->state_at(position_enu_m);
        }

    private:
        void ensure_bound() const {
            assert(view_ != nullptr && "MapReadPort is not connected");
        }

        void bind(container_type &view) noexcept { view_ = &view; }

        const container_type *view_{nullptr};

        friend class PortBindingTable;
};

using MapReadPort = ReadPort<MapReadChannel>;

template <typename Channel> class WritePort {
    public:
        using channel_type = Channel;
        using value_type = typename Channel::value_type;
        using container_type = typename Channel::container_type;

        WritePort() = default;

        [[nodiscard]] bool is_bound() const noexcept {
            return container_ != nullptr;
        }

        template <typename C = Channel> [[nodiscard]] auto push(value_type value) {
            static_assert(C::storage == ChannelStorage::History,
                        "push() is only available for History Channels");
            if constexpr (C::storage == ChannelStorage::History) {
                ensure_bound();
                return container_->push(std::move(value));
            }
        }

        template <typename C = Channel>
        [[nodiscard]] auto publish(value_type value, TimePoint published_at) {
            static_assert(C::storage == ChannelStorage::LatestValue ||
                            C::storage == ChannelStorage::LatestRequest ||
                            C::storage == ChannelStorage::CurrentObject,
                        "publish() is unavailable for this Channel");
            if constexpr (C::storage == ChannelStorage::LatestValue ||
                        C::storage == ChannelStorage::LatestRequest ||
                        C::storage == ChannelStorage::CurrentObject) {
                ensure_bound();
                return container_->publish(std::move(value), published_at);
            }
        }

    private:
        void ensure_bound() const {
            assert(container_ != nullptr && "WritePort is not connected");
        }

        void bind(container_type &container) noexcept { container_ = &container; }

        container_type *container_{nullptr};

        friend class PortBindingTable;
};

} // namespace uav_nav::framework
