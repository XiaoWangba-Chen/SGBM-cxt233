#pragma once

#include <cstdint>
#include <string_view>
#include <typeindex>

#include "uav_nav/framework/channel/stores.hpp"
#include "uav_nav/framework/map/map_read.hpp"

namespace uav_nav::framework {

enum class ChannelId : std::uint8_t {
    Imu = 1,
    State = 2,
    TrajectoryRequest = 3,
    Trajectory = 4,
    FlightSetpoint = 5,
    NavigationMap = 6,
};

enum class ChannelStorage : std::uint8_t {
    History,
    LatestValue,
    LatestRequest,
    CurrentObject,
    ReadView,
};

enum class ChannelAccess : std::uint8_t {
    SingleWriterMultipleReader,
    LatestRequestWins,
    SingleWriterSingleReader,
    ReadOnlyMultipleReader,
};

// ChannelTypeInfo 是启动期连接验证使用的运行时契约快照。
// 它不参与高频数据路径，也不构成运行期 Topic Registry。
struct ChannelTypeInfo {
    ChannelId id{ChannelId::Imu};
    std::string_view name{};
    std::type_index value_type{typeid(void)};
    std::type_index container_type{typeid(void)};
    ChannelStorage storage{ChannelStorage::History};
    ChannelAccess access{ChannelAccess::SingleWriterMultipleReader};
};

// Channel 是启动组装阶段使用的编译期契约，不是运行期 Topic Registry。
// 这里表示 Channel 是一个模板，接受一个 ChannelId 的枚举值作为模板参数
template <ChannelId Id> struct Channel;

// 全特化，template <>
// 表示不再需要多的未定变量类型，但又表示它是含有未定变量类型的
template <> struct Channel<ChannelId::Imu> {
    // 用 using 实现类似常量属性变量的功能
    using value_type = ImuSample;     // 数据类型
    using container_type = ImuBuffer; // 容器类想

    static constexpr ChannelId id = ChannelId::Imu;
    static constexpr std::string_view name = "imu";
    static constexpr ChannelStorage storage =
        ChannelStorage::History; // 存储策略
    static constexpr ChannelAccess access =
        ChannelAccess::SingleWriterMultipleReader; // 读写权限 - 单写多读
};

template <> struct Channel<ChannelId::State> {
    using value_type = State;
    using container_type = StateStore;

    static constexpr ChannelId id = ChannelId::State;
    static constexpr std::string_view name = "state";
    static constexpr ChannelStorage storage = ChannelStorage::LatestValue;
    static constexpr ChannelAccess access =
        ChannelAccess::SingleWriterMultipleReader;
};

template <> struct Channel<ChannelId::TrajectoryRequest> {
    using value_type = TrajectoryRequest;
    using container_type = TrajectoryRequestMailbox;

    static constexpr ChannelId id = ChannelId::TrajectoryRequest;
    static constexpr std::string_view name = "trajectory_request";
    static constexpr ChannelStorage storage = ChannelStorage::LatestRequest;
    static constexpr ChannelAccess access = ChannelAccess::LatestRequestWins;
};

template <> struct Channel<ChannelId::Trajectory> {
    using value_type = Trajectory;
    using container_type = CurrentTrajectory;

    static constexpr ChannelId id = ChannelId::Trajectory;
    static constexpr std::string_view name = "trajectory";
    static constexpr ChannelStorage storage = ChannelStorage::CurrentObject;
    static constexpr ChannelAccess access =
        ChannelAccess::SingleWriterMultipleReader;
};

template <> struct Channel<ChannelId::FlightSetpoint> {
    using value_type = FlightSetpoint;
    using container_type = FlightSetpointStore;

    static constexpr ChannelId id = ChannelId::FlightSetpoint;
    static constexpr std::string_view name = "flight_setpoint";
    static constexpr ChannelStorage storage = ChannelStorage::LatestValue;
    static constexpr ChannelAccess access =
        ChannelAccess::SingleWriterSingleReader;
};

template <> struct Channel<ChannelId::NavigationMap> {
    using value_type = MapQueryResult;
    using container_type = MapReadView;

    static constexpr ChannelId id = ChannelId::NavigationMap;
    static constexpr std::string_view name = "navigation_map";
    static constexpr ChannelStorage storage = ChannelStorage::ReadView;
    static constexpr ChannelAccess access =
        ChannelAccess::ReadOnlyMultipleReader;
};

using ImuChannel = Channel<ChannelId::Imu>;
using StateChannel = Channel<ChannelId::State>;
using TrajectoryRequestChannel = Channel<ChannelId::TrajectoryRequest>;
using TrajectoryChannel = Channel<ChannelId::Trajectory>;
using FlightSetpointChannel = Channel<ChannelId::FlightSetpoint>;
using MapReadChannel = Channel<ChannelId::NavigationMap>;

template <typename Channel>
[[nodiscard]] inline ChannelTypeInfo channel_type_info() noexcept {
    return ChannelTypeInfo{
        Channel::id,
        Channel::name,
        std::type_index(typeid(typename Channel::value_type)),
        std::type_index(typeid(typename Channel::container_type)),
        Channel::storage,
        Channel::access,
    };
}

} // namespace uav_nav::framework
