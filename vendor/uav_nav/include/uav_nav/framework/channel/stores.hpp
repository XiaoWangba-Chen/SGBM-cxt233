#pragma once

#include <cstddef>

#include "uav_nav/core/data/current_object.hpp"
#include "uav_nav/core/data/latest_value.hpp"
#include "uav_nav/core/data/request_mailbox.hpp"
#include "uav_nav/core/data/ring_buffer.hpp"
#include "uav_nav/framework/uav/types.hpp"

namespace uav_nav::framework {

// V0.1 固定保存约 5 秒的 200 Hz IMU 历史，后续按目标硬件调整。
inline constexpr std::size_t kImuBufferCapacity = 1024;

using ImuBuffer = ::uav_nav::RingBuffer<ImuSample, kImuBufferCapacity>;
using StateStore = ::uav_nav::LatestValue<State>;
using TrajectoryRequestMailbox =
    ::uav_nav::LatestRequestMailbox<TrajectoryRequest>;
using CurrentTrajectory = ::uav_nav::CurrentObject<Trajectory>;
using FlightSetpointStore = ::uav_nav::LatestValue<FlightSetpoint>;

} // namespace uav_nav::framework

// 兼容 V0.1 的领域 Store 名称；新代码应包含 framework/channel/stores.hpp。
namespace uav_nav {

inline constexpr std::size_t kImuBufferCapacity = framework::kImuBufferCapacity;
using framework::CurrentTrajectory;
using framework::FlightSetpointStore;
using framework::ImuBuffer;
using framework::StateStore;
using framework::TrajectoryRequestMailbox;

} // namespace uav_nav
