#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "uav_nav/core/data/sequence.hpp"
#include "uav_nav/core/time/time.hpp"

namespace uav_nav::framework {

using ::uav_nav::Duration;
using ::uav_nav::Sequence;
using ::uav_nav::TimePoint;

using RequestId = std::uint64_t;
using TrajectoryId = std::uint64_t;

struct Vector3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

struct Quaternion {
    double w{1.0};
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

// ImuSample 是 IMU 历史 Channel 中的一条采样。线加速度和角速度均在机体系表达，
// 单位分别为 m/s^2 和 rad/s；时间必须先转换到框架统一的单调时间轴。
struct ImuSample {
    Sequence sequence{0};
    TimePoint time{};
    Vector3 linear_acceleration{};
    Vector3 angular_velocity{};
};

// State 是由估计模块发布的最新状态快照。位置和线速度使用 ENU 世界系，单位分别为
// m 和 m/s；orientation 是 Hamilton 顺序 (w,x,y,z) 的机体系到 ENU 世界系旋转；
// angular_velocity 使用机体系 rad/s。
struct State {
    Sequence sequence{0};
    TimePoint time{};
    Vector3 position{};
    Quaternion orientation{};
    Vector3 linear_velocity{};
    Vector3 angular_velocity{};
};

// 只填写本次任务实际要求满足的终点约束；运动字段沿用 State 的 ENU/SI 约定。
struct GoalConstraint {
    std::optional<Vector3> position{};
    std::optional<Vector3> linear_velocity{};
    std::optional<Quaternion> orientation{};
    std::optional<bool> stop_at_goal{};
};

struct RequestMetadata {
    std::uint32_t source_id{0};
    std::uint32_t flags{0};
};

struct TrajectoryRequest {
    RequestId request_id{0};
    TimePoint request_time{};
    GoalConstraint goal{};
    RequestMetadata metadata{};
};

// 轨迹运动量使用 ENU 世界系；位置、速度和加速度采用 m、m/s 和 m/s^2，yaw 为
// 绕 ENU +Z 轴的 rad。
struct TrajectoryPoint {
    Sequence sequence{0};
    TimePoint time{};
    Vector3 position{};
    Vector3 linear_velocity{};
    Vector3 linear_acceleration{};
    double yaw{0.0};
};

struct Trajectory {
    TrajectoryId trajectory_id{0};
    RequestId source_request_id{0};
    TimePoint generated_at{};
    TimePoint start_time{};
    Duration duration{};
    State start_state_snapshot{};
    std::vector<TrajectoryPoint> reference_points{};
};

// PX4/仿真 Adapter 的当前参考状态点，沿用 TrajectoryPoint 的 ENU/SI 约定。
struct FlightSetpoint {
    Sequence sequence{0};
    TimePoint time{};
    TrajectoryId source_trajectory_id{0};
    Vector3 position_reference{};
    Vector3 velocity_reference{};
    Vector3 acceleration_reference{};
    double yaw_reference{0.0};
};

} // namespace uav_nav::framework

// V0.1 兼容名字：旧用户代码仍可使用 uav_nav::State 等名称；实际定义只
// 保留在框架契约层。
namespace uav_nav {

using framework::FlightSetpoint;
using framework::GoalConstraint;
using framework::ImuSample;
using framework::Quaternion;
using framework::RequestId;
using framework::RequestMetadata;
using framework::State;
using framework::Trajectory;
using framework::TrajectoryId;
using framework::TrajectoryPoint;
using framework::TrajectoryRequest;
using framework::Vector3;

} // namespace uav_nav
