#pragma once

#include <cstddef>
#include <cstdint>

#include "uav_nav/framework/uav/types.hpp"

namespace uav_nav::framework {

using MapRevision = std::uint64_t;

// V0.4.0 的导航地图统一使用 ENU 世界坐标系。
enum class FrameId : std::uint8_t {
    Enu,
};

enum class SpatialState : std::uint8_t {
    Occupied,
    Free,
    Unknown,
};

enum class MapReadStatus : std::uint8_t {
    Available,
    Unavailable,
};

struct MapQueryResult {
        MapReadStatus status{MapReadStatus::Unavailable};
        // 仅当 status == Available 时，state 才表示有效的空间知识。
        SpatialState state{SpatialState::Unknown};

        [[nodiscard]] constexpr bool available() const noexcept {
            return status == MapReadStatus::Available;
        }

        [[nodiscard]] static constexpr MapQueryResult
        available_state(SpatialState state) noexcept {
            return MapQueryResult{MapReadStatus::Available, state};
        }

        [[nodiscard]] static constexpr MapQueryResult unavailable() noexcept {
            return MapQueryResult{};
        }
};

// MapReadView 是 Provider 对外提供的只读地图语义。Provider 负责保证该
// 引用在所有已绑定 Port 的生命周期内有效，并在内部处理自己的存储与同步。
class MapReadView {
    public:
        virtual ~MapReadView() = default;

        [[nodiscard]] virtual MapRevision revision() const noexcept = 0;

        // 查询位置使用 ENU 世界坐标系，单位为米。
        [[nodiscard]] virtual MapQueryResult
        state_at(Vector3 position_enu_m) const noexcept = 0;

        [[nodiscard]] constexpr FrameId frame() const noexcept {
            return FrameId::Enu;
        }
};

// KnownObstacleReadView 只描述可供显示的已知障碍物语义（V0.4.0 阶段 2 的
// Rerun 显示消费者），不反向规定 Map Provider 的内部存储，也不进入 UAV 主
// 数据流。需要显示边界形状时再扩展，当前只提供显示所需的中心点序列。
class KnownObstacleReadView {
    public:
        virtual ~KnownObstacleReadView() = default;

        [[nodiscard]] virtual std::size_t obstacle_count() const noexcept = 0;

        // 返回 ENU 世界系中的障碍物中心，单位为米；index 必须小于
        // obstacle_count()，越界属于调用方契约破坏。
        [[nodiscard]] virtual Vector3
        obstacle_center(std::size_t index) const noexcept = 0;
};

} // namespace uav_nav::framework
