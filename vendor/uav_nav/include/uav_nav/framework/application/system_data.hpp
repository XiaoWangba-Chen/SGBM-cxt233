#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <type_traits>

#include "uav_nav/framework/channel/channel.hpp"
#include "uav_nav/framework/channel/stores.hpp"
#include "uav_nav/framework/port/bindings.hpp"

namespace uav_nav::framework {

// SystemData 是应用级数据 Owner。
//
// 它只保存当前 V0.1 主链需要的标准 Container，不提供运行期字符串查找
// 或动态 Channel Registry。declare/get 都发生在启动组装阶段，运行阶段由
// 已连接的 Port 直接访问这些对象。
class SystemData {
    public:
        SystemData() = default;

        template <typename Channel> void declare() noexcept {
            declared_[channel_index<Channel>()] = true;
        }

        void declare_standard_channels() noexcept {
            declare<ImuChannel>();
            declare<StateChannel>();
            declare<TrajectoryRequestChannel>();
            declare<TrajectoryChannel>();
            declare<FlightSetpointChannel>();
        }

        template <typename Channel>
        [[nodiscard]] bool is_declared() const noexcept {
            return declared_[channel_index<Channel>()];
        }

        [[nodiscard]] bool all_standard_channels_declared() const noexcept {
            for (const bool declared : declared_) {
                if (!declared) {
                    return false;
                }
            }
            return true;
        }

        template <typename Channel>
        [[nodiscard]] typename Channel::container_type &get() {
            ensure_declared<Channel>();
            if constexpr (std::is_same_v<Channel, ImuChannel>) {
                return imu_;
            } else if constexpr (std::is_same_v<Channel, StateChannel>) {
                return state_;
            } else if constexpr (std::is_same_v<Channel,
                                                TrajectoryRequestChannel>) {
                return trajectory_request_;
            } else if constexpr (std::is_same_v<Channel, TrajectoryChannel>) {
                return trajectory_;
            } else if constexpr (std::is_same_v<Channel, FlightSetpointChannel>) {
                return flight_setpoint_;
            } else {
                static_assert(dependent_false<Channel>,
                            "SystemData does not own this Channel");
            }
        }

        template <typename Channel>
        [[nodiscard]] const typename Channel::container_type &get() const {
            ensure_declared<Channel>();
            if constexpr (std::is_same_v<Channel, ImuChannel>) {
                return imu_;
            } else if constexpr (std::is_same_v<Channel, StateChannel>) {
                return state_;
            } else if constexpr (std::is_same_v<Channel,
                                                TrajectoryRequestChannel>) {
                return trajectory_request_;
            } else if constexpr (std::is_same_v<Channel, TrajectoryChannel>) {
                return trajectory_;
            } else if constexpr (std::is_same_v<Channel, FlightSetpointChannel>) {
                return flight_setpoint_;
            } else {
                static_assert(dependent_false<Channel>,
                            "SystemData does not own this Channel");
            }
        }

        [[nodiscard]] ImuBuffer &imu() { return get<ImuChannel>(); }
        [[nodiscard]] StateStore &state() { return get<StateChannel>(); }
        [[nodiscard]] TrajectoryRequestMailbox &trajectory_request() {
            return get<TrajectoryRequestChannel>();
        }
        [[nodiscard]] CurrentTrajectory &trajectory() {
            return get<TrajectoryChannel>();
        }
        [[nodiscard]] FlightSetpointStore &flight_setpoint() {
            return get<FlightSetpointChannel>();
        }

        [[nodiscard]] const ImuBuffer &imu() const { return get<ImuChannel>(); }
        [[nodiscard]] const StateStore &state() const {
            return get<StateChannel>();
        }
        [[nodiscard]] const TrajectoryRequestMailbox &trajectory_request() const {
            return get<TrajectoryRequestChannel>();
        }
        [[nodiscard]] const CurrentTrajectory &trajectory() const {
            return get<TrajectoryChannel>();
        }
        [[nodiscard]] const FlightSetpointStore &flight_setpoint() const {
            return get<FlightSetpointChannel>();
        }

        // 只在 UavApplication 配置阶段调用；绑定成功后不再访问本函数。
        [[nodiscard]] bool register_declared_channels(PortBindingTable &bindings) {
            bool registered = true;
            if (is_declared<ImuChannel>()) {
                registered &= bindings.register_channel<ImuChannel>(imu_);
            }
            if (is_declared<StateChannel>()) {
                registered &= bindings.register_channel<StateChannel>(state_);
            }
            if (is_declared<TrajectoryRequestChannel>()) {
                registered &= bindings.register_channel<TrajectoryRequestChannel>(
                    trajectory_request_);
            }
            if (is_declared<TrajectoryChannel>()) {
                registered &=
                    bindings.register_channel<TrajectoryChannel>(trajectory_);
            }
            if (is_declared<FlightSetpointChannel>()) {
                registered &= bindings.register_channel<FlightSetpointChannel>(
                    flight_setpoint_);
            }
            return registered;
        }

    private:
        template <typename> static constexpr bool dependent_false = false;

        template <typename Channel>
        [[nodiscard]] static constexpr std::size_t channel_index() {
            if constexpr (std::is_same_v<Channel, ImuChannel>) {
                return 0;
            } else if constexpr (std::is_same_v<Channel, StateChannel>) {
                return 1;
            } else if constexpr (std::is_same_v<Channel,
                                                TrajectoryRequestChannel>) {
                return 2;
            } else if constexpr (std::is_same_v<Channel, TrajectoryChannel>) {
                return 3;
            } else if constexpr (std::is_same_v<Channel, FlightSetpointChannel>) {
                return 4;
            } else {
                static_assert(dependent_false<Channel>,
                            "SystemData does not support this Channel");
            }
        }

        template <typename Channel> void ensure_declared() const {
            assert(is_declared<Channel>());
        }

        std::array<bool, 5> declared_{false, false, false, false, false};
        ImuBuffer imu_;
        StateStore state_;
        TrajectoryRequestMailbox trajectory_request_;
        CurrentTrajectory trajectory_;
        FlightSetpointStore flight_setpoint_;
};

} // namespace uav_nav::framework
