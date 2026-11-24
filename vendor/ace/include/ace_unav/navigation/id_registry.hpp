#pragma once

// ============================================================================
// ace_unav 装配层数字 ID 的唯一注册表（通道 id / EventKey / ModuleId /
// TaskId）。
//
// 规则（以后所有改动必须遵守）：
//   1. 新增或调整上述任何数字绑定，一律先在本文件登记为具名常量，并由使用方
//      引用常量；组件头文件与装配代码不接受裸数字（测试文件内的局部探针 id
//      除外， 其作用域不越过单个 test）。
//   2. 本文件底部的 kIdRegistry 审计表 + static_assert 在编译期拒绝本仓库内的
//      重复分配；新增常量必须同步在审计表登记，否则查重不完整。
//   3. 段划分与外部占用（下表"外部占用"只能人工核对，不能编译期强制）：
//      - 通道 id：1..6 uav_nav 框架保留；64..68 unav_vio 本地；
//        70..74 ace_unav（均已冻结并落地）。
//      - EventKey：7001.. ace_unav 装配内唤醒键（仅 Port 绑定期有意义）。
//      - ModuleId：1301..1314 ace_unav 组件；8101 为 VIO 外部组件。
//      - TaskId：1201/1202 unav_ego 组件任务（外部占用）；1301.. ace_unav 任务
//        （当前使用到 1316）；8101 为 VIO 外部任务。
//        ModuleId 与 TaskId 是不同 ID 空间，允许同值（审计表按 kind
//        分别查重）。14001/14002 是仅测试用的 Module/Task 段（control_runtime_test 的隔离
//        探针），不得出现在任何产品 Assembly。
//   4. 跨仓库升级（unav_vio/unav_ego_planner 改动其本地 id）时，先更新本文件的
//      "外部占用"注释表，再决定 ace_unav 段是否需要避让。
// ============================================================================

#include <cstddef>
#include <cstdint>

#include "uav_nav/core/runtime/event_key.hpp"
#include "uav_nav/core/runtime/module.hpp"
#include "uav_nav/core/runtime/task.hpp"
#include "uav_nav/framework/channel/channel.hpp"

namespace ace_unav::navigation {

// ---- 通道 id（ace_unav 占用 70..74；框架 1..6 与 unav_vio 64..68
// 见头部注释）----
inline constexpr uav_nav::framework::ChannelId kChannelGoalCommand =
    static_cast<uav_nav::framework::ChannelId>(70);
inline constexpr uav_nav::framework::ChannelId kChannelHealthStatus =
    static_cast<uav_nav::framework::ChannelId>(71);
inline constexpr uav_nav::framework::ChannelId kChannelMapSnapshot =
    static_cast<uav_nav::framework::ChannelId>(72);
inline constexpr uav_nav::framework::ChannelId kChannelVehicleStatus =
    static_cast<uav_nav::framework::ChannelId>(73);
// Phase 9.3：RangeAltitudeAdapter -> AltitudeAgl。
inline constexpr uav_nav::framework::ChannelId kChannelAltitudeAgl =
    static_cast<uav_nav::framework::ChannelId>(74);

// ---- EventKey（装配内唤醒键）----
inline constexpr uav_nav::EventKey kGoalManagerEventKey = uav_nav::make_event_key(7001);
inline constexpr uav_nav::EventKey kNavigationWakeEventKey = uav_nav::make_event_key(7002);
inline constexpr uav_nav::EventKey kBridgeEventKey = uav_nav::make_event_key(7003);
inline constexpr uav_nav::EventKey kMapEventKey = uav_nav::make_event_key(7004);
// Phase 9.1：DepthIntegrator 的深度/位姿提交唤醒键（ADR-0010 §2/§3）。
inline constexpr uav_nav::EventKey kDepthEventKey = uav_nav::make_event_key(7005);
// Phase 9.3：RangeSample 单槽提交唤醒 RangeAltitudeAdapter。
inline constexpr uav_nav::EventKey kRangeAltitudeEventKey = uav_nav::make_event_key(7006);
// Phase 8.2：companion 采集任务唤醒薄 VIO 入口（无隐藏线程；源未到则不注册）。
inline constexpr uav_nav::EventKey kVioSensorIngressEventKey = uav_nav::make_event_key(7007);
// Phase 8.3：地面/系留外参与时间同步校验（只读，不进控制环）。
inline constexpr uav_nav::EventKey kExtrinsicsTimeCheckEventKey = uav_nav::make_event_key(7008);
// ---- ModuleId（ace_unav 组件）----
inline constexpr uav_nav::ModuleId kModuleGoalManager = 1301;
inline constexpr uav_nav::ModuleId kModuleNavigationManager = 1302;
inline constexpr uav_nav::ModuleId kModuleVioStateBridge = 1303;
inline constexpr uav_nav::ModuleId kModuleOccupancyMapOwner = 1304;
inline constexpr uav_nav::ModuleId kModuleSafetyMonitor = 1305;
inline constexpr uav_nav::ModuleId kModulePx4Adapter = 1306;
// Phase 9.2 StereoDepthAdapter；Phase 9.1 DepthIntegrator；Phase 9.3 AGL。
inline constexpr uav_nav::ModuleId kModuleStereoDepthAdapter = 1307;
inline constexpr uav_nav::ModuleId kModuleDepthIntegrator = 1308;
inline constexpr uav_nav::ModuleId kModuleRangeAltitudeAdapter = 1309;
// Phase 8 Px4StateAdapter：让出 1307/1309 给 Phase 9，改占 1310 / Task 1312。
inline constexpr uav_nav::ModuleId kModulePx4StateAdapter = 1310;
// Phase 8.2 薄 VIO 传感器入口（不是 Component；ID 留给 companion 采集任务）。
inline constexpr uav_nav::ModuleId kModuleVioSensorIngress = 1311;
// Phase 8.3 外参/时间同步校验（不是 Component；不写 State）。
inline constexpr uav_nav::ModuleId kModuleExtrinsicsTimeCheck = 1312;
inline constexpr uav_nav::ModuleId kModuleFlightController = 1313;
// G5：注册于已有 VioAssembly application 的唯一回环 Background Writer。
inline constexpr uav_nav::ModuleId kModuleVioLoop = 1314;
// Isolated control seam probes; never registered in a production Assembly.
inline constexpr uav_nav::ModuleId kModuleControlTestProducer = 14001;
inline constexpr uav_nav::ModuleId kModuleControlTestSecondConsumer = 14002;

// ---- TaskId（1201/1202 属 unav_ego，此处只登记引用值以便装配对照）----
inline constexpr uav_nav::TaskId kTaskEgoPlanner = 1201;
inline constexpr uav_nav::TaskId kTaskEgoTrajectorySampler = 1202;
inline constexpr uav_nav::TaskId kTaskGoalManager = 1301;
inline constexpr uav_nav::TaskId kTaskNavigationManager = 1302;
inline constexpr uav_nav::TaskId kTaskVioStateBridge = 1303;
inline constexpr uav_nav::TaskId kTaskOccupancyMapValidate = 1304;
inline constexpr uav_nav::TaskId kTaskOccupancyMapRebuild = 1305;
inline constexpr uav_nav::TaskId kTaskSafetyMonitor = 1306;
// Px4Adapter：TX（心跳 + setpoint 流）与 RX（遥测回读）分任务，socket 写入只
// 发生在 TX 任务、读取只在 RX 任务（ADR-0006 决定 2、ADR-0007 决定 5）。
inline constexpr uav_nav::TaskId kTaskPx4SetpointStream = 1307;
inline constexpr uav_nav::TaskId kTaskPx4Telemetry = 1308;
// Phase 9.2 StereoDepthAdapter 为 Manual/Background；Phase 9.1 DepthIntegrator
// 与 Phase 9.3 RangeAltitudeAdapter 为 Event/Normal。
inline constexpr uav_nav::TaskId kTaskStereoDepthAdapter = 1309;
inline constexpr uav_nav::TaskId kTaskDepthIntegrator = 1310;
inline constexpr uav_nav::TaskId kTaskRangeAltitudeAdapter = 1311;
inline constexpr uav_nav::TaskId kTaskPx4StatePublish = 1312;
inline constexpr uav_nav::TaskId kTaskVioSensorIngress = 1313;
inline constexpr uav_nav::TaskId kTaskExtrinsicsTimeCheck = 1314;
inline constexpr uav_nav::TaskId kTaskFlightController = 1315;
inline constexpr uav_nav::TaskId kTaskVioLoop = 1316;
inline constexpr uav_nav::TaskId kTaskControlTestProducer = 14001;

// ---- 编译期占用审计：kind + value 组合唯一；新增常量必须同步登记 ----
enum class IdKind : std::uint8_t {
    Channel,
    EventKey,
    Module,
    Task,
};

struct IdEntry {
        IdKind kind;
        std::uint64_t value;
        const char *name;
};

inline constexpr IdEntry kIdRegistry[] = {
    {IdKind::Channel, 70, "goal_command"},
    {IdKind::Channel, 71, "health_status"},
    {IdKind::Channel, 72, "map_snapshot"},
    {IdKind::Channel, 73, "vehicle_status"},
    {IdKind::Channel, 74, "altitude_agl"},
    {IdKind::EventKey, 7001, "goal_manager_wake"},
    {IdKind::EventKey, 7002, "navigation_wake"},
    {IdKind::EventKey, 7003, "vio_bridge_wake"},
    {IdKind::EventKey, 7004, "map_cloud_wake"},
    {IdKind::EventKey, 7005, "depth_integrator_wake"},
    {IdKind::EventKey, 7006, "range_altitude_wake"},
    {IdKind::EventKey, 7007, "vio_sensor_ingress_wake"},
    {IdKind::EventKey, 7008, "extrinsics_time_check_wake"},
    {IdKind::Module, 1301, "GoalManager"},
    {IdKind::Module, 1302, "NavigationManager"},
    {IdKind::Module, 1303, "VioStateBridge"},
    {IdKind::Module, 1304, "OccupancyMapOwner"},
    {IdKind::Module, 1305, "SafetyMonitor"},
    {IdKind::Module, 1306, "Px4Adapter"},
    {IdKind::Module, 1307, "StereoDepthAdapter"},
    {IdKind::Module, 1308, "DepthIntegrator"},
    {IdKind::Module, 1309, "RangeAltitudeAdapter"},
    {IdKind::Module, 1310, "Px4StateAdapter"},
    {IdKind::Module, 1311, "VioSensorIngress"},
    {IdKind::Module, 1312, "ExtrinsicsTimeCheck"},
    {IdKind::Module, 1313, "FlightController"},
    {IdKind::Module, 1314, "VioLoop(external-owner)"},
    {IdKind::Module, 14001, "ControlTestProducer(test-only)"},
    {IdKind::Module, 14002, "ControlTestSecondConsumer(test-only)"},
    {IdKind::Task, 1201, "ego_planner(external)"},
    {IdKind::Task, 1202, "ego_trajectory_sampler(external)"},
    {IdKind::Task, 1301, "goal_manager"},
    {IdKind::Task, 1302, "navigation_manager"},
    {IdKind::Task, 1303, "vio_state_bridge"},
    {IdKind::Task, 1304, "occupancy_map_validate"},
    {IdKind::Task, 1305, "occupancy_map_rebuild"},
    {IdKind::Task, 1306, "safety_monitor"},
    {IdKind::Task, 1307, "px4_setpoint_stream"},
    {IdKind::Task, 1308, "px4_telemetry"},
    {IdKind::Task, 1309, "stereo_depth_adapter"},
    {IdKind::Task, 1310, "depth_integrator"},
    {IdKind::Task, 1311, "range_altitude_adapter"},
    {IdKind::Task, 1312, "px4_state_publish"},
    {IdKind::Task, 1313, "vio_sensor_ingress"},
    {IdKind::Task, 1314, "extrinsics_time_check"},
    {IdKind::Task, 1315, "flight_control"},
    {IdKind::Task, 1316, "vio_loop_background"},
    {IdKind::Task, 14001, "control_test_producer(test-only)"},
};

inline constexpr std::size_t kIdRegistrySize = sizeof(kIdRegistry) / sizeof(kIdRegistry[0]);

constexpr bool id_registry_unique() {

    for (std::size_t i = 0; i < kIdRegistrySize; ++i) {

        for (std::size_t j = i + 1; j < kIdRegistrySize; ++j) {

            if (kIdRegistry[i].kind == kIdRegistry[j].kind &&
                kIdRegistry[i].value == kIdRegistry[j].value) {

                return false;
            }
        }
    }
    return true;
}

static_assert(id_registry_unique(), "id_registry.hpp: 同一 ID 空间内存在重复分配");

} // namespace ace_unav::navigation
