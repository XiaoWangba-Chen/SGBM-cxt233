#pragma once

// ADR-0010 §2/§3 的运行时契约：DepthFrame 与 PoseAtFrame。
// 两者都不进入框架 LatestValue Channel（大载荷/有界交接，ADR-0010 决定 1/2）；
// 交接由 DepthIntegrator 的有界 pending 槽与位姿环完成。9.1 只使用 GT 位姿与
// RangeFinder 来源在 Phase 9.1 接入，StereoDepth 来源在 Phase 9.2 接入；
// Estimate 位姿来源随 Phase 9.5 接入，枚举值先行固定以免类型变更。

#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "uav_nav/core/time/time.hpp"

namespace ace_unav::navigation {

enum class DepthSource : std::uint8_t {
    RangeFinder = 0, // Webots RangeFinder 真值深度（Phase 9.1）
    StereoDepth = 1, // StereoDepthAdapter 产出（Phase 9.2+）
    Injection = 2,   // 验收注入（假阳性等），只在测试/验收装配出现
};

enum class PoseSource : std::uint8_t {
    Gt = 0,       // Webots Supervisor GT（仅仿真装配，ADR-0010 决定 3）
    Estimate = 1, // VioStateBridge 派生视图（估计装配）
};

// 深度帧：C0（相机/测距）系中的有效命中点与无回波射线终点，配 frame 血统。
// 命中点语义 = 平面深度反投影（Webots RangeFinder：像素值到传感器 z=0 平面
// 的距离，视轴为本地 +x）；无回波射线终点 = maxRange/无穷读数的射线端点，
// 由累积层作全程 miss 证据。整帧交接：要么完整、要么不提交。
struct DepthFrame {
        std::uint64_t frame_sequence{0};      // 与 PoseAtFrame.frame_sequence 配对
        uav_nav::TimePoint stamp{};           // 曝光/采集时刻（框架时钟）
        std::uint32_t calibration_version{0}; // 必须与装配标定版本一致
        DepthSource source{DepthSource::RangeFinder};
        std::vector<Eigen::Vector3f> hit_points_c0{};     // C0 系命中点
        std::vector<Eigen::Vector3f> miss_endpoints_c0{}; // C0 系无回波射线终点
        std::uint32_t sampled_pixels{0};     // 采集/匹配侧实际检查的像素数
        std::uint32_t matched_pixels{0};     // 通过匹配器基本有效性检查的像素数
        std::uint32_t valid_returns{0};      // 通过量程门并进入 hit_points_c0 的读数
        std::uint64_t processing_time_ns{0}; // 深度适配计算耗时；真值/注入源保持 0
};

// 同帧位姿：PoseAtFrame 是 VioStateBridge（估计）或 Webots GT 适配器（仿真）
// 提供的只读派生视图，不是新的位姿 Owner（ADR-0010 决定 3）。
// 9.1 的提供方是 Webots 控制器直读 Supervisor（pose_source=gt）。
struct PoseAtFrame {
        std::uint64_t frame_sequence{0};
        uav_nav::TimePoint stamp{};
        PoseSource source{PoseSource::Gt};
        // T_ENU_B：机体位姿（平移 + 旋转），把机体系向量映射到 ENU。
        // 9.1 使用与 State/地图一致的世界系（Webots ENU）。
        Eigen::Isometry3d t_enu_b{Eigen::Isometry3d::Identity()};
};

// DepthIntegrator 已接受并变换到 ENU 的一次完整观测。它是配对边界与地图
// Owner 之间的内部契约，不携带累积器实现细节。全部向量有限这一前置条件由
// DepthIntegrator 建立；测试注入绕过 Integrator 时必须自行满足。
struct DepthObservation {
        Eigen::Vector3d ray_origin{Eigen::Vector3d::Zero()};
        std::vector<Eigen::Vector3d> hit_points{};
        std::vector<Eigen::Vector3d> miss_endpoints{};
        uav_nav::TimePoint stamp{};
};

} // namespace ace_unav::navigation
