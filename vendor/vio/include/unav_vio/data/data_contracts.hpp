#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "uav_nav/core/time/time.hpp"

namespace unav_vio::data {

using ImuSequence = std::uint64_t;
using ImageSequence = std::uint64_t;
using FrameSequence = std::uint64_t;
using FeatureId = std::uint64_t;
using CalibrationVersion = std::uint64_t;
using StateSequence = std::uint64_t;
using WindowId = std::uint64_t;
using PriorVersion = std::uint64_t;

enum class FrameId : std::uint8_t {
    Unknown,
    World,
    Body,
    Camera0,
    Camera1,
};

// Pinhole Radial-Tangential distortion 相机模型类型，表示针孔模型+径向/切向畸变
enum class CameraModel : std::uint8_t {
    PinholeRadTan,
};

// 相机观测使用像素坐标：u 向右、v 向下；畸变顺序为 k1、k2、p1、p2。
struct CameraCalibration {
        FrameId frame{FrameId::Unknown};
        CameraModel model{CameraModel::PinholeRadTan};
        std::uint32_t image_width{0};
        std::uint32_t image_height{0};
        // 内参
        double fx{0.0};
        double fy{0.0};
        double cx{0.0};
        double cy{0.0};
        // 畸变
        std::array<double, 4> distortion{};
};

// sigma_a/sigma_g 是加速度计和陀螺仪噪声密度，单位分别为 m/s^2/sqrt(Hz) 与
// rad/s/sqrt(Hz)；sigma_ba/sigma_bg 是 bias 随机游走，单位分别为
// (m/s^2)/sqrt(s) 与 (rad/s)/sqrt(s)；g 的单位为 m/s^2。
struct ImuNoiseCalibration {
        double sigma_a{0.0};
        double sigma_g{0.0};
        double sigma_ba{0.0};
        double sigma_bg{0.0};
        double g{0.0};
};

// R_AB 将 B 中向量旋转到 A；p_AB 是 B 原点在 A 中的位置。
// camera_time_offset_to_imu 满足 t_imu = t_camera + offset。
// Configure 阶段注入，存储标定快照
struct CalibrationSnapshot {
        CalibrationVersion version{0};
        FrameId body_frame{FrameId::Body};
        CameraCalibration camera0{};
        CameraCalibration camera1{};
        Eigen::Matrix3d R_BC0{Eigen::Matrix3d::Identity()};
        Eigen::Vector3d p_BC0{Eigen::Vector3d::Zero()};
        Eigen::Matrix3d R_BC1{Eigen::Matrix3d::Identity()};
        Eigen::Vector3d p_BC1{Eigen::Vector3d::Zero()};
        uav_nav::Duration camera_time_offset_to_imu{}; // 时间对齐
        ImuNoiseCalibration imu_noise{};
};

// 加速度是 B 坐标系中的 specific force，单位 m/s^2；角速度单位 rad/s。
struct ImuSample {
        ImuSequence sequence{0};
        uav_nav::TimePoint time{};
        FrameId frame{FrameId::Body};
        Eigen::Vector3d a_B{Eigen::Vector3d::Zero()};
        Eigen::Vector3d w_B{Eigen::Vector3d::Zero()};
};

// C0 是轨迹和逆深度锚点，因此每条观测都必须包含 pixel_C0；右目匹配允许缺失。
// feature_id 在一次运行内标识同一物理轨迹，轨迹结束后不得重新绑定到新特征。
struct StereoFeatureObservation {
        FeatureId feature_id{0};
        Eigen::Vector2d pixel_C0{Eigen::Vector2d::Zero()};
        std::optional<Eigen::Vector2d> pixel_C1;
};

// 8-bit 灰度图像视图。data 只在当前调用期间有效；前端不拥有像素，也不在调用结束后
// 继续解引用该指针。stride 为每行字节数；0 表示 packed，等于 width。
struct GrayImageView {
        const std::uint8_t *data{nullptr}; // 0 - 255 <-> 8bit
        std::uint32_t width{0};
        std::uint32_t height{0};
        std::uint32_t stride{0}; // 每行所占字节，一般 stride = width
};

// 原始图像输入
// 硬同步确认后的左右原始图像对：两路图像均存在，共享 Camera0 权威曝光时刻。
// 缺任一路图像时不得当作有效 pair 送入前端；左右 image sequence 独立递增且允许跳号。
// 像素所有权在调用方；对象本身不拷贝图像。
struct StereoImagePair {
        ImageSequence camera0_image_sequence{0};
        ImageSequence camera1_image_sequence{0};
        uav_nav::TimePoint exposure_time{};
        FrameId camera0_frame{FrameId::Camera0};
        FrameId camera1_frame{FrameId::Camera1};
        CalibrationVersion calibration_version{0};
        GrayImageView camera0{};
        GrayImageView camera1{};
};

// 特征观测输入
// exposure_time 是全局快门曝光测量时间，不是消息到达时间。
// 对象一旦构造就表示两幅图像均存在且经过硬同步验证；左右 image sequence 各自严格递增，
// 允许跳号且不要求数值相等。缺任一路图像时不得构造 StereoFeatureFrame。
struct StereoFeatureFrame {
        FrameSequence sequence{0};
        ImageSequence camera0_image_sequence{0};
        ImageSequence camera1_image_sequence{0};
        uav_nav::TimePoint exposure_time{};
        FrameId camera0_frame{FrameId::Camera0};
        FrameId camera1_frame{FrameId::Camera1};
        CalibrationVersion calibration_version{0};
        std::vector<StereoFeatureObservation> observations;
};

enum class NavigationStateStatus : std::uint8_t {
    Initializing,
    Tracking,
};

// q_WB 表示 R_WB，即把 B 中向量旋转到 W。
// 对外状态表示
struct NavigationState {
        StateSequence sequence{0};
        FrameSequence source_frame_sequence{0}; // 锚定某一 StereoFeatureFrame
        CalibrationVersion calibration_version{0};
        WindowId window_id{0}; // 数据来源滑窗（ceres等）
        PriorVersion prior_version{
            0}; // 优化时使用的边缘化先验版本（过去的状态会被边缘化为先验因子）
        uav_nav::TimePoint time{}; // 最新优化特征的曝光时刻
        FrameId reference_frame{FrameId::World};
        FrameId body_frame{FrameId::Body};
        NavigationStateStatus status{NavigationStateStatus::Initializing};
        Eigen::Vector3d p_WB{Eigen::Vector3d::Zero()};
        Eigen::Quaterniond q_WB{Eigen::Quaterniond::Identity()};
        Eigen::Vector3d v_WB{Eigen::Vector3d::Zero()};
        Eigen::Vector3d b_a{Eigen::Vector3d::Zero()};
        Eigen::Vector3d b_g{Eigen::Vector3d::Zero()};
};

enum class EstimatorStatus : std::uint8_t {
    Updated,
    // 当前帧已处理，但跟踪健康门拒绝发布这次状态；估计器仍可继续等待
    // 连续性滞回达到失锁阈值。它不是输入错误，也不是数值终止。
    TrackingUnhealthy,
    WaitingForImu,
    WaitingForInitialization,
    InputRejected,
    NumericalFailure,
    Stopped,
};

enum class ContractError : std::uint8_t {
    None,
    InvalidFrame,
    InvalidSequence,
    DuplicateSequence,
    OutOfOrderSequence,
    SequenceGap,
    InvalidTime,
    DuplicateTime,
    OutOfOrderTime,
    TimeGap,
    InvalidGapLimit,
    NonFiniteValue,
    InvalidCalibrationVersion,
    MismatchedCalibrationVersion,
    InvalidCameraModel,
    InvalidImageSize,
    InvalidIntrinsics,
    InvalidRotation,
    InvalidBaseline,
    InvalidImuNoise,
    InvalidFeatureId,
    DuplicateFeatureId,
    ObservationOutsideImage,
    InvalidOrientation,
    InvalidLineage,
    InvalidImageData,
};

struct ContractValidation {
        static constexpr std::size_t kNoObservation = std::numeric_limits<std::size_t>::max();

        ContractError error{ContractError::None};
        std::size_t observation_index{kNoObservation};

        [[nodiscard]] constexpr bool ok() const noexcept { return error == ContractError::None; }
        [[nodiscard]] constexpr explicit operator bool() const noexcept { return ok(); }
};

// output 估计器结果
struct EstimatorResult {
        EstimatorStatus status{EstimatorStatus::WaitingForImu};
        ContractError input_error{ContractError::None};
        FrameSequence source_frame_sequence{0};
        ImageSequence camera0_image_sequence{0};
        ImageSequence camera1_image_sequence{0};
        ImuSequence source_imu_sequence_first{0};
        ImuSequence source_imu_sequence_last{0};
        CalibrationVersion calibration_version{0};
        StateSequence state_sequence{0};
        WindowId window_id{0};
        PriorVersion prior_version{0};
};

[[nodiscard]] const char *contract_error_name(ContractError error) noexcept;

[[nodiscard]] ContractValidation validate_calibration(const CalibrationSnapshot &calibration);
[[nodiscard]] ContractValidation validate_imu_sample(const ImuSample &sample);
[[nodiscard]] ContractValidation validate_imu_transition(const ImuSample &previous,
                                                         const ImuSample &current,
                                                         uav_nav::Duration maximum_gap);
[[nodiscard]] ContractValidation validate_gray_image_view(const GrayImageView &image,
                                                          const CameraCalibration &camera);
[[nodiscard]] ContractValidation validate_stereo_image_pair(const StereoImagePair &pair,
                                                            const CalibrationSnapshot &calibration);
[[nodiscard]] ContractValidation validate_stereo_image_transition(const StereoImagePair &previous,
                                                                  const StereoImagePair &current);
[[nodiscard]] ContractValidation
validate_stereo_feature_frame(const StereoFeatureFrame &frame,
                              const CalibrationSnapshot &calibration);
[[nodiscard]] ContractValidation
validate_stereo_feature_transition(const StereoFeatureFrame &previous,
                                   const StereoFeatureFrame &current,
                                   uav_nav::Duration maximum_gap);
[[nodiscard]] ContractValidation validate_navigation_state(const NavigationState &state);

} // 命名空间 unav_vio::data
