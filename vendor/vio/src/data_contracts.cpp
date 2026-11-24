#include "unav_vio/data/data_contracts.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace unav_vio::data {
namespace {
constexpr double kRotationTolerance = 1e-6;
constexpr double kQuaternionTolerance = 1e-6;
constexpr double kMinimumBaselineMeters = 1e-9;

ContractValidation failure(ContractError error,
                           std::size_t observation = ContractValidation::kNoObservation) {
    return ContractValidation{error, observation};
}

bool finite(double value) { return std::isfinite(value); }

bool valid_camera_intrinsics(const CameraCalibration &camera) {
    if (camera.image_width == 0 || camera.image_height == 0) {
        return false;
    }
    if (!finite(camera.fx) || !finite(camera.fy) || !finite(camera.cx) || !finite(camera.cy) ||
        camera.fx <= 0.0 || camera.fy <= 0.0) {
        return false;
    }
    if (camera.cx < 0.0 || camera.cy < 0.0 ||
        camera.cx >= static_cast<double>(camera.image_width) ||
        camera.cy >= static_cast<double>(camera.image_height)) {
        return false;
    }
    return std::all_of(camera.distortion.begin(), camera.distortion.end(), finite);
}

bool valid_rotation(const Eigen::Matrix3d &rotation) {
    if (!rotation.allFinite()) {
        return false;
    }
    const Eigen::Matrix3d orthogonality = rotation.transpose() * rotation;
    return (orthogonality - Eigen::Matrix3d::Identity()).norm() <= kRotationTolerance &&
           std::abs(rotation.determinant() - 1.0) <= kRotationTolerance;
}

bool pixel_inside(const Eigen::Vector2d &pixel, const CameraCalibration &camera) {
    return pixel.allFinite() && pixel.x() >= 0.0 && pixel.y() >= 0.0 &&
           pixel.x() < static_cast<double>(camera.image_width) &&
           pixel.y() < static_cast<double>(camera.image_height);
}

ContractValidation validate_increasing_sequence_transition(std::uint64_t previous,
                                                           std::uint64_t current) {
    if (current == previous) {
        return failure(ContractError::DuplicateSequence);
    }
    if (current < previous) {
        return failure(ContractError::OutOfOrderSequence);
    }
    return {};
}

ContractValidation validate_contiguous_sequence_transition(std::uint64_t previous,
                                                           std::uint64_t current) {
    const ContractValidation result = validate_increasing_sequence_transition(previous, current);
    if (!result) {
        return result;
    }
    if (previous == std::numeric_limits<std::uint64_t>::max() || current != previous + 1) {
        return failure(ContractError::SequenceGap);
    }
    return {};
}

ContractValidation validate_time_transition(uav_nav::TimePoint previous, uav_nav::TimePoint current,
                                            uav_nav::Duration maximum_gap) {
    if (maximum_gap.ns <= 0) {
        return failure(ContractError::InvalidGapLimit);
    }
    if (current == previous) {
        return failure(ContractError::DuplicateTime);
    }
    if (current < previous) {
        return failure(ContractError::OutOfOrderTime);
    }
    if (current - previous > maximum_gap) {
        return failure(ContractError::TimeGap);
    }
    return {};
}

} // 匿名命名空间

const char *contract_error_name(ContractError error) noexcept {
    switch (error) {
    case ContractError::None:
        return "none";
    case ContractError::InvalidFrame:
        return "invalid_frame";
    case ContractError::InvalidSequence:
        return "invalid_sequence";
    case ContractError::DuplicateSequence:
        return "duplicate_sequence";
    case ContractError::OutOfOrderSequence:
        return "out_of_order_sequence";
    case ContractError::SequenceGap:
        return "sequence_gap";
    case ContractError::InvalidTime:
        return "invalid_time";
    case ContractError::DuplicateTime:
        return "duplicate_time";
    case ContractError::OutOfOrderTime:
        return "out_of_order_time";
    case ContractError::TimeGap:
        return "time_gap";
    case ContractError::InvalidGapLimit:
        return "invalid_gap_limit";
    case ContractError::NonFiniteValue:
        return "non_finite_value";
    case ContractError::InvalidCalibrationVersion:
        return "invalid_calibration_version";
    case ContractError::MismatchedCalibrationVersion:
        return "mismatched_calibration_version";
    case ContractError::InvalidCameraModel:
        return "invalid_camera_model";
    case ContractError::InvalidImageSize:
        return "invalid_image_size";
    case ContractError::InvalidIntrinsics:
        return "invalid_intrinsics";
    case ContractError::InvalidRotation:
        return "invalid_rotation";
    case ContractError::InvalidBaseline:
        return "invalid_baseline";
    case ContractError::InvalidImuNoise:
        return "invalid_imu_noise";
    case ContractError::InvalidFeatureId:
        return "invalid_feature_id";
    case ContractError::DuplicateFeatureId:
        return "duplicate_feature_id";
    case ContractError::ObservationOutsideImage:
        return "observation_outside_image";
    case ContractError::InvalidOrientation:
        return "invalid_orientation";
    case ContractError::InvalidLineage:
        return "invalid_lineage";
    case ContractError::InvalidImageData:
        return "invalid_image_data";
    }
    return "unknown";
}

ContractValidation validate_calibration(const CalibrationSnapshot &calibration) {
    if (calibration.version == 0) {
        return failure(ContractError::InvalidCalibrationVersion);
    }
    if (calibration.body_frame != FrameId::Body || calibration.camera0.frame != FrameId::Camera0 ||
        calibration.camera1.frame != FrameId::Camera1) {
        return failure(ContractError::InvalidFrame);
    }
    if (calibration.camera0.model != CameraModel::PinholeRadTan ||
        calibration.camera1.model != CameraModel::PinholeRadTan) {
        return failure(ContractError::InvalidCameraModel);
    }
    if (calibration.camera0.image_width == 0 || calibration.camera0.image_height == 0 ||
        calibration.camera1.image_width == 0 || calibration.camera1.image_height == 0) {
        return failure(ContractError::InvalidImageSize);
    }
    if (!valid_camera_intrinsics(calibration.camera0) ||
        !valid_camera_intrinsics(calibration.camera1)) {
        return failure(ContractError::InvalidIntrinsics);
    }
    if (!valid_rotation(calibration.R_BC0) || !valid_rotation(calibration.R_BC1)) {
        return failure(ContractError::InvalidRotation);
    }
    if (!calibration.p_BC0.allFinite() || !calibration.p_BC1.allFinite()) {
        return failure(ContractError::NonFiniteValue);
    }
    if ((calibration.p_BC1 - calibration.p_BC0).norm() <= kMinimumBaselineMeters) {
        return failure(ContractError::InvalidBaseline);
    }

    const ImuNoiseCalibration &noise = calibration.imu_noise;
    if (!finite(noise.sigma_a) || !finite(noise.sigma_g) || !finite(noise.sigma_ba) ||
        !finite(noise.sigma_bg) || !finite(noise.g) || noise.sigma_a <= 0.0 ||
        noise.sigma_g <= 0.0 || noise.sigma_ba <= 0.0 || noise.sigma_bg <= 0.0 || noise.g <= 0.0) {
        return failure(ContractError::InvalidImuNoise);
    }
    return {};
}

ContractValidation validate_imu_sample(const ImuSample &sample) {
    if (sample.sequence == 0) {
        return failure(ContractError::InvalidSequence);
    }
    if (sample.time.ns < 0) {
        return failure(ContractError::InvalidTime);
    }
    if (sample.frame != FrameId::Body) {
        return failure(ContractError::InvalidFrame);
    }
    if (!sample.a_B.allFinite() || !sample.w_B.allFinite()) {
        return failure(ContractError::NonFiniteValue);
    }
    return {};
}

ContractValidation validate_imu_transition(const ImuSample &previous, const ImuSample &current,
                                           uav_nav::Duration maximum_gap) {
    ContractValidation result = validate_imu_sample(previous);
    if (!result) {
        return result;
    }
    result = validate_imu_sample(current);
    if (!result) {
        return result;
    }
    result = validate_contiguous_sequence_transition(previous.sequence, current.sequence);
    return result ? validate_time_transition(previous.time, current.time, maximum_gap) : result;
}

ContractValidation validate_gray_image_view(const GrayImageView &image,
                                            const CameraCalibration &camera) {
    if (image.data == nullptr || image.width == 0 || image.height == 0) {
        return failure(ContractError::InvalidImageData);
    }
    if (image.width != camera.image_width || image.height != camera.image_height) {
        return failure(ContractError::InvalidImageSize);
    }
    const std::uint32_t stride = image.stride == 0 ? image.width : image.stride;
    if (stride < image.width) {
        return failure(ContractError::InvalidImageSize);
    }
    return {};
}

ContractValidation validate_stereo_image_pair(const StereoImagePair &pair,
                                              const CalibrationSnapshot &calibration) {
    ContractValidation result = validate_calibration(calibration);
    if (!result) {
        return result;
    }
    if (pair.camera0_image_sequence == 0 || pair.camera1_image_sequence == 0) {
        return failure(ContractError::InvalidSequence);
    }
    if (pair.exposure_time.ns < 0) {
        return failure(ContractError::InvalidTime);
    }
    if (pair.camera0_frame != FrameId::Camera0 || pair.camera1_frame != FrameId::Camera1) {
        return failure(ContractError::InvalidFrame);
    }
    if (pair.calibration_version != calibration.version) {
        return failure(ContractError::MismatchedCalibrationVersion);
    }
    result = validate_gray_image_view(pair.camera0, calibration.camera0);
    if (!result) {
        return result;
    }
    return validate_gray_image_view(pair.camera1, calibration.camera1);
}

ContractValidation validate_stereo_image_transition(const StereoImagePair &previous,
                                                    const StereoImagePair &current) {
    if (previous.camera0_image_sequence == 0 || previous.camera1_image_sequence == 0 ||
        current.camera0_image_sequence == 0 || current.camera1_image_sequence == 0) {
        return failure(ContractError::InvalidSequence);
    }
    if (previous.exposure_time.ns < 0 || current.exposure_time.ns < 0) {
        return failure(ContractError::InvalidTime);
    }
    if (previous.camera0_frame != FrameId::Camera0 || previous.camera1_frame != FrameId::Camera1 ||
        current.camera0_frame != FrameId::Camera0 || current.camera1_frame != FrameId::Camera1) {
        return failure(ContractError::InvalidFrame);
    }
    if (previous.calibration_version == 0 || current.calibration_version == 0) {
        return failure(ContractError::InvalidCalibrationVersion);
    }
    if (previous.calibration_version != current.calibration_version) {
        return failure(ContractError::MismatchedCalibrationVersion);
    }
    ContractValidation result = validate_increasing_sequence_transition(
        previous.camera0_image_sequence, current.camera0_image_sequence);
    if (!result) {
        return result;
    }
    result = validate_increasing_sequence_transition(previous.camera1_image_sequence,
                                                     current.camera1_image_sequence);
    if (!result) {
        return result;
    }
    if (current.exposure_time == previous.exposure_time) {
        return failure(ContractError::DuplicateTime);
    }
    if (current.exposure_time < previous.exposure_time) {
        return failure(ContractError::OutOfOrderTime);
    }
    return {};
}

ContractValidation validate_stereo_feature_frame(const StereoFeatureFrame &frame,
                                                 const CalibrationSnapshot &calibration) {
    ContractValidation result = validate_calibration(calibration);
    if (!result) {
        return result;
    }
    if (frame.sequence == 0 || frame.camera0_image_sequence == 0 ||
        frame.camera1_image_sequence == 0) {
        return failure(ContractError::InvalidSequence);
    }
    if (frame.exposure_time.ns < 0) {
        return failure(ContractError::InvalidTime);
    }
    if (frame.camera0_frame != FrameId::Camera0 || frame.camera1_frame != FrameId::Camera1) {
        return failure(ContractError::InvalidFrame);
    }
    if (frame.calibration_version != calibration.version) {
        return failure(ContractError::MismatchedCalibrationVersion);
    }
    std::unordered_set<FeatureId> feature_ids;
    feature_ids.reserve(frame.observations.size());
    for (std::size_t index = 0; index < frame.observations.size(); ++index) {
        const StereoFeatureObservation &observation = frame.observations[index];
        if (observation.feature_id == 0) {
            return failure(ContractError::InvalidFeatureId, index);
        }
        if (!feature_ids.insert(observation.feature_id).second) {
            return failure(ContractError::DuplicateFeatureId, index);
        }
        if (!pixel_inside(observation.pixel_C0, calibration.camera0)) {
            return failure(ContractError::ObservationOutsideImage, index);
        }
        if (observation.pixel_C1.has_value() &&
            !pixel_inside(*observation.pixel_C1, calibration.camera1)) {
            return failure(ContractError::ObservationOutsideImage, index);
        }
    }
    return {};
}

ContractValidation validate_stereo_feature_transition(const StereoFeatureFrame &previous,
                                                      const StereoFeatureFrame &current,
                                                      uav_nav::Duration maximum_gap) {
    if (previous.sequence == 0 || previous.camera0_image_sequence == 0 ||
        previous.camera1_image_sequence == 0 || current.sequence == 0 ||
        current.camera0_image_sequence == 0 || current.camera1_image_sequence == 0) {
        return failure(ContractError::InvalidSequence);
    }
    if (previous.exposure_time.ns < 0 || current.exposure_time.ns < 0) {
        return failure(ContractError::InvalidTime);
    }
    if (previous.camera0_frame != FrameId::Camera0 || previous.camera1_frame != FrameId::Camera1 ||
        current.camera0_frame != FrameId::Camera0 || current.camera1_frame != FrameId::Camera1) {
        return failure(ContractError::InvalidFrame);
    }
    if (previous.calibration_version == 0 || current.calibration_version == 0) {
        return failure(ContractError::InvalidCalibrationVersion);
    }
    ContractValidation result =
        validate_increasing_sequence_transition(previous.sequence, current.sequence);
    if (!result) {
        return result;
    }
    result = validate_increasing_sequence_transition(previous.camera0_image_sequence,
                                                     current.camera0_image_sequence);
    if (!result) {
        return result;
    }
    result = validate_increasing_sequence_transition(previous.camera1_image_sequence,
                                                     current.camera1_image_sequence);
    if (!result) {
        return result;
    }
    if (previous.calibration_version != current.calibration_version) {
        return failure(ContractError::MismatchedCalibrationVersion);
    }
    return validate_time_transition(previous.exposure_time, current.exposure_time, maximum_gap);
}

ContractValidation validate_navigation_state(const NavigationState &state) {
    if (state.sequence == 0 || state.source_frame_sequence == 0 || state.window_id == 0) {
        return failure(ContractError::InvalidLineage);
    }
    if (state.calibration_version == 0) {
        return failure(ContractError::InvalidCalibrationVersion);
    }
    if (state.time.ns < 0) {
        return failure(ContractError::InvalidTime);
    }
    if (state.reference_frame != FrameId::World || state.body_frame != FrameId::Body) {
        return failure(ContractError::InvalidFrame);
    }
    if (!state.p_WB.allFinite() || !state.v_WB.allFinite() || !state.b_a.allFinite() ||
        !state.b_g.allFinite() || !state.q_WB.coeffs().allFinite()) {
        return failure(ContractError::NonFiniteValue);
    }
    if (std::abs(state.q_WB.norm() - 1.0) > kQuaternionTolerance) {
        return failure(ContractError::InvalidOrientation);
    }
    return {};
}

} // 命名空间 unav_vio::data
