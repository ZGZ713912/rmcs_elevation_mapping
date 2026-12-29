#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>

#include <eigen3/Eigen/Geometry>
#include <rmcs_description/tf_description.hpp>
#include <rmcs_description/wheel_leg.hpp>

namespace rmcs_elevation_mapping::kernel {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kDeg2Rad = kPi / 180.0;
inline constexpr double kRad2Deg = 180.0 / kPi;

struct GimbalExtrinsicsConfig {
    // BaseLink -> Gimbal yaw joint origin [m] (used when /tf has no GimbalCenterLink translation).
    Eigen::Vector3d gimbal_yaw_origin_m{0.0, 0.000871120294, 0.081496878158};
    // YawLink -> PitchLink joint offset [m].
    Eigen::Vector3d gimbal_pitch_offset_m{0.000288507117, 0.000441707624, 0.096998994296};
    // PitchLink (or BaseLink when camera_mount_frame == "base") -> Depth camera optical center [m].
    Eigen::Vector3d camera_in_pitch_m{0.109200492883, 0.042700172082, 0.030720127546};
    // Camera mount frame: "pitch" (default gimbal pitch mount), "yaw", or "base" (chassis-fixed).
    std::string camera_mount_frame = "pitch";
    // Fallback mounting tilt in mount frame [deg] when camera internal IMU is disabled/unavailable.
    double camera_pitch_down_deg = 27.0;
    double camera_roll_deg = 0.0;
    double camera_yaw_deg = 0.0;
    // Joint rotation axes when falling back to scalar joint angles without /tf.
    Eigen::Vector3d yaw_axis = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d pitch_axis = Eigen::Vector3d::UnitY();
    double yaw_sign = 1.0;
    double pitch_sign = 1.0;
    // Nominal standing base height above support ground [m] (initial prior before FK/ToF/LIO).
    double nominal_base_height_m = 0.35;
    double wheel_radius_m = 0.06;
};

struct AuxCameraExtrinsicsConfig {
    bool enabled = false;
    // Mount frame for auxiliary depth camera: "base" (recommended for chassis-fixed rear/front
    // blind-spot camera), "yaw", or "pitch".
    std::string mount_frame = "base";
    Eigen::Vector3d position_in_mount_m{-0.18, 0.0, 0.06};
    double pitch_down_deg = 32.0;
    double roll_deg = 0.0;
    double yaw_deg = 180.0;
};

struct LidarExtrinsicsConfig {
    // Where the Mid-360 is rigidly attached:
    // - "yaw": mounted on gimbal YawLink (rotates with gimbal yaw AND tilts with chassis roll/pitch).
    // - "base": mounted directly on chassis BaseLink (tilts with chassis roll/pitch).
    // - "pitch": mounted on gimbal PitchLink.
    std::string mount_frame = "yaw";
    // Optical center of Mid-360 expressed in mount_frame [m].
    Eigen::Vector3d lidar_in_mount_m{0.0, 0.0, 0.16};
    // Static mounting orientation R_mount_from_lidar via Z(yaw) * Y(pitch) * X(roll) [deg].
    // Example: inverted Mid-360 -> roll_deg = 180.0; pitched down 25 deg -> pitch_deg = 25.0.
    double lidar_roll_deg = 0.0;
    double lidar_pitch_deg = 0.0;
    double lidar_yaw_deg = 0.0;
    // Livox Mid-360 official factory LiDAR-to-IMU extrinsic (p_imu = R_ext * p_lidar + t_ext).
    // Used to convert Point-LIO's IMU-frame odometry cleanly into the LiDAR optical frame.
    Eigen::Vector3d lidar_to_imu_t_m{-0.011, -0.02329, 0.04412};
    double lidar_to_imu_roll_deg = 0.0;
    double lidar_to_imu_pitch_deg = 0.0;
    double lidar_to_imu_yaw_deg = 0.0;
    // True when Point-LIO runs with identity init_pose so /odom reports the internal IMU frame.
    bool point_lio_outputs_imu_frame = true;
};

struct TofExtrinsicsConfig {
    bool enable_chassis_height_tof = true;
    // Downward-pointing ToF origin in BaseLink [m] (z offset relative to BaseLink center).
    Eigen::Vector3d height_tof_in_base_m{0.0, 0.0, -0.05};
    double height_tof_min_m = 0.05;
    double height_tof_max_m = 1.20;
    double height_tof_alpha = 0.25;

    bool enable_front_distance_tof = true;
    // Forward-pointing ToF origin & tilt in BaseLink.
    Eigen::Vector3d front_tof_in_base_m{0.16, 0.0, -0.02};
    double front_tof_pitch_down_deg = 0.0;
    double front_tof_yaw_deg = 0.0;
    double front_tof_min_m = 0.05;
    double front_tof_max_m = 1.80;
};

struct PoseSnapshot {
    using Clock = std::chrono::steady_clock;

    Clock::time_point timestamp{};
    Eigen::Vector3d odom_position = Eigen::Vector3d::Zero();
    double odom_yaw = 0.0;
    Eigen::Quaterniond body_orientation = Eigen::Quaterniond::Identity();
    // Depth camera's own internal IMU orientation (world <- camera_link) & integrated yaw.
    bool has_camera_imu = false;
    Eigen::Quaterniond camera_imu_orientation = Eigen::Quaterniond::Identity();
    double camera_imu_yaw = 0.0;
    // Optional direct BaseLink <- YawLink transform extracted from RMCS /tf (fast_tf).
    bool has_tf_yaw_in_base = false;
    Eigen::Quaterniond yaw_in_base_rot = Eigen::Quaterniond::Identity();
    Eigen::Vector3d yaw_in_base_pos = Eigen::Vector3d::Zero();
    // Optional direct BaseLink <- PitchLink transform extracted from RMCS /tf (fast_tf).
    bool has_tf_pitch_in_base = false;
    Eigen::Quaterniond pitch_in_base_rot = Eigen::Quaterniond::Identity();
    Eigen::Vector3d pitch_in_base_pos = Eigen::Vector3d::Zero();
    // Scalar gimbal joint angles (used for HUD/telemetry and fallback when /tf is unavailable).
    double gimbal_yaw = 0.0;
    double gimbal_pitch = 0.0;
    // Instantaneous wheel-leg FK chassis height above ground [m] when leg joints are ready.
    bool has_leg_height = false;
    double leg_height_m = 0.35;
    // Chassis ToF measurements (downward height & forward distance).
    bool has_chassis_height_tof = false;
    double chassis_height_tof_m = 0.0;
    bool has_front_distance_tof = false;
    double front_distance_tof_m = 0.0;
    bool valid = false;
};

struct CameraPoseInOdom {
    Eigen::Matrix3d rotation_odom_from_optical = Eigen::Matrix3d::Identity();
    Eigen::Vector3d origin_odom = Eigen::Vector3d::Zero();
    double look_yaw_odom = 0.0;
    double look_pitch_down_rad = 0.0;
    double look_roll_rad = 0.0;
};

struct LidarPoseInOdom {
    Eigen::Matrix3d rotation_odom_from_lidar = Eigen::Matrix3d::Identity();
    Eigen::Vector3d origin_odom = Eigen::Vector3d::Zero();
};

struct BasePoseFromLidar {
    Eigen::Matrix3d rotation_odom_from_base = Eigen::Matrix3d::Identity();
    Eigen::Vector3d origin_odom = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rotation_odom_from_lidar = Eigen::Matrix3d::Identity();
    Eigen::Vector3d lidar_origin_odom = Eigen::Vector3d::Zero();
    double base_yaw_odom = 0.0;
    double base_roll_rad = 0.0;
    double base_pitch_rad = 0.0;
};

inline double wrap_angle_diff(double a, double b) {
    return std::atan2(std::sin(a - b), std::cos(a - b));
}

inline Eigen::Matrix3d rpy_deg_to_rotation(double roll_deg, double pitch_deg, double yaw_deg) {
    const Eigen::AngleAxisd r_yaw(yaw_deg * kDeg2Rad, Eigen::Vector3d::UnitZ());
    const Eigen::AngleAxisd r_pitch(pitch_deg * kDeg2Rad, Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd r_roll(roll_deg * kDeg2Rad, Eigen::Vector3d::UnitX());
    return (r_yaw * r_pitch * r_roll).toRotationMatrix();
}

// Map RealSense optical frame (X right, Y down, Z forward) -> camera_link (X fwd, Y left, Z up).
inline Eigen::Matrix3d optical_to_camera_link_rotation() {
    Eigen::Matrix3d r;
    r << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0;
    return r;
}

// Leveled rotation (roll & pitch removed relative to gravity, zero yaw) from sensor-frame gravity.
// Maps sensor_link -> gravity-leveled frame whose +Z is world UP and +X is horizontal forward.
inline Eigen::Matrix3d leveled_rotation_from_gravity(const Eigen::Vector3d& gravity_in_sensor) {
    const double norm = gravity_in_sensor.norm();
    if (!gravity_in_sensor.allFinite() || norm < 1e-6)
        return Eigen::Matrix3d::Identity();
    const Eigen::Vector3d up = -gravity_in_sensor / norm;
    Eigen::Vector3d forward = Eigen::Vector3d::UnitX() - up * up.x();
    const double fwd_norm = forward.norm();
    if (fwd_norm < 1e-4) {
        // Near-vertical pitch (+/-90 deg): derive horizontal heading from -sign(up.x)*Z.
        const Eigen::Vector3d fallback_axis =
            up.x() >= 0.0 ? Eigen::Vector3d{0.0, 0.0, -1.0} : Eigen::Vector3d{0.0, 0.0, 1.0};
        forward = fallback_axis - up * up.dot(fallback_axis);
        const double fn2 = forward.norm();
        forward = fn2 > 1e-6 ? (forward / fn2) : Eigen::Vector3d::UnitY().cross(up).normalized();
    } else {
        forward /= fwd_norm;
    }
    const Eigen::Vector3d left = up.cross(forward).normalized();

    Eigen::Matrix3d r_leveled_from_sensor;
    r_leveled_from_sensor.row(0) = forward.transpose();
    r_leveled_from_sensor.row(1) = left.transpose();
    r_leveled_from_sensor.row(2) = up.transpose();
    return r_leveled_from_sensor;
}

// Extract horizontal heading (yaw about world +Z) of a body frame given R_odom_from_body.
inline double extract_horizontal_yaw(const Eigen::Matrix3d& r_odom_from_body) {
    const Eigen::Vector3d fwd = r_odom_from_body.col(0);
    if (std::hypot(fwd.x(), fwd.y()) > 1e-3)
        return std::atan2(fwd.y(), fwd.x());
    // Fallback near +/-90 deg pitch using body +Y (left) projected onto horizontal plane.
    const Eigen::Vector3d left = r_odom_from_body.col(1);
    return std::atan2(-left.x(), left.y());
}

// Compute R_odom_from_body strictly preserving chassis dynamic roll & pitch from IMU orientation
// while aligning horizontal heading to odom_yaw.
inline Eigen::Matrix3d compute_odom_from_body_rotation(const PoseSnapshot& pose) {
    const Eigen::Vector3d g_body = pose.body_orientation.conjugate() * (-Eigen::Vector3d::UnitZ());
    const Eigen::Matrix3d r_lvl_from_body = leveled_rotation_from_gravity(g_body);
    const Eigen::Matrix3d r_odom_from_lvl =
        Eigen::AngleAxisd(pose.odom_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return r_odom_from_lvl * r_lvl_from_body;
}

inline Eigen::Matrix3d camera_mount_rotation_in_pitch(const GimbalExtrinsicsConfig& cfg) {
    return rpy_deg_to_rotation(cfg.camera_roll_deg, cfg.camera_pitch_down_deg, cfg.camera_yaw_deg)
         * optical_to_camera_link_rotation();
}

// Extract BaseLink <- YawLink transform directly from RMCS /tf using fast_tf::cast.
inline bool extract_yaw_in_base_from_tf(
    const rmcs_description::Tf& tf, Eigen::Quaterniond& rot_out, Eigen::Vector3d& pos_out) {
    using rmcs_description::BaseLink;
    using rmcs_description::YawLink;

    const auto ex =
        fast_tf::cast<BaseLink>(YawLink::DirectionVector{Eigen::Vector3d::UnitX()}, tf);
    const auto ey =
        fast_tf::cast<BaseLink>(YawLink::DirectionVector{Eigen::Vector3d::UnitY()}, tf);
    const auto ez =
        fast_tf::cast<BaseLink>(YawLink::DirectionVector{Eigen::Vector3d::UnitZ()}, tf);
    const auto org = fast_tf::cast<BaseLink>(YawLink::Position{Eigen::Vector3d::Zero()}, tf);

    Eigen::Matrix3d r;
    r.col(0) = *ex;
    r.col(1) = *ey;
    r.col(2) = *ez;
    if (!r.allFinite() || !org->allFinite() || std::abs(r.determinant() - 1.0) > 0.05)
        return false;

    rot_out = Eigen::Quaterniond(r).normalized();
    pos_out = *org;
    return true;
}

// Extract BaseLink <- PitchLink transform directly from RMCS /tf using fast_tf::cast.
inline bool extract_pitch_in_base_from_tf(
    const rmcs_description::Tf& tf, Eigen::Quaterniond& rot_out, Eigen::Vector3d& pos_out) {
    using rmcs_description::BaseLink;
    using rmcs_description::PitchLink;

    const auto ex =
        fast_tf::cast<BaseLink>(PitchLink::DirectionVector{Eigen::Vector3d::UnitX()}, tf);
    const auto ey =
        fast_tf::cast<BaseLink>(PitchLink::DirectionVector{Eigen::Vector3d::UnitY()}, tf);
    const auto ez =
        fast_tf::cast<BaseLink>(PitchLink::DirectionVector{Eigen::Vector3d::UnitZ()}, tf);
    const auto org = fast_tf::cast<BaseLink>(PitchLink::Position{Eigen::Vector3d::Zero()}, tf);

    Eigen::Matrix3d r;
    r.col(0) = *ex;
    r.col(1) = *ey;
    r.col(2) = *ez;
    if (!r.allFinite() || !org->allFinite() || std::abs(r.determinant() - 1.0) > 0.05)
        return false;

    rot_out = Eigen::Quaterniond(r).normalized();
    pos_out = *org;
    return true;
}

// Compute BaseLink <- YawLink rigid transform (exact SE(3), using /tf if available).
inline Eigen::Isometry3d compute_base_from_yaw(
    const PoseSnapshot& pose, const GimbalExtrinsicsConfig& cfg) {
    Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
    if (pose.has_tf_yaw_in_base) {
        t.linear() = pose.yaw_in_base_rot.toRotationMatrix();
        t.translation() = pose.yaw_in_base_pos.squaredNorm() > 1e-8 ? pose.yaw_in_base_pos
                                                                    : cfg.gimbal_yaw_origin_m;
    } else {
        const Eigen::AngleAxisd r_gy(cfg.yaw_sign * pose.gimbal_yaw, cfg.yaw_axis.normalized());
        t.linear() = r_gy.toRotationMatrix();
        t.translation() = cfg.gimbal_yaw_origin_m;
    }
    return t;
}

// Compute BaseLink <- PitchLink rigid transform (exact SE(3), using /tf if available).
inline Eigen::Isometry3d compute_base_from_pitch(
    const PoseSnapshot& pose, const GimbalExtrinsicsConfig& cfg) {
    Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
    if (pose.has_tf_pitch_in_base) {
        t.linear() = pose.pitch_in_base_rot.toRotationMatrix();
        if (pose.pitch_in_base_pos.squaredNorm() > 1e-8) {
            t.translation() = pose.pitch_in_base_pos;
        } else {
            const auto t_by = compute_base_from_yaw(pose, cfg);
            t.translation() = t_by.translation() + t_by.linear() * cfg.gimbal_pitch_offset_m;
        }
    } else {
        const Eigen::AngleAxisd r_gy(cfg.yaw_sign * pose.gimbal_yaw, cfg.yaw_axis.normalized());
        const Eigen::AngleAxisd r_gp(cfg.pitch_sign * pose.gimbal_pitch, cfg.pitch_axis.normalized());
        t.linear() = (r_gy * r_gp).toRotationMatrix();
        t.translation() = cfg.gimbal_yaw_origin_m + r_gy.toRotationMatrix() * cfg.gimbal_pitch_offset_m;
    }
    return t;
}

// Compute BaseLink <- LidarLink rigid transform T_base_from_lidar(theta_yaw, [theta_pitch]).
inline Eigen::Isometry3d compute_base_from_lidar(
    const PoseSnapshot& pose, const GimbalExtrinsicsConfig& gimbal_cfg,
    const LidarExtrinsicsConfig& lidar_cfg) {
    Eigen::Isometry3d t_mount_from_lidar = Eigen::Isometry3d::Identity();
    t_mount_from_lidar.linear() = rpy_deg_to_rotation(
        lidar_cfg.lidar_roll_deg, lidar_cfg.lidar_pitch_deg, lidar_cfg.lidar_yaw_deg);
    t_mount_from_lidar.translation() = lidar_cfg.lidar_in_mount_m;

    if (lidar_cfg.mount_frame == "base")
        return t_mount_from_lidar;
    if (lidar_cfg.mount_frame == "pitch")
        return compute_base_from_pitch(pose, gimbal_cfg) * t_mount_from_lidar;
    // Default "yaw": mounted on gimbal YawLink.
    return compute_base_from_yaw(pose, gimbal_cfg) * t_mount_from_lidar;
}

// Exact SE(3) forward transform: odom <- base (with dynamic roll/pitch) <- mount (yaw) <- lidar.
inline LidarPoseInOdom compute_lidar_pose_in_odom(
    const PoseSnapshot& pose, const GimbalExtrinsicsConfig& gimbal_cfg,
    const LidarExtrinsicsConfig& lidar_cfg) {
    const Eigen::Matrix3d r_odom_from_base = compute_odom_from_body_rotation(pose);
    const Eigen::Isometry3d t_base_from_lidar =
        compute_base_from_lidar(pose, gimbal_cfg, lidar_cfg);

    LidarPoseInOdom out;
    out.rotation_odom_from_lidar = r_odom_from_base * t_base_from_lidar.linear();
    out.origin_odom = pose.odom_position + r_odom_from_base * t_base_from_lidar.translation();
    return out;
}

// Exact SE(3) inverse recovery from Point-LIO 6-DoF odometry (gravity-aligned odom <- lidar/imu).
// Because Point-LIO tracks the Mid-360 directly in world gravity-aligned odom regardless of how
// fast the gimbal yaw spins or the wheel-leg chassis pitches/rolls/jumps, inverting
// T_base_from_lidar(theta_yaw) yields exact chassis 6-DoF pose and gravity-leveled base heading.
inline BasePoseFromLidar recover_base_pose_from_lio_odom(
    const Eigen::Vector3d& lio_pos_odom, const Eigen::Quaterniond& lio_rot_odom,
    const PoseSnapshot& pose_at_stamp, const GimbalExtrinsicsConfig& gimbal_cfg,
    const LidarExtrinsicsConfig& lidar_cfg) {
    Eigen::Isometry3d t_odom_from_lio = Eigen::Isometry3d::Identity();
    t_odom_from_lio.linear() = lio_rot_odom.normalized().toRotationMatrix();
    t_odom_from_lio.translation() = lio_pos_odom;

    Eigen::Isometry3d t_odom_from_lidar = t_odom_from_lio;
    if (lidar_cfg.point_lio_outputs_imu_frame) {
        // Point-LIO convention: p_imu = R_ext * p_lidar + t_ext => T_imu_from_lidar = (R_ext, t_ext).
        Eigen::Isometry3d t_imu_from_lidar = Eigen::Isometry3d::Identity();
        t_imu_from_lidar.linear() = rpy_deg_to_rotation(
            lidar_cfg.lidar_to_imu_roll_deg, lidar_cfg.lidar_to_imu_pitch_deg,
            lidar_cfg.lidar_to_imu_yaw_deg);
        t_imu_from_lidar.translation() = lidar_cfg.lidar_to_imu_t_m;
        t_odom_from_lidar = t_odom_from_lio * t_imu_from_lidar;
    }

    const Eigen::Isometry3d t_base_from_lidar =
        compute_base_from_lidar(pose_at_stamp, gimbal_cfg, lidar_cfg);
    const Eigen::Isometry3d t_odom_from_base = t_odom_from_lidar * t_base_from_lidar.inverse();

    BasePoseFromLidar out;
    out.rotation_odom_from_lidar = t_odom_from_lidar.linear();
    out.lidar_origin_odom = t_odom_from_lidar.translation();
    out.rotation_odom_from_base = t_odom_from_base.linear();
    out.origin_odom = t_odom_from_base.translation();
    out.base_yaw_odom = extract_horizontal_yaw(out.rotation_odom_from_base);

    // Extract chassis pitch & roll in gravity-leveled chassis frame (positive pitch = nose down).
    const Eigen::Matrix3d r_lvl_from_base =
        Eigen::AngleAxisd(-out.base_yaw_odom, Eigen::Vector3d::UnitZ()).toRotationMatrix()
        * out.rotation_odom_from_base;
    const Eigen::Vector3d xb = r_lvl_from_base.col(0);
    const Eigen::Vector3d yb = r_lvl_from_base.col(1);
    const Eigen::Vector3d zb = r_lvl_from_base.col(2);
    out.base_pitch_rad = std::atan2(-xb.z(), std::hypot(xb.x(), xb.y()));
    out.base_roll_rad = std::atan2(yb.z(), zb.z());
    return out;
}

// Compute gravity-leveled optical rotation R_leveled_from_optical (zero yaw, true roll & pitch).
inline Eigen::Matrix3d compute_camera_leveled_from_optical(
    const PoseSnapshot& pose, const GimbalExtrinsicsConfig& cfg, bool use_camera_imu_attitude) {
    if (use_camera_imu_attitude && pose.has_camera_imu) {
        const Eigen::Vector3d g_cam =
            pose.camera_imu_orientation.conjugate() * (-Eigen::Vector3d::UnitZ());
        return leveled_rotation_from_gravity(g_cam) * optical_to_camera_link_rotation();
    }

    const Eigen::Vector3d g_body = pose.body_orientation.conjugate() * (-Eigen::Vector3d::UnitZ());
    const Eigen::Matrix3d r_lvl_from_body = leveled_rotation_from_gravity(g_body);
    Eigen::Matrix3d r_body_from_mount = Eigen::Matrix3d::Identity();
    if (cfg.camera_mount_frame == "yaw")
        r_body_from_mount = compute_base_from_yaw(pose, cfg).linear();
    else if (cfg.camera_mount_frame != "base")
        r_body_from_mount = compute_base_from_pitch(pose, cfg).linear();

    const Eigen::Matrix3d r_lvl_from_opt_raw =
        r_lvl_from_body * r_body_from_mount * camera_mount_rotation_in_pitch(cfg);
    const Eigen::Vector3d fwd = r_lvl_from_opt_raw.col(2);
    const double yaw = std::atan2(fwd.y(), fwd.x());
    return Eigen::AngleAxisd(-yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix()
         * r_lvl_from_opt_raw;
}

// Build full CameraPoseInOdom without double-counting yaw.
inline CameraPoseInOdom compute_camera_pose_in_odom(
    const PoseSnapshot& pose, const GimbalExtrinsicsConfig& cfg, bool camera_direct_pose,
    bool use_camera_imu_attitude, const Eigen::Vector3d* direct_cam_pos = nullptr,
    double direct_cam_yaw = 0.0) {
    CameraPoseInOdom out;

    const Eigen::Matrix3d r_lvl_from_opt =
        compute_camera_leveled_from_optical(pose, cfg, use_camera_imu_attitude);

    if (camera_direct_pose) {
        const double yaw = direct_cam_pos != nullptr ? direct_cam_yaw : pose.odom_yaw;
        out.rotation_odom_from_optical =
            Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * r_lvl_from_opt;
        out.origin_odom = direct_cam_pos != nullptr ? *direct_cam_pos : pose.odom_position;
    } else {
        Eigen::Isometry3d t_body_from_mount = Eigen::Isometry3d::Identity();
        if (cfg.camera_mount_frame == "yaw")
            t_body_from_mount = compute_base_from_yaw(pose, cfg);
        else if (cfg.camera_mount_frame != "base")
            t_body_from_mount = compute_base_from_pitch(pose, cfg);

        const Eigen::Vector3d cam_in_body =
            t_body_from_mount.translation() + t_body_from_mount.linear() * cfg.camera_in_pitch_m;
        const Eigen::Matrix3d r_odom_from_body = compute_odom_from_body_rotation(pose);

        out.origin_odom = pose.odom_position + r_odom_from_body * cam_in_body;

        if (use_camera_imu_attitude && pose.has_camera_imu) {
            const Eigen::Vector3d mount_fwd_odom =
                r_odom_from_body * (t_body_from_mount.linear() * Eigen::Vector3d::UnitX());
            const double look_yaw =
                std::atan2(mount_fwd_odom.y(), mount_fwd_odom.x()) + cfg.camera_yaw_deg * kDeg2Rad;
            out.rotation_odom_from_optical =
                Eigen::AngleAxisd(look_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix()
                * r_lvl_from_opt;
        } else {
            out.rotation_odom_from_optical =
                r_odom_from_body * t_body_from_mount.linear() * camera_mount_rotation_in_pitch(cfg);
        }
    }

    const Eigen::Vector3d fwd = out.rotation_odom_from_optical.col(2);
    const Eigen::Vector3d right = out.rotation_odom_from_optical.col(0);
    const Eigen::Vector3d down = out.rotation_odom_from_optical.col(1);
    out.look_yaw_odom = std::atan2(fwd.y(), fwd.x());
    out.look_pitch_down_rad = std::atan2(-fwd.z(), std::hypot(fwd.x(), fwd.y()));
    out.look_roll_rad = std::atan2(-right.z(), -down.z());
    return out;
}

// Compute pose in odom for an auxiliary depth camera (chassis-fixed or gimbal-mounted).
inline CameraPoseInOdom compute_aux_camera_pose_in_odom(
    const PoseSnapshot& pose, const GimbalExtrinsicsConfig& gimbal_cfg,
    const AuxCameraExtrinsicsConfig& aux_cfg) {
    Eigen::Isometry3d t_body_from_mount = Eigen::Isometry3d::Identity();
    if (aux_cfg.mount_frame == "yaw")
        t_body_from_mount = compute_base_from_yaw(pose, gimbal_cfg);
    else if (aux_cfg.mount_frame == "pitch")
        t_body_from_mount = compute_base_from_pitch(pose, gimbal_cfg);

    const Eigen::Matrix3d r_odom_from_body = compute_odom_from_body_rotation(pose);
    const Eigen::Matrix3d r_mount_from_opt =
        rpy_deg_to_rotation(aux_cfg.roll_deg, aux_cfg.pitch_down_deg, aux_cfg.yaw_deg)
        * optical_to_camera_link_rotation();

    CameraPoseInOdom out;
    out.origin_odom = pose.odom_position
                    + r_odom_from_body
                          * (t_body_from_mount.translation()
                             + t_body_from_mount.linear() * aux_cfg.position_in_mount_m);
    out.rotation_odom_from_optical = r_odom_from_body * t_body_from_mount.linear() * r_mount_from_opt;

    const Eigen::Vector3d fwd = out.rotation_odom_from_optical.col(2);
    const Eigen::Vector3d right = out.rotation_odom_from_optical.col(0);
    const Eigen::Vector3d down = out.rotation_odom_from_optical.col(1);
    out.look_yaw_odom = std::atan2(fwd.y(), fwd.x());
    out.look_pitch_down_rad = std::atan2(-fwd.z(), std::hypot(fwd.x(), fwd.y()));
    out.look_roll_rad = std::atan2(-right.z(), -down.z());
    return out;
}

// Compact V2.0.2 closed-chain wheel-leg forward kinematics for dynamic base height estimation
// (decoupled from rmcs_core; matches support_geometry.hpp to < 1 mm across full leg travel).
inline std::optional<double> estimate_wheel_leg_base_height_m(
    const rmcs_description::wheel_leg::JointVector& q, const Eigen::Vector3d& gravity_body,
    double wheel_radius_m = 0.06) {
    const bool q_finite =
        std::all_of(q.begin(), q.end(), [](double v) { return std::isfinite(v); });
    if (!q_finite || !gravity_body.allFinite())
        return std::nullopt;
    const double g_norm = gravity_body.norm();
    if (g_norm < 1e-3)
        return std::nullopt;
    const Eigen::Vector3d g = gravity_body / g_norm;

    constexpr int kKnots = 15;
    static constexpr std::array<double, kKnots> kDeltaL{
        -0.155825, -0.012175, 0.121101, 0.246721, 0.366542, 0.481871, 0.593655, 0.702599,
        0.809234,  0.913969,  1.017128, 1.118964, 1.219685, 1.319458, 1.438128};
    static constexpr std::array<double, kKnots> kWxL{
        -0.017094, -0.031687, -0.047638, -0.064824, -0.083115, -0.102372, -0.122448, -0.143190,
        -0.164441, -0.186039, -0.207818, -0.229615, -0.251262, -0.272595, -0.297552};
    static constexpr std::array<double, kKnots> kWzL{
        -0.159924, -0.176131, -0.191006, -0.204433, -0.216311, -0.226550, -0.235072, -0.241811,
        -0.246717, -0.249752, -0.250894, -0.250133, -0.247475, -0.242940, -0.235072};

    constexpr double kTau = 2.0 * kPi;
    double h_sum = 0.0;
    int valid_legs = 0;

    for (int side = 0; side < 2; ++side) {
        const double sign = side == 0 ? 1.0 : -1.0;
        const int hip_idx = 2 * side;
        double delta_signed = sign * (q[hip_idx + 1] - q[hip_idx]);
        delta_signed += std::nearbyint((0.64 - delta_signed) / kTau) * kTau;
        if (delta_signed < kDeltaL.front() - 0.15 || delta_signed > kDeltaL.back() + 0.15)
            continue;

        const double d_clamped = std::clamp(delta_signed, kDeltaL.front(), kDeltaL.back());
        const auto it = std::lower_bound(kDeltaL.begin(), kDeltaL.end(), d_clamped);
        const std::size_t upper =
            std::clamp<std::size_t>(static_cast<std::size_t>(it - kDeltaL.begin()), 1, kKnots - 1);
        const std::size_t lower = upper - 1;
        const double t =
            (d_clamped - kDeltaL[lower]) / std::max(kDeltaL[upper] - kDeltaL[lower], 1e-9);

        const Eigen::Vector3d hip_origin(0.0, sign * 0.1833, -0.00083 * sign);
        const Eigen::Vector3d wheel_zero(
            kWxL[lower] + t * (kWxL[upper] - kWxL[lower]), sign * 0.198,
            kWzL[lower] + t * (kWzL[upper] - kWzL[lower]));
        const Eigen::Vector3d hip_axis(0.0, sign, 0.0);

        const Eigen::Vector3d rel = wheel_zero - hip_origin;
        const double angle = q[hip_idx];
        const Eigen::Vector3d rotated = std::cos(angle) * rel + std::sin(angle) * hip_axis.cross(rel)
                                      + (1.0 - std::cos(angle)) * hip_axis * hip_axis.dot(rel);
        const Eigen::Vector3d wheel_center = hip_origin + rotated;
        const double axle_g = g.dot(hip_axis);
        const double leg_h =
            wheel_center.dot(g) + wheel_radius_m * std::sqrt(std::max(0.0, 1.0 - axle_g * axle_g));
        if (std::isfinite(leg_h) && leg_h > 0.10 && leg_h < 0.70) {
            h_sum += leg_h;
            ++valid_legs;
        }
    }

    if (valid_legs == 0)
        return std::nullopt;
    return h_sum / static_cast<double>(valid_legs);
}

class PoseHistoryBuffer {
public:
    using Clock = std::chrono::steady_clock;

    explicit PoseHistoryBuffer(std::size_t capacity = 2048)
        : capacity_(std::max<std::size_t>(capacity, 16)) {}

    void clear() {
        const std::scoped_lock lock(mutex_);
        buffer_.clear();
    }

    void push(const PoseSnapshot& snapshot) {
        if (!snapshot.valid)
            return;
        const std::scoped_lock lock(mutex_);
        if (!buffer_.empty() && snapshot.timestamp < buffer_.back().timestamp)
            return;
        buffer_.push_back(snapshot);
        while (buffer_.size() > capacity_)
            buffer_.pop_front();
    }

    [[nodiscard]] std::optional<PoseSnapshot> lookup(Clock::time_point target) const {
        const std::scoped_lock lock(mutex_);
        if (buffer_.empty())
            return std::nullopt;
        if (target <= buffer_.front().timestamp)
            return buffer_.front();
        if (target >= buffer_.back().timestamp)
            return buffer_.back();

        const auto right = std::lower_bound(
            buffer_.begin(), buffer_.end(), target,
            [](const PoseSnapshot& s, Clock::time_point t) { return s.timestamp < t; });
        if (right == buffer_.begin())
            return *right;
        if (right == buffer_.end())
            return buffer_.back();

        const auto left = right - 1;
        const double span =
            std::chrono::duration<double>(right->timestamp - left->timestamp).count();
        const double alpha =
            span > 1e-9
                ? std::clamp(
                      std::chrono::duration<double>(target - left->timestamp).count() / span, 0.0,
                      1.0)
                : 0.0;

        PoseSnapshot out;
        out.timestamp = target;
        out.odom_position =
            left->odom_position + alpha * (right->odom_position - left->odom_position);
        out.odom_yaw = left->odom_yaw + alpha * wrap_angle_diff(right->odom_yaw, left->odom_yaw);
        out.body_orientation = left->body_orientation.slerp(alpha, right->body_orientation);
        out.has_camera_imu = left->has_camera_imu && right->has_camera_imu;
        if (out.has_camera_imu) {
            out.camera_imu_orientation =
                left->camera_imu_orientation.slerp(alpha, right->camera_imu_orientation);
            out.camera_imu_yaw =
                left->camera_imu_yaw
                + alpha * wrap_angle_diff(right->camera_imu_yaw, left->camera_imu_yaw);
        }
        out.has_tf_yaw_in_base = left->has_tf_yaw_in_base && right->has_tf_yaw_in_base;
        if (out.has_tf_yaw_in_base) {
            out.yaw_in_base_rot = left->yaw_in_base_rot.slerp(alpha, right->yaw_in_base_rot);
            out.yaw_in_base_pos = left->yaw_in_base_pos
                                + alpha * (right->yaw_in_base_pos - left->yaw_in_base_pos);
        }
        out.has_tf_pitch_in_base = left->has_tf_pitch_in_base && right->has_tf_pitch_in_base;
        if (out.has_tf_pitch_in_base) {
            out.pitch_in_base_rot = left->pitch_in_base_rot.slerp(alpha, right->pitch_in_base_rot);
            out.pitch_in_base_pos = left->pitch_in_base_pos
                                  + alpha * (right->pitch_in_base_pos - left->pitch_in_base_pos);
        }
        out.gimbal_yaw =
            left->gimbal_yaw + alpha * wrap_angle_diff(right->gimbal_yaw, left->gimbal_yaw);
        out.gimbal_pitch = left->gimbal_pitch + alpha * (right->gimbal_pitch - left->gimbal_pitch);
        out.has_leg_height = left->has_leg_height && right->has_leg_height;
        out.leg_height_m = left->leg_height_m + alpha * (right->leg_height_m - left->leg_height_m);
        out.has_chassis_height_tof = left->has_chassis_height_tof && right->has_chassis_height_tof;
        out.chassis_height_tof_m =
            left->chassis_height_tof_m
            + alpha * (right->chassis_height_tof_m - left->chassis_height_tof_m);
        out.has_front_distance_tof = left->has_front_distance_tof && right->has_front_distance_tof;
        out.front_distance_tof_m =
            left->front_distance_tof_m
            + alpha * (right->front_distance_tof_m - left->front_distance_tof_m);
        out.valid = true;
        return out;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::deque<PoseSnapshot> buffer_;
};

} // namespace rmcs_elevation_mapping::kernel
