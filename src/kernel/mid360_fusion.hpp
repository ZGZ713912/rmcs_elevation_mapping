#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <eigen3/Eigen/Core>
#include <eigen3/Eigen/Geometry>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include "kernel/gimbal_kinematics.hpp"

namespace rmcs_elevation_mapping::kernel {

struct RawLidarPoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    std::uint32_t offset_time_ns = 0;
    std::uint8_t tag = 0;
};

struct LidarScanPacket {
    using Clock = std::chrono::steady_clock;

    enum class SourceKind {
        kPointLioOdomCloud, // Undistorted point cloud already in gravity-aligned Point-LIO odom.
        kRawLivoxCustom,    // Raw Mid-360 scan in lidar frame with per-point offset_time_ns.
    };

    SourceKind kind = SourceKind::kPointLioOdomCloud;
    Clock::time_point stamp{}; // Aligned to RMCS steady_clock (scan end for LIO, scan start for raw).
    std::uint64_t sequence = 0;
    std::vector<RawLidarPoint> points;
};

using LidarScanPacketPtr = std::shared_ptr<const LidarScanPacket>;

struct LioOdometrySample {
    using Clock = std::chrono::steady_clock;

    Clock::time_point stamp{};
    Eigen::Vector3d position_odom = Eigen::Vector3d::Zero();
    Eigen::Quaterniond orientation_odom = Eigen::Quaterniond::Identity();
    bool valid = false;
};

// Tracks offset between an external ROS/Livox nanosecond timestamp and RMCS steady_clock using
// a one-sided minimum-delay filter (fast catch-up on shorter transport latency, slow drift track).
class ClockOffsetEstimator {
public:
    using Clock = std::chrono::steady_clock;

    void reset() noexcept {
        initialized_ = false;
        offset_ns_ = 0.0;
    }

    Clock::time_point align_to_steady(std::int64_t external_ns, Clock::time_point recv_steady) {
        const double recv_ns = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(recv_steady.time_since_epoch())
                .count());
        const double sample_offset = recv_ns - static_cast<double>(external_ns);
        if (!initialized_ || std::abs(sample_offset - offset_ns_) > 5.0e8) {
            offset_ns_ = sample_offset;
            initialized_ = true;
        } else if (sample_offset < offset_ns_) {
            // Shorter observed delay -> tighter estimate of true clock offset.
            offset_ns_ = 0.65 * offset_ns_ + 0.35 * sample_offset;
        } else {
            // Slow upward tracking to absorb clock rate skew without absorbing network jitter.
            offset_ns_ = 0.995 * offset_ns_ + 0.005 * sample_offset;
        }
        const auto aligned_ns = static_cast<std::int64_t>(
            std::llround(static_cast<double>(external_ns) + offset_ns_));
        return Clock::time_point{std::chrono::nanoseconds{aligned_ns}};
    }

private:
    bool initialized_ = false;
    double offset_ns_ = 0.0;
};

// Livox Mid-360 point tag check: bits 4..5 encode spatial/atmospheric noise (0 = normal return).
inline bool is_valid_livox_tag(std::uint8_t tag) noexcept {
    return (tag & 0x30u) == 0u;
}

// Fast zero-PCL-overhead parser for little-endian FLOAT32 x/y/z PointCloud2 messages
// (e.g., Point-LIO's /cloud_registered_undistort or /cloud_registered).
inline bool parse_pointcloud2_xyz(
    const sensor_msgs::msg::PointCloud2& msg, std::vector<RawLidarPoint>& out_points,
    int stride = 1) {
    out_points.clear();
    if (msg.is_bigendian || msg.point_step < 12 || msg.width == 0 || msg.height == 0)
        return false;
    if (static_cast<std::uint64_t>(msg.width) * msg.point_step > msg.row_step
        || static_cast<std::uint64_t>(msg.height) * msg.row_step > msg.data.size()) {
        return false;
    }

    std::array<std::size_t, 3> offsets{};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto it = std::find_if(msg.fields.begin(), msg.fields.end(), [i](const auto& f) {
            return f.name.size() == 1 && f.name[0] == "xyz"[i];
        });
        if (it == msg.fields.end() || it->datatype != sensor_msgs::msg::PointField::FLOAT32
            || it->count != 1 || it->offset > msg.point_step - sizeof(float)) {
            return false;
        }
        offsets[i] = it->offset;
    }

    const std::size_t step = static_cast<std::size_t>(std::max(1, stride));
    const std::size_t total = static_cast<std::size_t>(msg.width) * msg.height;
    out_points.reserve(total / step + 1);

    std::size_t linear_idx = 0;
    for (std::size_t row = 0; row < msg.height; ++row) {
        const std::uint8_t* row_ptr = msg.data.data() + row * msg.row_step;
        for (std::size_t col = 0; col < msg.width; ++col, ++linear_idx) {
            if ((linear_idx % step) != 0)
                continue;
            const std::uint8_t* ptr = row_ptr + col * msg.point_step;
            float x = 0.0f, y = 0.0f, z = 0.0f;
            std::memcpy(&x, ptr + offsets[0], sizeof(float));
            std::memcpy(&y, ptr + offsets[1], sizeof(float));
            std::memcpy(&z, ptr + offsets[2], sizeof(float));
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            if (x * x + y * y + z * z < 1e-6f)
                continue;
            out_points.push_back(RawLidarPoint{x, y, z, 0u, 0u});
        }
    }
    return !out_points.empty();
}

// Per-point SE(3) deskewing of raw Mid-360 CustomMsg scan mounted on gimbal YawLink (or BaseLink)
// using RMCS 1 kHz PoseHistoryBuffer (handles simultaneous gimbal yaw spin + chassis roll/pitch).
// Caches SE(3) poses on 1 ms knots (only ~20-100 buffer lookups per scan) and applies fast
// continuous NLERP + LERP per point so violent pitch/roll/yaw motion has sub-millimeter accuracy.
inline std::size_t deskew_raw_lidar_scan_to_odom(
    const LidarScanPacket& scan, const PoseHistoryBuffer& pose_history,
    const PoseSnapshot& fallback_pose, const GimbalExtrinsicsConfig& gimbal_cfg,
    const LidarExtrinsicsConfig& lidar_cfg, std::vector<Eigen::Vector3f>& out_odom_points,
    Eigen::Vector3d& out_sensor_origin_odom, double bucket_ms = 1.0, int stride = 1) {
    out_odom_points.clear();
    if (scan.points.empty())
        return 0;

    std::uint32_t max_offset_ns = 0;
    for (const auto& pt : scan.points)
        max_offset_ns = std::max(max_offset_ns, pt.offset_time_ns);

    const std::uint64_t bucket_ns =
        static_cast<std::uint64_t>(std::max(0.25, bucket_ms) * 1.0e6);
    const std::size_t num_knots = std::clamp<std::size_t>(
        static_cast<std::size_t>((max_offset_ns + bucket_ns - 1) / bucket_ns) + 1, 2, 513);

    std::vector<Eigen::Quaterniond> knot_rot(num_knots);
    std::vector<Eigen::Vector3d> knot_pos(num_knots);
    for (std::size_t k = 0; k < num_knots; ++k) {
        const auto t_k = scan.stamp + std::chrono::nanoseconds{k * bucket_ns};
        const auto snap = pose_history.lookup(t_k).value_or(fallback_pose);
        const auto lp = compute_lidar_pose_in_odom(snap, gimbal_cfg, lidar_cfg);
        knot_rot[k] = Eigen::Quaterniond(lp.rotation_odom_from_lidar).normalized();
        if (k > 0 && knot_rot[k - 1].dot(knot_rot[k]) < 0.0)
            knot_rot[k].coeffs() = -knot_rot[k].coeffs();
        knot_pos[k] = lp.origin_odom;
    }

    const std::size_t step = static_cast<std::size_t>(std::max(1, stride));
    const double inv_bucket_ns = 1.0 / static_cast<double>(bucket_ns);
    out_odom_points.reserve(scan.points.size() / step + 1);

    for (std::size_t i = 0; i < scan.points.size(); i += step) {
        const auto& pt = scan.points[i];
        if (!is_valid_livox_tag(pt.tag))
            continue;
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;
        const float r2 = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
        if (r2 < 1e-4f)
            continue;
        const double u = static_cast<double>(pt.offset_time_ns) * inv_bucket_ns;
        const std::size_t k0 =
            std::min<std::size_t>(static_cast<std::size_t>(u), num_knots - 2);
        const double alpha = std::clamp(u - static_cast<double>(k0), 0.0, 1.0);
        Eigen::Quaterniond q;
        q.coeffs() = (1.0 - alpha) * knot_rot[k0].coeffs() + alpha * knot_rot[k0 + 1].coeffs();
        q.normalize();
        const Eigen::Vector3d t = knot_pos[k0] + alpha * (knot_pos[k0 + 1] - knot_pos[k0]);
        const Eigen::Vector3d p_odom = q * Eigen::Vector3d{pt.x, pt.y, pt.z} + t;
        out_odom_points.emplace_back(
            static_cast<float>(p_odom.x()), static_cast<float>(p_odom.y()),
            static_cast<float>(p_odom.z()));
    }

    out_sensor_origin_odom = knot_pos.back();
    return out_odom_points.size();
}

// Estimate vertical base height above ground from downward-pointing chassis ToF, compensating for
// dynamic chassis roll & pitch via gravity vector in body frame.
inline std::optional<double> estimate_base_height_from_tof(
    double raw_tof_distance_m, const Eigen::Vector3d& gravity_body,
    const TofExtrinsicsConfig& cfg) {
    if (!cfg.enable_chassis_height_tof || !std::isfinite(raw_tof_distance_m)
        || raw_tof_distance_m < cfg.height_tof_min_m || raw_tof_distance_m > cfg.height_tof_max_m) {
        return std::nullopt;
    }
    const double g_norm = gravity_body.norm();
    if (!gravity_body.allFinite() || g_norm < 1e-3)
        return std::nullopt;
    const Eigen::Vector3d g = gravity_body / g_norm;
    // Downward ToF shoots along body -Z; vertical projection onto gravity is (-e_z) . g = -g.z().
    const double cos_tilt = -g.z();
    if (cos_tilt < 0.5) // > 60 deg tilt: downward ToF ray no longer hits under-chassis ground.
        return std::nullopt;
    // Ray hit point in body frame is p_hit_b = origin_b + (0, 0, -d); vertical height of base above
    // hit point along -g is (p_hit_b).dot(g).
    const Eigen::Vector3d hit_body =
        cfg.height_tof_in_base_m + Eigen::Vector3d{0.0, 0.0, -raw_tof_distance_m};
    const double h_m = hit_body.dot(g);
    if (!std::isfinite(h_m) || h_m < 0.08 || h_m > 1.20)
        return std::nullopt;
    return h_m;
}

// Project forward chassis ToF return into odom frame, accounting for chassis dynamic roll/pitch.
inline std::optional<std::pair<Eigen::Vector3f, Eigen::Vector3d>> project_front_tof_to_odom(
    const PoseSnapshot& pose, double raw_front_tof_m, const TofExtrinsicsConfig& cfg) {
    if (!cfg.enable_front_distance_tof || !pose.valid || !std::isfinite(raw_front_tof_m)
        || raw_front_tof_m < cfg.front_tof_min_m || raw_front_tof_m > cfg.front_tof_max_m) {
        return std::nullopt;
    }
    const Eigen::Matrix3d r_odom_from_body = compute_odom_from_body_rotation(pose);
    const Eigen::Matrix3d r_body_from_tof =
        rpy_deg_to_rotation(0.0, cfg.front_tof_pitch_down_deg, cfg.front_tof_yaw_deg);
    const Eigen::Vector3d origin_odom =
        pose.odom_position + r_odom_from_body * cfg.front_tof_in_base_m;
    const Eigen::Vector3d dir_odom =
        r_odom_from_body * (r_body_from_tof * Eigen::Vector3d::UnitX());
    const Eigen::Vector3d hit_odom = origin_odom + dir_odom * raw_front_tof_m;
    return std::make_pair(
        Eigen::Vector3f{
            static_cast<float>(hit_odom.x()), static_cast<float>(hit_odom.y()),
            static_cast<float>(hit_odom.z())},
        origin_odom);
}

} // namespace rmcs_elevation_mapping::kernel
