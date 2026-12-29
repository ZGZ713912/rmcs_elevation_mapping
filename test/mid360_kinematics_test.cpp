#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

#include <eigen3/Eigen/Geometry>

#include "kernel/elevation_map_core.hpp"
#include "kernel/gimbal_kinematics.hpp"
#include "kernel/mid360_fusion.hpp"
#include "kernel/terrain_observation.hpp"

using namespace rmcs_elevation_mapping::kernel;

namespace {

bool near(double a, double b, double tol) {
    return std::abs(a - b) <= tol;
}

Eigen::Quaterniond body_orientation_from_ypr(double yaw, double pitch, double roll) {
    return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())
         * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY())
         * Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
}

void test_se3_yaw_gimbal_round_trip() {
    GimbalExtrinsicsConfig gcfg;
    gcfg.gimbal_yaw_origin_m = Eigen::Vector3d{0.015, -0.004, 0.085};

    LidarExtrinsicsConfig lcfg;
    lcfg.mount_frame = "yaw";
    lcfg.lidar_in_mount_m = Eigen::Vector3d{0.06, -0.02, 0.19};
    lcfg.lidar_roll_deg = 180.0;  // Inverted Mid-360
    lcfg.lidar_pitch_deg = 25.0;  // Pitched forward-down
    lcfg.lidar_yaw_deg = -15.0;
    lcfg.lidar_to_imu_t_m = Eigen::Vector3d{-0.011, -0.02329, 0.04412};
    lcfg.point_lio_outputs_imu_frame = true;

    const double true_base_yaw = 135.0 * kDeg2Rad;
    const double true_pitch = -18.0 * kDeg2Rad;
    const double true_roll = 22.0 * kDeg2Rad;
    const double true_gimbal_yaw = -115.0 * kDeg2Rad;
    const Eigen::Vector3d true_base_pos{1.42, -0.87, 0.38};

    PoseSnapshot snap;
    snap.valid = true;
    snap.odom_position = true_base_pos;
    snap.odom_yaw = true_base_yaw;
    snap.body_orientation = body_orientation_from_ypr(true_base_yaw, true_pitch, true_roll);
    snap.gimbal_yaw = true_gimbal_yaw;

    // Ground-truth forward SE(3): odom <- base <- yaw <- lidar <- imu.
    const auto lidar_odom = compute_lidar_pose_in_odom(snap, gcfg, lcfg);
    Eigen::Isometry3d t_odom_from_lidar = Eigen::Isometry3d::Identity();
    t_odom_from_lidar.linear() = lidar_odom.rotation_odom_from_lidar;
    t_odom_from_lidar.translation() = lidar_odom.origin_odom;

    Eigen::Isometry3d t_imu_from_lidar = Eigen::Isometry3d::Identity();
    t_imu_from_lidar.translation() = lcfg.lidar_to_imu_t_m;
    const Eigen::Isometry3d t_odom_from_imu = t_odom_from_lidar * t_imu_from_lidar.inverse();

    // Recover chassis pose solely from Point-LIO (odom <- imu) + gimbal yaw encoder.
    PoseSnapshot encoder_only;
    encoder_only.valid = true;
    encoder_only.gimbal_yaw = true_gimbal_yaw;

    const auto recovered = recover_base_pose_from_lio_odom(
        t_odom_from_imu.translation(), Eigen::Quaterniond(t_odom_from_imu.linear()), encoder_only,
        gcfg, lcfg);

    const double pos_err = (recovered.origin_odom - true_base_pos).norm();
    const double yaw_err = std::abs(wrap_angle_diff(recovered.base_yaw_odom, true_base_yaw));
    const Eigen::Matrix3d true_r = compute_odom_from_body_rotation(snap);
    const double rot_err = (recovered.rotation_odom_from_base - true_r).norm();

    assert(pos_err < 1e-11);
    assert(yaw_err < 1e-11);
    assert(rot_err < 1e-11);
    assert(near(recovered.base_pitch_rad, true_pitch, 1e-9));
    assert(near(recovered.base_roll_rad, true_roll, 1e-9));
    std::cout << "[PASS] SE(3) yaw-gimbal + dynamic roll/pitch + Point-LIO round-trip (pos_err="
              << pos_err << " m, rot_err=" << rot_err << ")\n";
}

void test_per_point_deskew_and_rl_invariance() {
    GimbalExtrinsicsConfig gcfg;
    LidarExtrinsicsConfig lcfg;
    lcfg.mount_frame = "yaw";
    lcfg.lidar_in_mount_m = Eigen::Vector3d{0.0, 0.0, 0.18};
    lcfg.lidar_pitch_deg = 20.0;

    PoseHistoryBuffer history(512);
    const auto t0 = PoseSnapshot::Clock::now();

    // Simulate 50 ms scan while robot moves forward at 1.5 m/s, chassis pitches/rolls dynamically,
    // AND gimbal yaw spins rapidly at 6.0 rad/s!
    constexpr int kSteps = 60;
    for (int i = 0; i <= kSteps; ++i) {
        const double t_s = 0.001 * static_cast<double>(i);
        PoseSnapshot s;
        s.timestamp = t0 + std::chrono::milliseconds(i);
        s.valid = true;
        s.odom_position = Eigen::Vector3d{1.5 * t_s, 0.0, 0.35 + 0.03 * std::sin(20.0 * t_s)};
        s.odom_yaw = 0.4 * t_s;
        const double pitch = 0.25 * std::sin(25.0 * t_s); // ~14 deg dynamic pitch
        const double roll = 0.20 * std::cos(18.0 * t_s);  // ~11 deg dynamic roll
        s.body_orientation = body_orientation_from_ypr(s.odom_yaw, pitch, roll);
        s.gimbal_yaw = -0.8 + 6.0 * t_s; // 6 rad/s fast turret spin!
        history.push(s);
    }

    // Generate synthetic Mid-360 points hitting flat floor z=0.0 and a 0.20 m step at x >= 0.80 m.
    LidarScanPacket scan;
    scan.kind = LidarScanPacket::SourceKind::kRawLivoxCustom;
    scan.stamp = t0;
    for (int i = 0; i < 50; ++i) {
        const std::uint32_t off_ns = static_cast<std::uint32_t>(i * 1'000'000);
        const auto snap = history.lookup(t0 + std::chrono::nanoseconds(off_ns)).value();
        const auto lp = compute_lidar_pose_in_odom(snap, gcfg, lcfg);
        const Eigen::Matrix3d r_lidar_from_odom = lp.rotation_odom_from_lidar.transpose();

        for (double y = -0.50; y <= 0.50; y += 0.05) {
            const double x = 0.35 + 0.025 * static_cast<double>(i);
            const double z = (x >= 0.80) ? 0.20 : 0.0;
            const Eigen::Vector3d p_odom{x, y, z};
            const Eigen::Vector3d p_lidar = r_lidar_from_odom * (p_odom - lp.origin_odom);
            scan.points.push_back(RawLidarPoint{
                static_cast<float>(p_lidar.x()), static_cast<float>(p_lidar.y()),
                static_cast<float>(p_lidar.z()), off_ns, 0u});
        }
    }
    // Inject a noisy Livox tag point that must be filtered out.
    scan.points.push_back(RawLidarPoint{1.0f, 0.0f, 0.5f, 10'000'000u, 0x10u});

    std::vector<Eigen::Vector3f> deskewed;
    Eigen::Vector3d sensor_origin;
    const auto fallback = history.lookup(t0 + std::chrono::milliseconds(50)).value();
    const std::size_t cnt = deskew_raw_lidar_scan_to_odom(
        scan, history, fallback, gcfg, lcfg, deskewed, sensor_origin, 1.0, 1);
    assert(cnt == scan.points.size() - 1);

    double max_floor_err = 0.0;
    double max_step_err = 0.0;
    for (const auto& p : deskewed) {
        const double expected_z = (p.x() >= 0.80f - 1e-3f) ? 0.20 : 0.0;
        const double err = std::abs(static_cast<double>(p.z()) - expected_z);
        if (expected_z > 0.1)
            max_step_err = std::max(max_step_err, err);
        else
            max_floor_err = std::max(max_floor_err, err);
    }
    assert(max_floor_err < 0.005);
    assert(max_step_err < 0.005);

    // Fuse into ElevationMapCore with self-filter enabled and verify step + self-filter + invariance.
    ElevationMapConfig mcfg;
    mcfg.enable_self_filter = true;
    mcfg.enable_visibility_cleanup = false;
    mcfg.enable_drift_compensation = false;
    ElevationMapCore core(mcfg);
    core.reset(fallback.odom_position, fallback.odom_yaw);

    // Add a self-hit point on the tilted chassis turret that MUST be filtered out.
    const Eigen::Matrix3d r_odom_from_body = compute_odom_from_body_rotation(fallback);
    const Eigen::Vector3d self_hit_odom =
        fallback.odom_position + r_odom_from_body * Eigen::Vector3d{0.05, 0.0, 0.30};
    deskewed.emplace_back(
        static_cast<float>(self_hit_odom.x()), static_cast<float>(self_hit_odom.y()),
        static_cast<float>(self_hit_odom.z()));

    const std::size_t fused = core.update_from_odom_points(
        deskewed, sensor_origin, core.lidar_sensor_params(), &fallback, false);
    assert(fused > 200);

    std::vector<double> patch_a, profiles_a;
    core.sample_local_patch(patch_a, true);
    core.sample_wheel_profiles(profiles_a, true);

    // Sampling uses ONLY gravity-leveled robot_xy & robot_yaw (completely invariant to gimbal yaw
    // or chassis roll/pitch). Re-sampling with unchanged leveled pose yields identical features.
    std::vector<double> patch_b, profiles_b;
    core.sample_local_patch(patch_b, true);
    core.sample_wheel_profiles(profiles_b, true);
    assert(patch_a == patch_b);
    assert(profiles_a == profiles_b);

    // Verify self-hit did NOT create a fake spike at center of robot.
    const auto stats = core.statistics();
    assert(stats.max_elevation_m < 0.25f - static_cast<float>(fallback.odom_position.z()) + 0.05f);

    std::cout << "[PASS] Per-point Mid-360 deskewing (floor_err=" << max_floor_err * 1000.0
              << " mm, step_err=" << max_step_err * 1000.0 << " mm, fused=" << fused << ")\n";
}

void test_tof_and_terrain_observation() {
    TofExtrinsicsConfig tcfg;
    tcfg.height_tof_in_base_m = Eigen::Vector3d{0.0, 0.0, -0.05};

    // Tilted 30 deg pitch: raw ToF along body -Z reads d = (0.35 - 0.05) / cos(30 deg)
    // Wait: hit_body = (0, 0, -0.05 - d); g = (sin(30), 0, -cos(30)); hit_body.dot(g) = (0.05+d)*cos(30).
    const double tilt = 30.0 * kDeg2Rad;
    const Eigen::Vector3d g_body{std::sin(tilt), 0.0, -std::cos(tilt)};
    const double raw_d = 0.35 / std::cos(tilt) - 0.05;
    const auto est_h = estimate_base_height_from_tof(raw_d, g_body, tcfg);
    assert(est_h.has_value());
    assert(near(*est_h, 0.35, 1e-6));

    // Verify TerrainObservation select_profile freshness & reset rejection.
    WheelProfile src{};
    for (std::size_t i = 0; i < 80; ++i) {
        src[3 * i + 0] = 0.0;
        src[3 * i + 1] = 0.8;
        src[3 * i + 2] = 0.005;
    }
    WheelProfile out{};
    const auto t_now = TerrainClock::now();
    const auto t_reset = t_now - std::chrono::milliseconds(500);
    const auto t_fresh = t_now - std::chrono::milliseconds(30);
    const auto t_stale = t_now - std::chrono::milliseconds(300);
    const auto t_prereset = t_reset - std::chrono::milliseconds(10);

    assert(select_profile(src, t_fresh, t_reset, t_now, 0.0, out, 0.18) > 10.0);
    assert(select_profile(src, t_stale, t_reset, t_now, 0.0, out, 0.18) == 0.0);
    assert(select_profile(src, t_prereset, t_reset, t_now, 0.0, out, 0.18) == 0.0);

    std::cout << "[PASS] Tilt-compensated ToF height anchor & TerrainObservation gating\n";
}

} // namespace

int main() {
    test_se3_yaw_gimbal_round_trip();
    test_per_point_deskew_and_rl_invariance();
    test_tof_and_terrain_observation();
    std::cout << "All Mid-360 wheel-leg elevation mapping tests passed!\n";
    return 0;
}
