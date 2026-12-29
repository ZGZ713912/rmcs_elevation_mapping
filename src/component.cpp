#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include <eigen3/Eigen/Geometry>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/qos.hpp>
#include <rclcpp/subscription.hpp>
#include <realsense_camera/depth_frame.hpp>
#include <rmcs_description/tf_description.hpp>
#include <rmcs_description/wheel_leg.hpp>
#include <rmcs_executor/component.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#ifdef RMCS_ELEVATION_HAS_LIVOX_DRIVER2
#include <livox_ros_driver2/msg/custom_msg.hpp>
#endif

#include "kernel/elevation_map_core.hpp"
#include "kernel/gimbal_kinematics.hpp"
#include "kernel/mid360_fusion.hpp"
#include "kernel/visual_inertial_odometry.hpp"
#include "module/visualization/stream_publisher.hpp"

namespace rmcs_elevation_mapping {

class ElevationMapperComponent
    : public rmcs_executor::Component
    , public rclcpp::Node {
    using Clock = std::chrono::steady_clock;

public:
    explicit ElevationMapperComponent()
        : Node(
              get_component_name(),
              rclcpp::NodeOptions{}.automatically_declare_parameters_from_overrides(true)) {
        load_parameters();
        map_core_ = std::make_unique<kernel::ElevationMapCore>(map_cfg_);
        vio_ = std::make_unique<kernel::VisualInertialOdometry>(vio_cfg_);
        stream_pub_ = std::make_unique<visualization::StreamPublisher>(stream_cfg_);

        // Primary depth camera & internal IMU interfaces (optional so Mid-360-only works cleanly).
        register_input("/perception/depth_camera/frame", depth_frame_, false);
        register_input("/perception/depth_camera/frame_sequence", camera_frame_sequence_, false);
        register_input("/perception/depth_camera/healthy", camera_healthy_, false);
        register_input("/perception/depth_camera/imu/healthy", camera_imu_healthy_, false);
        register_input("/perception/depth_camera/imu/quaternion", camera_imu_quaternion_, false);
        register_input("/perception/depth_camera/imu/angular_velocity", camera_imu_gyro_, false);

        // Optional auxiliary depth camera (e.g., chassis-mounted rear/front blind-spot D435i).
        register_input("/perception/depth_camera_aux/frame", aux_depth_frame_, false);
        register_input(
            "/perception/depth_camera_aux/frame_sequence", aux_camera_frame_sequence_, false);
        register_input("/perception/depth_camera_aux/healthy", aux_camera_healthy_, false);

        // RMCS TF, wheel-leg IMU/FK, gimbal joint angles, and chassis ToF interfaces.
        register_input("/tf", tf_, false);
        register_input("/wheel_leg/imu/quaternion", chassis_imu_quaternion_, false);
        register_input("/wheel_leg/imu/angular_velocity", chassis_imu_gyro_, false);
        register_input("/wheel_leg/state/position", wheel_leg_position_, false);
        register_input("/wheel_leg/state/velocity", wheel_leg_velocity_, false);
        register_input("/wheel_leg/state/gravity", wheel_leg_gravity_, false);
        register_input("/gimbal/yaw/angle", gimbal_yaw_angle_, false);
        register_input("/gimbal/pitch/angle", gimbal_pitch_angle_, false);
        register_input("/chassis/tof/chassis_height/distance", chassis_height_tof_, false);
        register_input("/chassis/tof/front_distance/distance", front_distance_tof_, false);
        register_input("/chassis/reset_count", reset_count_, false);
        register_input("/predefined/update_rate", update_rate_, false);

        const std::size_t local_dim =
            static_cast<std::size_t>(4 * map_cfg_.local_nx() * map_cfg_.local_ny());
        const std::size_t profile_dim = static_cast<std::size_t>(2 * map_cfg_.profile_points() * 3);

        register_output(
            "/wheel_leg/perception/elevation_map", local_patch_output_,
            std::vector<double>(local_dim, 0.0));
        register_output(
            "/wheel_leg/perception/wheel_profiles", wheel_profiles_output_,
            std::vector<double>(profile_dim, 0.0));
        register_output(
            "/wheel_leg/perception/elevation_stamp", elevation_stamp_output_, Clock::time_point{});
        register_output(
            "/wheel_leg/perception/depth_exposure", depth_exposure_output_, Clock::time_point{});
        register_output("/wheel_leg/perception/elevation_valid", elevation_valid_, false);
        register_output("/wheel_leg/perception/lidar_healthy", lidar_healthy_output_, false);
        register_output("/wheel_leg/perception/lio_tracking_ok", lio_tracking_output_, false);
        register_output(
            "/wheel_leg/perception/under_chassis_coverage", under_chassis_coverage_, 0.0);
        register_output(
            "/wheel_leg/perception/base_height_m", base_height_output_,
            extrinsics_.nominal_base_height_m);
        register_output("/wheel_leg/perception/vio_tracking_ok", vio_tracking_output_, false);
        register_output(
            "/wheel_leg/perception/frame_sequence", map_frame_sequence_, std::size_t{0});

        setup_lidar_subscriptions();

        if (publish_ros_topics_) {
            elevation_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
                "/wheel_leg/perception/elevation_cloud", rclcpp::SensorDataQoS());
            local_patch_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
                "/wheel_leg/perception/local_patch_cloud", rclcpp::SensorDataQoS());
            elevation_grid_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>(
                "/wheel_leg/perception/elevation_grid", rclcpp::SensorDataQoS());
        }

        worker_thread_ =
            std::jthread{[this](const std::stop_token& stop_token) { worker_loop(stop_token); }};
    }

    ~ElevationMapperComponent() override {
        if (worker_thread_.joinable()) {
            worker_thread_.request_stop();
            work_cv_.notify_all();
            worker_thread_.join();
        }
    }

    void before_updating() override {
        if (update_rate_.ready() && std::isfinite(*update_rate_) && *update_rate_ > 0.0)
            nominal_dt_ = 1.0 / *update_rate_;
        start_time_ = Clock::now();
        last_update_time_ = start_time_;
        base_z_m_ = extrinsics_.nominal_base_height_m;
    }

    void update() override {
        if (reset_count_.ready() && *reset_count_ != last_reset_count_) {
            last_reset_count_ = *reset_count_;
            reset_all_state();
        }

        const auto now = Clock::now();
        double dt = std::chrono::duration<double>(now - last_update_time_).count();
        if (!std::isfinite(dt) || dt <= 0.0 || dt > 0.1)
            dt = nominal_dt_;
        last_update_time_ = now;
        const double elapsed_s = std::chrono::duration<double>(now - start_time_).count();

        const kernel::PoseSnapshot pose = advance_pose_and_odometry(now, dt, elapsed_s);
        pose_history_.push(pose);

        const bool cam_healthy = camera_healthy_.ready() && *camera_healthy_;
        const std::uint64_t cam_seq = camera_frame_sequence_.ready() ? *camera_frame_sequence_ : 0;
        const realsense_camera::DepthFrameConstPtr frame =
            depth_frame_.ready() ? *depth_frame_ : nullptr;
        const bool has_new_frame =
            cam_healthy && frame != nullptr && cam_seq != 0 && cam_seq != last_submitted_cam_seq_;

        const bool aux_healthy = aux_camera_healthy_.ready() && *aux_camera_healthy_;
        const std::uint64_t aux_seq =
            aux_camera_frame_sequence_.ready() ? *aux_camera_frame_sequence_ : 0;
        const realsense_camera::DepthFrameConstPtr aux_frame =
            aux_depth_frame_.ready() ? *aux_depth_frame_ : nullptr;
        const bool has_new_aux_frame = aux_cam_cfg_.enabled && aux_healthy && aux_frame != nullptr
                                    && aux_seq != 0 && aux_seq != last_submitted_aux_seq_;

        if (has_new_frame || has_new_aux_frame
            || (++ticks_since_motion_notify_ >= motion_notify_divisor_)) {
            ticks_since_motion_notify_ = 0;
            {
                const std::scoped_lock lock{work_mutex_};
                latest_pose_for_worker_ = pose;
                latest_camera_healthy_ = cam_healthy;
                latest_robot_mode_ = robot_chassis_available_;
                if (has_new_frame) {
                    pending_frame_ = frame;
                    last_submitted_cam_seq_ = cam_seq;
                }
                if (has_new_aux_frame) {
                    pending_aux_frame_ = aux_frame;
                    last_submitted_aux_seq_ = aux_seq;
                }
                work_pending_ = true;
            }
            work_cv_.notify_one();
        }

        const std::unique_lock out_lock{output_mutex_, std::try_to_lock};
        if (out_lock.owns_lock() && published_sequence_ != last_copied_sequence_) {
            if (published_local_patch_.size() == local_patch_output_->size())
                *local_patch_output_ = published_local_patch_;
            if (published_wheel_profiles_.size() == wheel_profiles_output_->size())
                *wheel_profiles_output_ = published_wheel_profiles_;
            *elevation_stamp_output_ = published_elevation_stamp_;
            *depth_exposure_output_ = published_elevation_stamp_;
            *elevation_valid_ = published_valid_;
            *lidar_healthy_output_ = published_lidar_healthy_;
            *lio_tracking_output_ = published_lio_ok_;
            *under_chassis_coverage_ = published_coverage_;
            *base_height_output_ = published_base_z_;
            *vio_tracking_output_ = published_vio_ok_;
            *map_frame_sequence_ = published_sequence_;
            last_copied_sequence_ = published_sequence_;
        }
    }

private:
    void load_parameters() {
        auto vec3_param = [this](const std::string& name, const Eigen::Vector3d& fallback) {
            const auto v = get_parameter_or<std::vector<double>>(
                name, {fallback.x(), fallback.y(), fallback.z()});
            if (v.size() == 3 && std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]))
                return Eigen::Vector3d{v[0], v[1], v[2]};
            return fallback;
        };

        // Gimbal & primary depth camera extrinsics.
        extrinsics_.gimbal_yaw_origin_m =
            vec3_param("gimbal_yaw_origin_m", extrinsics_.gimbal_yaw_origin_m);
        extrinsics_.gimbal_pitch_offset_m =
            vec3_param("gimbal_pitch_offset_m", extrinsics_.gimbal_pitch_offset_m);
        extrinsics_.camera_in_pitch_m =
            vec3_param("camera_in_pitch_m", extrinsics_.camera_in_pitch_m);
        extrinsics_.camera_mount_frame =
            get_parameter_or<std::string>("camera_mount_frame", extrinsics_.camera_mount_frame);
        extrinsics_.camera_pitch_down_deg =
            get_parameter_or<double>("camera_pitch_down_deg", extrinsics_.camera_pitch_down_deg);
        extrinsics_.camera_roll_deg =
            get_parameter_or<double>("camera_roll_deg", extrinsics_.camera_roll_deg);
        extrinsics_.camera_yaw_deg =
            get_parameter_or<double>("camera_yaw_deg", extrinsics_.camera_yaw_deg);
        extrinsics_.yaw_sign = get_parameter_or<double>("gimbal_yaw_sign", extrinsics_.yaw_sign);
        extrinsics_.pitch_sign =
            get_parameter_or<double>("gimbal_pitch_sign", extrinsics_.pitch_sign);
        extrinsics_.nominal_base_height_m =
            get_parameter_or<double>("nominal_base_height_m", extrinsics_.nominal_base_height_m);
        extrinsics_.wheel_radius_m = get_parameter_or<double>("wheel_radius_m", 0.06);
        wheel_radius_m_ = extrinsics_.wheel_radius_m;

        // Auxiliary depth camera extrinsics (multi-depth-camera blind-spot fusion).
        aux_cam_cfg_.enabled = get_parameter_or<bool>("aux_camera_enabled", aux_cam_cfg_.enabled);
        aux_cam_cfg_.mount_frame =
            get_parameter_or<std::string>("aux_camera_mount_frame", aux_cam_cfg_.mount_frame);
        aux_cam_cfg_.position_in_mount_m =
            vec3_param("aux_camera_in_mount_m", aux_cam_cfg_.position_in_mount_m);
        aux_cam_cfg_.pitch_down_deg =
            get_parameter_or<double>("aux_camera_pitch_down_deg", aux_cam_cfg_.pitch_down_deg);
        aux_cam_cfg_.roll_deg =
            get_parameter_or<double>("aux_camera_roll_deg", aux_cam_cfg_.roll_deg);
        aux_cam_cfg_.yaw_deg = get_parameter_or<double>("aux_camera_yaw_deg", aux_cam_cfg_.yaw_deg);

        // Mid-360 LiDAR extrinsics & mode configuration.
        lidar_mode_ = get_parameter_or<std::string>("lidar_mode", lidar_mode_);
        lidar_point_lio_cloud_topic_ = get_parameter_or<std::string>(
            "lidar_point_lio_cloud_topic", lidar_point_lio_cloud_topic_);
        lidar_point_lio_odom_topic_ = get_parameter_or<std::string>(
            "lidar_point_lio_odom_topic", lidar_point_lio_odom_topic_);
        lidar_raw_custom_topic_ =
            get_parameter_or<std::string>("lidar_raw_custom_topic", lidar_raw_custom_topic_);
        lidar_stale_timeout_ms_ =
            get_parameter_or<double>("lidar_stale_timeout_ms", lidar_stale_timeout_ms_);
        lidar_point_stride_ = static_cast<int>(
            get_parameter_or<std::int64_t>("lidar_point_stride", lidar_point_stride_));
        lidar_deskew_bucket_ms_ =
            get_parameter_or<double>("lidar_deskew_bucket_ms", lidar_deskew_bucket_ms_);

        lidar_extrinsics_.mount_frame =
            get_parameter_or<std::string>("lidar_mount_frame", lidar_extrinsics_.mount_frame);
        lidar_extrinsics_.lidar_in_mount_m =
            vec3_param("lidar_in_mount_m", lidar_extrinsics_.lidar_in_mount_m);
        lidar_extrinsics_.lidar_roll_deg =
            get_parameter_or<double>("lidar_roll_deg", lidar_extrinsics_.lidar_roll_deg);
        lidar_extrinsics_.lidar_pitch_deg =
            get_parameter_or<double>("lidar_pitch_deg", lidar_extrinsics_.lidar_pitch_deg);
        lidar_extrinsics_.lidar_yaw_deg =
            get_parameter_or<double>("lidar_yaw_deg", lidar_extrinsics_.lidar_yaw_deg);
        lidar_extrinsics_.lidar_to_imu_t_m =
            vec3_param("lidar_to_imu_t_m", lidar_extrinsics_.lidar_to_imu_t_m);
        lidar_extrinsics_.lidar_to_imu_roll_deg = get_parameter_or<double>(
            "lidar_to_imu_roll_deg", lidar_extrinsics_.lidar_to_imu_roll_deg);
        lidar_extrinsics_.lidar_to_imu_pitch_deg = get_parameter_or<double>(
            "lidar_to_imu_pitch_deg", lidar_extrinsics_.lidar_to_imu_pitch_deg);
        lidar_extrinsics_.lidar_to_imu_yaw_deg = get_parameter_or<double>(
            "lidar_to_imu_yaw_deg", lidar_extrinsics_.lidar_to_imu_yaw_deg);
        lidar_extrinsics_.point_lio_outputs_imu_frame = get_parameter_or<bool>(
            "point_lio_outputs_imu_frame", lidar_extrinsics_.point_lio_outputs_imu_frame);

        // Chassis ToF extrinsics & fusion settings.
        tof_cfg_.enable_chassis_height_tof = get_parameter_or<bool>(
            "enable_chassis_height_tof", tof_cfg_.enable_chassis_height_tof);
        tof_cfg_.height_tof_in_base_m =
            vec3_param("height_tof_in_base_m", tof_cfg_.height_tof_in_base_m);
        tof_cfg_.height_tof_alpha =
            get_parameter_or<double>("height_tof_alpha", tof_cfg_.height_tof_alpha);
        tof_cfg_.enable_front_distance_tof = get_parameter_or<bool>(
            "enable_front_distance_tof", tof_cfg_.enable_front_distance_tof);
        tof_cfg_.front_tof_in_base_m =
            vec3_param("front_tof_in_base_m", tof_cfg_.front_tof_in_base_m);
        tof_cfg_.front_tof_pitch_down_deg =
            get_parameter_or<double>("front_tof_pitch_down_deg", tof_cfg_.front_tof_pitch_down_deg);
        tof_cfg_.front_tof_yaw_deg =
            get_parameter_or<double>("front_tof_yaw_deg", tof_cfg_.front_tof_yaw_deg);

        // Pose mode: "auto", "camera_vio", "robot_fused", "point_lio".
        pose_mode_ = get_parameter_or<std::string>("pose_mode", "auto");
        use_camera_imu_attitude_ = get_parameter_or<bool>("use_camera_imu_attitude", true);
        use_tf_gimbal_ = get_parameter_or<bool>("use_tf_gimbal", true);
        use_camera_imu_fallback_ = get_parameter_or<bool>("use_camera_imu_fallback", true);
        seed_under_chassis_on_reset_ = get_parameter_or<bool>("seed_under_chassis_on_reset", false);
        initial_camera_height_m_ = get_parameter_or<double>(
            "initial_camera_height_m", extrinsics_.nominal_base_height_m + 0.20);

        // Local 4-DoF Depth+IMU VSLAM / VIO parameters.
        vio_cfg_.enabled = get_parameter_or<bool>("enable_vio", true);
        vio_cfg_.voxel_size_m = get_parameter_or<double>("vio_voxel_size_m", vio_cfg_.voxel_size_m);
        vio_cfg_.submap_radius_m =
            get_parameter_or<double>("vio_submap_radius_m", vio_cfg_.submap_radius_m);
        vio_cfg_.submap_max_age_s =
            get_parameter_or<double>("vio_submap_max_age_s", vio_cfg_.submap_max_age_s);
        vio_cfg_.sample_stride = static_cast<int>(
            get_parameter_or<std::int64_t>("vio_sample_stride", vio_cfg_.sample_stride));
        vio_cfg_.icp_iterations = static_cast<int>(
            get_parameter_or<std::int64_t>("vio_icp_iterations", vio_cfg_.icp_iterations));
        vio_cfg_.min_inliers =
            static_cast<int>(get_parameter_or<std::int64_t>("vio_min_inliers", vio_cfg_.min_inliers));
        vio_cfg_.prior_weight_xy =
            get_parameter_or<double>("vio_prior_weight_xy", vio_cfg_.prior_weight_xy);
        vio_cfg_.prior_weight_z =
            get_parameter_or<double>("vio_prior_weight_z", vio_cfg_.prior_weight_z);
        vio_cfg_.prior_weight_yaw =
            get_parameter_or<double>("vio_prior_weight_yaw", vio_cfg_.prior_weight_yaw);

        // Elevation map core parameters.
        map_cfg_.map_length_m = get_parameter_or<double>("map_length_m", map_cfg_.map_length_m);
        map_cfg_.resolution_m = get_parameter_or<double>("resolution_m", map_cfg_.resolution_m);
        map_cfg_.sensor_noise_base_m2 =
            get_parameter_or<double>("sensor_noise_base_m2", map_cfg_.sensor_noise_base_m2);
        map_cfg_.sensor_noise_factor =
            get_parameter_or<double>("sensor_noise_factor", map_cfg_.sensor_noise_factor);
        map_cfg_.lidar_noise_base_m2 =
            get_parameter_or<double>("lidar_noise_base_m2", map_cfg_.lidar_noise_base_m2);
        map_cfg_.lidar_noise_factor =
            get_parameter_or<double>("lidar_noise_factor", map_cfg_.lidar_noise_factor);
        map_cfg_.lidar_min_valid_distance_m = get_parameter_or<double>(
            "lidar_min_valid_distance_m", map_cfg_.lidar_min_valid_distance_m);
        map_cfg_.lidar_max_valid_distance_m = get_parameter_or<double>(
            "lidar_max_valid_distance_m", map_cfg_.lidar_max_valid_distance_m);
        map_cfg_.lidar_max_height_above_sensor_m = get_parameter_or<double>(
            "lidar_max_height_above_sensor_m", map_cfg_.lidar_max_height_above_sensor_m);
        map_cfg_.lidar_ray_stride = static_cast<int>(
            get_parameter_or<std::int64_t>("lidar_ray_stride", map_cfg_.lidar_ray_stride));
        map_cfg_.mahalanobis_thresh =
            get_parameter_or<double>("mahalanobis_thresh", map_cfg_.mahalanobis_thresh);
        map_cfg_.outlier_variance =
            get_parameter_or<double>("outlier_variance", map_cfg_.outlier_variance);
        map_cfg_.max_variance = get_parameter_or<double>("max_variance", map_cfg_.max_variance);
        map_cfg_.wall_num_thresh = static_cast<int>(
            get_parameter_or<std::int64_t>("wall_num_thresh", map_cfg_.wall_num_thresh));
        map_cfg_.enable_edge_sharpen =
            get_parameter_or<bool>("enable_edge_sharpen", map_cfg_.enable_edge_sharpen);
        map_cfg_.min_valid_distance_m =
            get_parameter_or<double>("min_valid_distance_m", map_cfg_.min_valid_distance_m);
        map_cfg_.max_valid_distance_m =
            get_parameter_or<double>("max_valid_distance_m", map_cfg_.max_valid_distance_m);
        map_cfg_.max_height_above_sensor_m = get_parameter_or<double>(
            "max_height_above_sensor_m", map_cfg_.max_height_above_sensor_m);
        map_cfg_.enable_self_filter =
            get_parameter_or<bool>("enable_self_filter", map_cfg_.enable_self_filter);
        map_cfg_.self_filter_box_x_min_m = get_parameter_or<double>(
            "self_filter_box_x_min_m", map_cfg_.self_filter_box_x_min_m);
        map_cfg_.self_filter_box_x_max_m = get_parameter_or<double>(
            "self_filter_box_x_max_m", map_cfg_.self_filter_box_x_max_m);
        map_cfg_.self_filter_box_y_half_m = get_parameter_or<double>(
            "self_filter_box_y_half_m", map_cfg_.self_filter_box_y_half_m);
        map_cfg_.self_filter_turret_radius_m = get_parameter_or<double>(
            "self_filter_turret_radius_m", map_cfg_.self_filter_turret_radius_m);
        map_cfg_.self_filter_turret_z_max_m = get_parameter_or<double>(
            "self_filter_turret_z_max_m", map_cfg_.self_filter_turret_z_max_m);
        map_cfg_.enable_drift_compensation =
            get_parameter_or<bool>("enable_drift_compensation", map_cfg_.enable_drift_compensation);
        map_cfg_.drift_compensation_alpha =
            get_parameter_or<double>("drift_compensation_alpha", map_cfg_.drift_compensation_alpha);
        map_cfg_.max_drift_m = get_parameter_or<double>("max_drift_m", map_cfg_.max_drift_m);
        map_cfg_.enable_visibility_cleanup =
            get_parameter_or<bool>("enable_visibility_cleanup", map_cfg_.enable_visibility_cleanup);
        map_cfg_.ray_stride =
            static_cast<int>(get_parameter_or<std::int64_t>("ray_stride", map_cfg_.ray_stride));
        map_cfg_.time_variance_per_s =
            get_parameter_or<double>("time_variance_per_s", map_cfg_.time_variance_per_s);
        map_cfg_.blind_zone_variance_scale = get_parameter_or<double>(
            "blind_zone_variance_scale", map_cfg_.blind_zone_variance_scale);
        map_cfg_.blind_zone_radius_m =
            get_parameter_or<double>("blind_zone_radius_m", map_cfg_.blind_zone_radius_m);
        map_cfg_.max_age_s = get_parameter_or<double>("max_age_s", map_cfg_.max_age_s);
        map_cfg_.confidence_variance_scale = get_parameter_or<double>(
            "confidence_variance_scale", map_cfg_.confidence_variance_scale);
        map_cfg_.pixel_stride =
            static_cast<int>(get_parameter_or<std::int64_t>("pixel_stride", map_cfg_.pixel_stride));
        map_cfg_.inpaint_iterations = static_cast<int>(
            get_parameter_or<std::int64_t>("inpaint_iterations", map_cfg_.inpaint_iterations));
        map_cfg_.local_x_min_m = get_parameter_or<double>("local_x_min_m", map_cfg_.local_x_min_m);
        map_cfg_.local_x_max_m = get_parameter_or<double>("local_x_max_m", map_cfg_.local_x_max_m);
        map_cfg_.local_y_min_m = get_parameter_or<double>("local_y_min_m", map_cfg_.local_y_min_m);
        map_cfg_.local_y_max_m = get_parameter_or<double>("local_y_max_m", map_cfg_.local_y_max_m);
        map_cfg_.local_resolution_m =
            get_parameter_or<double>("local_resolution_m", map_cfg_.local_resolution_m);

        bench_gimbal_yaw_amp_rad_ = get_parameter_or<double>("bench_gimbal_yaw_amp_rad", 0.0);
        bench_gimbal_yaw_freq_hz_ = get_parameter_or<double>("bench_gimbal_yaw_freq_hz", 0.25);
        bench_gimbal_pitch_amp_rad_ = get_parameter_or<double>("bench_gimbal_pitch_amp_rad", 0.0);
        bench_gimbal_pitch_freq_hz_ = get_parameter_or<double>("bench_gimbal_pitch_freq_hz", 0.20);
        bench_linear_vx_m_s_ = get_parameter_or<double>("bench_linear_vx_m_s", 0.0);
        bench_chassis_yaw_rate_rad_s_ =
            get_parameter_or<double>("bench_chassis_yaw_rate_rad_s", 0.0);

        publish_ros_topics_ = get_parameter_or<bool>("publish_ros_topics", true);
        ros_publish_hz_ = get_parameter_or<double>("ros_publish_hz", 10.0);
        log_stats_interval_s_ = get_parameter_or<double>("log_stats_interval_s", 2.0);
        odom_frame_id_ = get_parameter_or<std::string>("odom_frame_id", "odom");
        base_frame_id_ = get_parameter_or<std::string>("base_frame_id", "base_link");

        stream_cfg_.enabled = get_parameter_or<bool>("enable_web_stream", true);
        stream_cfg_.ipc_dir =
            get_parameter_or<std::string>("stream_ipc_dir", "/tmp/rmcs_elevation");
        stream_cfg_.publish_hz = get_parameter_or<double>("web_stream_hz", 15.0);
        stream_cfg_.jpeg_quality =
            static_cast<int>(get_parameter_or<std::int64_t>("web_stream_jpeg_quality", 82));
        stream_cfg_.depth_vis_min_m = map_cfg_.min_valid_distance_m;
        stream_cfg_.depth_vis_max_m = map_cfg_.max_valid_distance_m;
        stream_cfg_.elevation_vis_min_m = get_parameter_or<double>("elevation_vis_min_m", -0.30);
        stream_cfg_.elevation_vis_max_m = get_parameter_or<double>("elevation_vis_max_m", 0.90);
        stream_cfg_.camera_hfov_deg = get_parameter_or<double>("camera_hfov_deg", 87.0);
        stream_cfg_.enable_rtp_stream = get_parameter_or<bool>("enable_rtp_stream", false);
        stream_cfg_.rtp_host = get_parameter_or<std::string>("rtp_host", "127.0.0.1");
        stream_cfg_.rtp_port = static_cast<int>(get_parameter_or<std::int64_t>("rtp_port", 5002));
        stream_cfg_.rtp_fps = static_cast<int>(get_parameter_or<std::int64_t>("rtp_fps", 15));
    }

    void setup_lidar_subscriptions() {
        if (lidar_mode_ == "disabled" || lidar_mode_.empty())
            return;

        const bool want_lio = (lidar_mode_ == "point_lio" || lidar_mode_ == "auto");
        const bool want_raw = (lidar_mode_ == "raw_livox" || lidar_mode_ == "auto");

        if (want_lio && !lidar_point_lio_odom_topic_.empty()) {
            lio_odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
                lidar_point_lio_odom_topic_, rclcpp::SensorDataQoS().keep_last(10),
                [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) { on_lio_odom(*msg); });
        }
        if (want_lio && !lidar_point_lio_cloud_topic_.empty()) {
            lio_cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
                lidar_point_lio_cloud_topic_, rclcpp::SensorDataQoS().keep_last(2),
                [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { on_lio_cloud(*msg); });
        }

#ifdef RMCS_ELEVATION_HAS_LIVOX_DRIVER2
        if (want_raw && !lidar_raw_custom_topic_.empty()) {
            raw_livox_sub_ = create_subscription<livox_ros_driver2::msg::CustomMsg>(
                lidar_raw_custom_topic_, rclcpp::SensorDataQoS().keep_last(2),
                [this](livox_ros_driver2::msg::CustomMsg::ConstSharedPtr msg) {
                    on_raw_livox(*msg);
                });
        }
#else
        if (want_raw && lidar_mode_ == "raw_livox") {
            RCLCPP_WARN(
                get_logger(),
                "lidar_mode='raw_livox' requested but rmcs_elevation_mapping was built without "
                "livox_ros_driver2; falling back to Point-LIO / depth inputs.");
        }
#endif
    }

    void on_lio_odom(const nav_msgs::msg::Odometry& msg) {
        const auto recv_steady = Clock::now();
        const auto& p = msg.pose.pose.position;
        const auto& q = msg.pose.pose.orientation;
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(q.w)
            || !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
            return;
        }
        const Eigen::Quaterniond quat(q.w, q.x, q.y, q.z);
        if (quat.norm() < 1e-3)
            return;

        kernel::LioOdometrySample sample;
        sample.position_odom = Eigen::Vector3d{p.x, p.y, p.z};
        sample.orientation_odom = quat.normalized();
        sample.valid = true;

        const std::int64_t ros_ns = rclcpp::Time(msg.header.stamp).nanoseconds();
        {
            const std::scoped_lock lock{work_mutex_};
            sample.stamp = ros_ns > 0 ? lio_clock_offset_.align_to_steady(ros_ns, recv_steady)
                                      : recv_steady;
            lio_odom_history_.push_back(sample);
            while (lio_odom_history_.size() > 128)
                lio_odom_history_.pop_front();
            last_lio_odom_recv_ = recv_steady;
        }
    }

    void on_lio_cloud(const sensor_msgs::msg::PointCloud2& msg) {
        const auto recv_steady = Clock::now();
        auto pkt = std::make_shared<kernel::LidarScanPacket>();
        pkt->kind = kernel::LidarScanPacket::SourceKind::kPointLioOdomCloud;
        if (!kernel::parse_pointcloud2_xyz(msg, pkt->points, lidar_point_stride_))
            return;

        const std::int64_t ros_ns = rclcpp::Time(msg.header.stamp).nanoseconds();
        {
            const std::scoped_lock lock{work_mutex_};
            pkt->stamp = ros_ns > 0 ? lio_clock_offset_.align_to_steady(ros_ns, recv_steady)
                                    : recv_steady;
            pkt->sequence = ++lidar_rx_seq_;
            pending_lio_scan_ = std::move(pkt);
            last_lidar_recv_ = recv_steady;
            work_pending_ = true;
        }
        work_cv_.notify_one();
    }

#ifdef RMCS_ELEVATION_HAS_LIVOX_DRIVER2
    void on_raw_livox(const livox_ros_driver2::msg::CustomMsg& msg) {
        if (msg.points.empty())
            return;
        const auto recv_steady = Clock::now();
        auto pkt = std::make_shared<kernel::LidarScanPacket>();
        pkt->kind = kernel::LidarScanPacket::SourceKind::kRawLivoxCustom;
        pkt->points.reserve(msg.points.size());
        for (const auto& p : msg.points) {
            pkt->points.push_back(
                kernel::RawLidarPoint{p.x, p.y, p.z, p.offset_time, p.tag});
        }
        const std::int64_t ext_ns =
            msg.timebase > 0 ? static_cast<std::int64_t>(msg.timebase)
                             : rclcpp::Time(msg.header.stamp).nanoseconds();
        {
            const std::scoped_lock lock{work_mutex_};
            pkt->stamp = ext_ns > 0 ? raw_lidar_clock_offset_.align_to_steady(ext_ns, recv_steady)
                                    : recv_steady;
            pkt->sequence = ++lidar_rx_seq_;
            pending_raw_scan_ = std::move(pkt);
            last_lidar_recv_ = recv_steady;
            work_pending_ = true;
        }
        work_cv_.notify_one();
    }
#endif

    static std::optional<kernel::LioOdometrySample> lookup_lio_odom_locked(
        const std::deque<kernel::LioOdometrySample>& history, Clock::time_point target) {
        if (history.empty())
            return std::nullopt;
        if (target <= history.front().stamp)
            return history.front();
        if (target >= history.back().stamp)
            return history.back();

        const auto right = std::lower_bound(
            history.begin(), history.end(), target,
            [](const kernel::LioOdometrySample& s, Clock::time_point t) {
                return s.stamp < t;
            });
        if (right == history.begin())
            return *right;
        if (right == history.end())
            return history.back();

        const auto left = right - 1;
        const double span = std::chrono::duration<double>(right->stamp - left->stamp).count();
        const double alpha =
            span > 1e-9 ? std::clamp(
                              std::chrono::duration<double>(target - left->stamp).count() / span,
                              0.0, 1.0)
                        : 0.0;
        kernel::LioOdometrySample out;
        out.stamp = target;
        out.position_odom =
            left->position_odom + alpha * (right->position_odom - left->position_odom);
        out.orientation_odom = left->orientation_odom.slerp(alpha, right->orientation_odom);
        out.valid = true;
        return out;
    }

    void reset_all_state() {
        odom_xy_.setZero();
        odom_yaw_ = 0.0;
        cam_imu_yaw_ = 0.0;
        base_z_m_ = extrinsics_.nominal_base_height_m;
        last_submitted_cam_seq_ = 0;
        last_submitted_aux_seq_ = 0;
        pose_history_.clear();

        {
            const std::scoped_lock lock{work_mutex_};
            pending_frame_.reset();
            pending_aux_frame_.reset();
            pending_lio_scan_.reset();
            pending_raw_scan_.reset();
            lio_odom_history_.clear();
            lio_clock_offset_.reset();
            raw_lidar_clock_offset_.reset();
            reset_worker_requested_ = true;
            work_pending_ = true;
        }
        work_cv_.notify_one();

        {
            const std::scoped_lock lock{output_mutex_};
            std::fill(published_local_patch_.begin(), published_local_patch_.end(), 0.0);
            std::fill(published_wheel_profiles_.begin(), published_wheel_profiles_.end(), 0.0);
            published_elevation_stamp_ = {};
            published_valid_ = false;
            published_lidar_healthy_ = false;
            published_lio_ok_ = false;
            published_coverage_ = 0.0;
            published_base_z_ = extrinsics_.nominal_base_height_m;
            published_vio_ok_ = false;
            published_sequence_ = 0;
            last_copied_sequence_ = 0;
        }
        std::fill(local_patch_output_->begin(), local_patch_output_->end(), 0.0);
        std::fill(wheel_profiles_output_->begin(), wheel_profiles_output_->end(), 0.0);
        *elevation_stamp_output_ = {};
        *depth_exposure_output_ = {};
        *elevation_valid_ = false;
        *lidar_healthy_output_ = false;
        *lio_tracking_output_ = false;
        *under_chassis_coverage_ = 0.0;
        *base_height_output_ = extrinsics_.nominal_base_height_m;
        *vio_tracking_output_ = false;
        *map_frame_sequence_ = 0;
    }

    kernel::PoseSnapshot advance_pose_and_odometry(
        Clock::time_point now, double dt, double elapsed_s) {
        kernel::PoseSnapshot snap;
        snap.timestamp = now;

        const bool has_chassis_imu = chassis_imu_quaternion_.ready() && chassis_imu_gyro_.ready();
        const bool has_cam_imu_ok =
            camera_imu_quaternion_.ready() && camera_imu_gyro_.ready()
            && (!camera_imu_healthy_.ready() || *camera_imu_healthy_);
        robot_chassis_available_ =
            has_chassis_imu || wheel_leg_velocity_.ready() || wheel_leg_position_.ready();

        snap.has_camera_imu = has_cam_imu_ok;
        if (has_cam_imu_ok) {
            snap.camera_imu_orientation = *camera_imu_quaternion_;
            const Eigen::Vector3d up_cam =
                snap.camera_imu_orientation.conjugate() * Eigen::Vector3d::UnitZ();
            const double cam_yaw_rate = up_cam.dot(*camera_imu_gyro_);
            if (std::isfinite(cam_yaw_rate))
                cam_imu_yaw_ = kernel::wrap_angle_diff(cam_imu_yaw_ + cam_yaw_rate * dt, 0.0);
            snap.camera_imu_yaw = cam_imu_yaw_;
        }

        Eigen::Vector3d gyro_body = Eigen::Vector3d::Zero();
        if (has_chassis_imu) {
            snap.body_orientation = *chassis_imu_quaternion_;
            gyro_body = *chassis_imu_gyro_;
        } else if (use_camera_imu_fallback_ && has_cam_imu_ok) {
            snap.body_orientation = *camera_imu_quaternion_;
            gyro_body = *camera_imu_gyro_;
        } else {
            snap.body_orientation = Eigen::Quaterniond::Identity();
        }

        const Eigen::Vector3d g_body =
            wheel_leg_gravity_.ready() && wheel_leg_gravity_->squaredNorm() > 0.1
                ? wheel_leg_gravity_->normalized()
                : (snap.body_orientation.conjugate() * (-Eigen::Vector3d::UnitZ()));

        // Dynamic chassis height estimation: closed-chain leg FK + tilt-compensated downward ToF.
        if (wheel_leg_position_.ready()) {
            if (const auto leg_h = kernel::estimate_wheel_leg_base_height_m(
                    *wheel_leg_position_, g_body, wheel_radius_m_)) {
                base_z_m_ = 0.85 * base_z_m_ + 0.15 * (*leg_h);
                snap.has_leg_height = true;
                snap.leg_height_m = base_z_m_;
            }
        }
        if (chassis_height_tof_.ready() && std::isfinite(*chassis_height_tof_)) {
            if (const auto tof_h = kernel::estimate_base_height_from_tof(
                    *chassis_height_tof_, g_body, tof_cfg_)) {
                const double a = std::clamp(tof_cfg_.height_tof_alpha, 0.01, 0.80);
                base_z_m_ = (1.0 - a) * base_z_m_ + a * (*tof_h);
                snap.has_chassis_height_tof = true;
                snap.chassis_height_tof_m = *tof_h;
            }
        }
        if (front_distance_tof_.ready() && std::isfinite(*front_distance_tof_)
            && *front_distance_tof_ >= tof_cfg_.front_tof_min_m
            && *front_distance_tof_ <= tof_cfg_.front_tof_max_m) {
            snap.has_front_distance_tof = true;
            snap.front_distance_tof_m = *front_distance_tof_;
        }

        double yaw_rate = bench_chassis_yaw_rate_rad_s_;
        if (has_chassis_imu) {
            const Eigen::Vector3d up_body =
                snap.body_orientation.conjugate() * Eigen::Vector3d::UnitZ();
            yaw_rate = up_body.dot(gyro_body);
        } else if (has_cam_imu_ok && std::abs(bench_chassis_yaw_rate_rad_s_) < 1e-6) {
            const Eigen::Vector3d up_cam =
                snap.camera_imu_orientation.conjugate() * Eigen::Vector3d::UnitZ();
            yaw_rate = up_cam.dot(*camera_imu_gyro_);
        }

        double vx_body = bench_linear_vx_m_s_;
        if (wheel_leg_velocity_.ready()) {
            const auto& dq = *wheel_leg_velocity_;
            if (std::isfinite(dq[4]) && std::isfinite(dq[5]))
                vx_body = 0.5 * (dq[4] - dq[5]) * wheel_radius_m_;
        }

        const double mid_yaw = odom_yaw_ + 0.5 * yaw_rate * dt;
        odom_xy_.x() += vx_body * std::cos(mid_yaw) * dt;
        odom_xy_.y() += vx_body * std::sin(mid_yaw) * dt;
        odom_yaw_ = kernel::wrap_angle_diff(odom_yaw_ + yaw_rate * dt, 0.0);

        snap.odom_position = Eigen::Vector3d{odom_xy_.x(), odom_xy_.y(), base_z_m_};
        snap.odom_yaw = odom_yaw_;

        if (use_tf_gimbal_ && tf_.ready()) {
            snap.has_tf_yaw_in_base = kernel::extract_yaw_in_base_from_tf(
                *tf_, snap.yaw_in_base_rot, snap.yaw_in_base_pos);
            snap.has_tf_pitch_in_base = kernel::extract_pitch_in_base_from_tf(
                *tf_, snap.pitch_in_base_rot, snap.pitch_in_base_pos);
        }

        constexpr double kTwoPi = 2.0 * kernel::kPi;
        if (gimbal_yaw_angle_.ready()) {
            snap.gimbal_yaw = *gimbal_yaw_angle_;
        } else if (snap.has_tf_yaw_in_base) {
            const Eigen::Vector3d fwd = snap.yaw_in_base_rot * Eigen::Vector3d::UnitX();
            snap.gimbal_yaw = std::atan2(fwd.y(), fwd.x());
        } else if (snap.has_tf_pitch_in_base) {
            const Eigen::Vector3d fwd = snap.pitch_in_base_rot * Eigen::Vector3d::UnitX();
            snap.gimbal_yaw = std::atan2(fwd.y(), fwd.x());
        } else if (std::abs(bench_gimbal_yaw_amp_rad_) > 1e-6) {
            snap.gimbal_yaw = bench_gimbal_yaw_amp_rad_
                            * std::sin(kTwoPi * bench_gimbal_yaw_freq_hz_ * elapsed_s);
        }

        if (gimbal_pitch_angle_.ready()) {
            snap.gimbal_pitch = *gimbal_pitch_angle_;
        } else if (snap.has_tf_pitch_in_base) {
            const Eigen::Vector3d fwd = snap.pitch_in_base_rot * Eigen::Vector3d::UnitX();
            snap.gimbal_pitch = std::atan2(-fwd.z(), std::hypot(fwd.x(), fwd.y()));
        } else if (std::abs(bench_gimbal_pitch_amp_rad_) > 1e-6) {
            snap.gimbal_pitch = bench_gimbal_pitch_amp_rad_
                              * std::sin(kTwoPi * bench_gimbal_pitch_freq_hz_ * elapsed_s);
        }

        snap.valid = true;
        return snap;
    }

    void worker_loop(const std::stop_token& stop_token) {
        Clock::time_point fused_stamp{};
        auto last_motion_time = Clock::now();
        auto last_ros_pub_time = last_motion_time;
        auto last_web_pub_time = last_motion_time;
        auto last_log_time = last_motion_time;
        auto last_depth_time = last_motion_time;
        auto last_lidar_time = last_motion_time;

        std::vector<double> scratch_patch;
        std::vector<double> scratch_profiles;
        std::vector<kernel::ElevationPointCloudItem> scratch_cloud;
        std::vector<std::int8_t> scratch_grid;
        std::vector<Eigen::Vector3f> scratch_lidar_odom_pts;
        kernel::DenseGridSnapshot dense_snapshot;
        realsense_camera::DepthFrameConstPtr last_valid_frame;
        kernel::CameraPoseInOdom last_cam_pose{};

        double depth_fps_ema = 0.0;
        double lidar_fps_ema = 0.0;
        double map_fps_ema = 0.0;
        double last_valid_pixel_ratio = 0.0;
        std::size_t local_seq = 0;

        bool has_prev_exp_pose = false;
        kernel::PoseSnapshot prev_exp_pose{};
        Eigen::Vector3d map_robot_pos(0.0, 0.0, extrinsics_.nominal_base_height_m);
        double map_robot_yaw = 0.0;
        bool vio_initialized_for_mode = false;
        bool last_direct_vio_mode = false;
        bool need_vio_ground_align = true;
        bool last_had_cam_imu = false;

        // Point-LIO Z-datum anchor and inter-LIO 1 kHz dead-reckoning anchor.
        bool lio_datum_initialized = false;
        double lio_z_offset_m = 0.0;
        bool has_lio_anchor = false;
        Eigen::Vector3d lio_anchor_base_pos = Eigen::Vector3d::Zero();
        double lio_anchor_base_yaw = 0.0;
        Eigen::Vector3d lio_anchor_odom_pos = Eigen::Vector3d::Zero();
        double lio_anchor_odom_yaw = 0.0;

        vio_->reset(Eigen::Vector3d(0.0, 0.0, initial_camera_height_m_), 0.0);
        map_core_->reset(
            Eigen::Vector3d(0.0, 0.0, extrinsics_.nominal_base_height_m), 0.0,
            seed_under_chassis_on_reset_, -extrinsics_.nominal_base_height_m);

        while (!stop_token.stop_requested()) {
            realsense_camera::DepthFrameConstPtr frame;
            realsense_camera::DepthFrameConstPtr aux_frame;
            kernel::LidarScanPacketPtr lio_scan;
            kernel::LidarScanPacketPtr raw_scan;
            std::optional<kernel::LioOdometrySample> matched_lio_odom;
            kernel::PoseSnapshot current_pose;
            bool cam_healthy = false;
            bool robot_available = false;
            bool do_reset = false;
            Clock::time_point last_lidar_rx{};
            Clock::time_point last_lio_rx{};
            {
                std::unique_lock lock{work_mutex_};
                work_cv_.wait_for(lock, std::chrono::milliseconds(50), [&] {
                    return work_pending_ || stop_token.stop_requested();
                });
                if (stop_token.stop_requested())
                    break;
                if (!work_pending_)
                    continue;
                frame = std::move(pending_frame_);
                aux_frame = std::move(pending_aux_frame_);
                lio_scan = std::move(pending_lio_scan_);
                raw_scan = std::move(pending_raw_scan_);
                if (lio_scan)
                    matched_lio_odom = lookup_lio_odom_locked(lio_odom_history_, lio_scan->stamp);
                current_pose = latest_pose_for_worker_;
                cam_healthy = latest_camera_healthy_;
                robot_available = latest_robot_mode_;
                last_lidar_rx = last_lidar_recv_;
                last_lio_rx = last_lio_odom_recv_;
                do_reset = reset_worker_requested_;
                reset_worker_requested_ = false;
                work_pending_ = false;
            }

            if (stream_pub_ && stream_pub_->poll_reset_request())
                do_reset = true;

            const auto now = Clock::now();
            const double stale_s = std::max(lidar_stale_timeout_ms_, 50.0) * 1.0e-3;
            const bool lidar_healthy =
                last_lidar_rx.time_since_epoch().count() > 0
                && std::chrono::duration<double>(now - last_lidar_rx).count() <= stale_s;
            const bool lio_fresh =
                last_lio_rx.time_since_epoch().count() > 0
                && std::chrono::duration<double>(now - last_lio_rx).count() <= stale_s;

            const bool use_direct_vio_mode =
                (pose_mode_ == "camera_vio")
                || (pose_mode_ == "auto" && !robot_available && !lio_fresh && !lidar_healthy);

            if (do_reset
                || (vio_initialized_for_mode && use_direct_vio_mode != last_direct_vio_mode)) {
                const double init_z = use_direct_vio_mode ? initial_camera_height_m_
                                                          : extrinsics_.nominal_base_height_m;
                const Eigen::Vector3d init_pos(0.0, 0.0, init_z);
                vio_->reset(init_pos, 0.0);
                map_core_->reset(init_pos, 0.0, seed_under_chassis_on_reset_, -init_z);
                map_robot_pos = init_pos;
                map_robot_yaw = 0.0;
                has_prev_exp_pose = false;
                lio_datum_initialized = false;
                lio_z_offset_m = 0.0;
                has_lio_anchor = false;
                vio_initialized_for_mode = true;
                last_direct_vio_mode = use_direct_vio_mode;
                need_vio_ground_align = use_direct_vio_mode;
                fused_stamp = {};
                local_seq = 0;
                last_motion_time = now;
                continue;
            }
            vio_initialized_for_mode = true;
            last_direct_vio_mode = use_direct_vio_mode;

            if (!current_pose.valid)
                continue;

            const double dt = std::clamp(
                std::chrono::duration<double>(now - last_motion_time).count(), 0.0, 0.25);
            last_motion_time = now;
            if (dt > 1e-4)
                map_fps_ema = map_fps_ema > 0.0 ? (0.9 * map_fps_ema + 0.1 / dt) : (1.0 / dt);

            bool vio_tracked_this_frame = false;
            bool lio_active_now = false;
            bool map_updated_by_sensor = false;

            // -------------------------------------------------------------------------
            // 1. Mid-360 LiDAR Fusion (Point-LIO primary, raw Livox per-point deskew fallback)
            // -------------------------------------------------------------------------
            if (lio_scan && matched_lio_odom && matched_lio_odom->valid
                && (lidar_mode_ == "point_lio" || lidar_mode_ == "auto")) {
                const double lid_dt = std::chrono::duration<double>(now - last_lidar_time).count();
                last_lidar_time = now;
                if (lid_dt > 1e-4 && lid_dt < 1.0)
                    lidar_fps_ema = lidar_fps_ema > 0.0 ? (0.85 * lidar_fps_ema + 0.15 / lid_dt)
                                                        : (1.0 / lid_dt);

                const auto exp_opt = pose_history_.lookup(lio_scan->stamp);
                const auto exp_pose = exp_opt.value_or(current_pose);
                const auto base_from_lio = kernel::recover_base_pose_from_lio_odom(
                    matched_lio_odom->position_odom, matched_lio_odom->orientation_odom, exp_pose,
                    extrinsics_, lidar_extrinsics_);

                if (!lio_datum_initialized) {
                    const double target_z =
                        exp_pose.has_chassis_height_tof
                            ? exp_pose.chassis_height_tof_m
                            : (exp_pose.has_leg_height ? exp_pose.leg_height_m
                                                       : extrinsics_.nominal_base_height_m);
                    lio_z_offset_m = target_z - base_from_lio.origin_odom.z();
                    lio_datum_initialized = true;
                }

                map_robot_pos = base_from_lio.origin_odom + Eigen::Vector3d{0.0, 0.0, lio_z_offset_m};
                map_robot_yaw = base_from_lio.base_yaw_odom;
                lio_anchor_base_pos = map_robot_pos;
                lio_anchor_base_yaw = map_robot_yaw;
                lio_anchor_odom_pos = exp_pose.odom_position;
                lio_anchor_odom_yaw = exp_pose.odom_yaw;
                has_lio_anchor = true;
                lio_active_now = true;

                scratch_lidar_odom_pts.clear();
                scratch_lidar_odom_pts.reserve(lio_scan->points.size());
                const float dz_f = static_cast<float>(lio_z_offset_m);
                for (const auto& pt : lio_scan->points)
                    scratch_lidar_odom_pts.emplace_back(pt.x, pt.y, pt.z + dz_f);

                const Eigen::Vector3d lidar_origin_shifted =
                    base_from_lio.lidar_origin_odom + Eigen::Vector3d{0.0, 0.0, lio_z_offset_m};

                kernel::PoseSnapshot fused_pose = exp_pose;
                fused_pose.odom_position = map_robot_pos;
                fused_pose.odom_yaw = map_robot_yaw;
                // Keep exact chassis 3D roll/pitch from LIO+encoder inversion (or chassis IMU).
                if (!robot_available)
                    fused_pose.body_orientation =
                        Eigen::Quaterniond(base_from_lio.rotation_odom_from_base).normalized();

                map_core_->move_to(map_robot_pos, map_robot_yaw, dt);
                const std::size_t fused_pts = map_core_->update_from_odom_points(
                    scratch_lidar_odom_pts, lidar_origin_shifted, map_core_->lidar_sensor_params(),
                    &fused_pose, false);
                if (fused_pts > 0) {
                    fused_stamp = lio_scan->stamp;
                    map_updated_by_sensor = true;
                }
            } else if (
                raw_scan
                && (lidar_mode_ == "raw_livox" || (lidar_mode_ == "auto" && !lio_fresh))) {
                const double lid_dt = std::chrono::duration<double>(now - last_lidar_time).count();
                last_lidar_time = now;
                if (lid_dt > 1e-4 && lid_dt < 1.0)
                    lidar_fps_ema = lidar_fps_ema > 0.0 ? (0.85 * lidar_fps_ema + 0.15 / lid_dt)
                                                        : (1.0 / lid_dt);

                const auto exp_opt = pose_history_.lookup(raw_scan->stamp);
                const auto exp_pose = exp_opt.value_or(current_pose);
                Eigen::Vector3d sensor_origin = Eigen::Vector3d::Zero();
                const std::size_t n_deskewed = kernel::deskew_raw_lidar_scan_to_odom(
                    *raw_scan, pose_history_, exp_pose, extrinsics_, lidar_extrinsics_,
                    scratch_lidar_odom_pts, sensor_origin, lidar_deskew_bucket_ms_,
                    lidar_point_stride_);

                map_robot_pos = exp_pose.odom_position;
                map_robot_yaw = exp_pose.odom_yaw;
                map_core_->move_to(map_robot_pos, map_robot_yaw, dt);

                if (n_deskewed > 0) {
                    const std::size_t fused_pts = map_core_->update_from_odom_points(
                        scratch_lidar_odom_pts, sensor_origin, map_core_->lidar_sensor_params(),
                        &exp_pose, true);
                    if (fused_pts > 0) {
                        fused_stamp = raw_scan->stamp;
                        map_updated_by_sensor = true;
                    }
                }
            }

            // -------------------------------------------------------------------------
            // 2. Primary Depth Camera Fusion (shared world frame with Mid-360 when active)
            // -------------------------------------------------------------------------
            if (frame && frame->valid()) {
                std::size_t fused_points = 0;
                const double depth_dt = std::chrono::duration<double>(now - last_depth_time).count();
                last_depth_time = now;
                if (depth_dt > 1e-4 && depth_dt < 1.0)
                    depth_fps_ema = depth_fps_ema > 0.0 ? (0.85 * depth_fps_ema + 0.15 / depth_dt)
                                                        : (1.0 / depth_dt);

                std::size_t valid_px = 0;
                for (std::size_t i = 0; i < frame->data.size(); i += 8) {
                    if (frame->data[i] > 0)
                        ++valid_px;
                }
                last_valid_pixel_ratio = frame->data.empty()
                                           ? 0.0
                                           : static_cast<double>(valid_px * 8)
                                                 / static_cast<double>(frame->data.size());

                const auto exposure_pose = pose_history_.lookup(frame->exposure_time);
                const auto exp_pose = exposure_pose.value_or(current_pose);

                if (use_camera_imu_attitude_ && exp_pose.has_camera_imu && !last_had_cam_imu) {
                    last_had_cam_imu = true;
                    need_vio_ground_align = use_direct_vio_mode;
                    has_prev_exp_pose = false;
                } else if (exp_pose.has_camera_imu) {
                    last_had_cam_imu = true;
                }

                const Eigen::Matrix3d r_lvl_from_opt = kernel::compute_camera_leveled_from_optical(
                    exp_pose, extrinsics_, use_camera_imu_attitude_);

                double prior_dyaw = 0.0;
                if (has_prev_exp_pose) {
                    if (use_direct_vio_mode && exp_pose.has_camera_imu
                        && prev_exp_pose.has_camera_imu) {
                        prior_dyaw = kernel::wrap_angle_diff(
                            exp_pose.camera_imu_yaw, prev_exp_pose.camera_imu_yaw);
                    } else {
                        const double prev_look =
                            prev_exp_pose.odom_yaw + prev_exp_pose.gimbal_yaw;
                        const double cur_look = exp_pose.odom_yaw + exp_pose.gimbal_yaw;
                        prior_dyaw = kernel::wrap_angle_diff(cur_look, prev_look);
                    }
                }

                if (use_direct_vio_mode) {
                    if (need_vio_ground_align) {
                        need_vio_ground_align = false;
                        const double est_h = estimate_initial_height_above_floor(
                            *frame, r_lvl_from_opt, initial_camera_height_m_);
                        const Eigen::Vector3d init_pos(0.0, 0.0, est_h);
                        vio_->reset(init_pos, 0.0);
                        map_core_->reset(init_pos, 0.0, seed_under_chassis_on_reset_, -est_h);
                        map_robot_pos = init_pos;
                        map_robot_yaw = 0.0;
                    }

                    if (vio_cfg_.enabled) {
                        vio_tracked_this_frame = vio_->track_frame(
                            *frame, r_lvl_from_opt,
                            (depth_dt > 1e-4 && depth_dt < 0.5) ? depth_dt : 0.033, prior_dyaw,
                            nullptr, 1.0);
                        map_robot_pos = vio_->camera_position();
                        map_robot_yaw = vio_->camera_yaw();
                    } else {
                        map_robot_pos = Eigen::Vector3d(
                            exp_pose.odom_position.x(), exp_pose.odom_position.y(),
                            initial_camera_height_m_);
                        map_robot_yaw =
                            exp_pose.has_camera_imu ? exp_pose.camera_imu_yaw : exp_pose.odom_yaw;
                    }

                    last_cam_pose = kernel::compute_camera_pose_in_odom(
                        exp_pose, extrinsics_, true, use_camera_imu_attitude_, &map_robot_pos,
                        map_robot_yaw);
                    map_core_->move_to(map_robot_pos, map_robot_yaw, dt);
                    fused_points = map_core_->update_from_depth(
                        *frame, last_cam_pose, nullptr, !vio_tracked_this_frame);
                } else if (has_lio_anchor && lio_fresh) {
                    // Propagate LIO anchor smoothly to depth exposure time using 1 kHz odom delta.
                    const auto prop = propagate_from_lio_anchor(
                        exp_pose, lio_anchor_base_pos, lio_anchor_base_yaw, lio_anchor_odom_pos,
                        lio_anchor_odom_yaw);
                    map_robot_pos = prop.first;
                    map_robot_yaw = prop.second;
                    kernel::PoseSnapshot fused_pose = exp_pose;
                    fused_pose.odom_position = map_robot_pos;
                    fused_pose.odom_yaw = map_robot_yaw;
                    last_cam_pose = kernel::compute_camera_pose_in_odom(
                        fused_pose, extrinsics_, false, use_camera_imu_attitude_);
                    if (!map_updated_by_sensor)
                        map_core_->move_to(map_robot_pos, map_robot_yaw, dt);
                    fused_points = map_core_->update_from_depth(
                        *frame, last_cam_pose, &fused_pose, false);
                } else {
                    const auto odom_cam_pose = kernel::compute_camera_pose_in_odom(
                        exp_pose, extrinsics_, false, use_camera_imu_attitude_);

                    if (vio_cfg_.enabled) {
                        Eigen::Vector3d ext_delta = Eigen::Vector3d::Zero();
                        if (has_prev_exp_pose) {
                            const auto prev_odom_cam = kernel::compute_camera_pose_in_odom(
                                prev_exp_pose, extrinsics_, false, use_camera_imu_attitude_);
                            ext_delta = odom_cam_pose.origin_odom - prev_odom_cam.origin_odom;
                        }
                        vio_tracked_this_frame = vio_->track_frame(
                            *frame, r_lvl_from_opt,
                            (depth_dt > 1e-4 && depth_dt < 0.5) ? depth_dt : 0.033, prior_dyaw,
                            &ext_delta, 3.0);
                        const Eigen::Vector3d cam_offset =
                            odom_cam_pose.origin_odom - exp_pose.odom_position;
                        map_robot_pos = vio_->camera_position() - cam_offset;
                        map_robot_yaw = kernel::wrap_angle_diff(
                            vio_->camera_yaw(), exp_pose.gimbal_yaw);
                    } else {
                        map_robot_pos = exp_pose.odom_position;
                        map_robot_yaw = exp_pose.odom_yaw;
                    }

                    kernel::PoseSnapshot fused_pose = exp_pose;
                    fused_pose.odom_position = map_robot_pos;
                    fused_pose.odom_yaw = map_robot_yaw;
                    last_cam_pose = kernel::compute_camera_pose_in_odom(
                        fused_pose, extrinsics_, false, use_camera_imu_attitude_);
                    if (!map_updated_by_sensor)
                        map_core_->move_to(map_robot_pos, map_robot_yaw, dt);
                    fused_points = map_core_->update_from_depth(
                        *frame, last_cam_pose, &fused_pose, !vio_tracked_this_frame);
                }

                const bool pose_ok = exposure_pose && !use_direct_vio_mode
                                  && (exp_pose.has_tf_pitch_in_base
                                      || extrinsics_.camera_mount_frame == "base"
                                      || exp_pose.has_tf_yaw_in_base)
                                  && (!vio_cfg_.enabled || vio_tracked_this_frame || lio_fresh);
                if (pose_ok && fused_points > 0) {
                    fused_stamp = std::max(fused_stamp, frame->exposure_time);
                    map_updated_by_sensor = true;
                }
                prev_exp_pose = exp_pose;
                has_prev_exp_pose = true;
                last_valid_frame = frame;
            }

            // -------------------------------------------------------------------------
            // 3. Auxiliary Depth Camera Fusion (e.g., chassis-mounted rear/front blind-spot camera)
            // -------------------------------------------------------------------------
            if (aux_cam_cfg_.enabled && aux_frame && aux_frame->valid() && !use_direct_vio_mode) {
                const auto aux_pose_opt = pose_history_.lookup(aux_frame->exposure_time);
                const auto aux_exp = aux_pose_opt.value_or(current_pose);
                kernel::PoseSnapshot fused_pose = aux_exp;
                if (has_lio_anchor && lio_fresh) {
                    const auto prop = propagate_from_lio_anchor(
                        aux_exp, lio_anchor_base_pos, lio_anchor_base_yaw, lio_anchor_odom_pos,
                        lio_anchor_odom_yaw);
                    fused_pose.odom_position = prop.first;
                    fused_pose.odom_yaw = prop.second;
                } else {
                    fused_pose.odom_position = map_robot_pos;
                    fused_pose.odom_yaw = map_robot_yaw;
                }
                const auto aux_cam_pose = kernel::compute_aux_camera_pose_in_odom(
                    fused_pose, extrinsics_, aux_cam_cfg_);
                const std::size_t aux_pts = map_core_->update_from_depth(
                    *aux_frame, aux_cam_pose, &fused_pose, false);
                if (aux_pts > 0) {
                    fused_stamp = std::max(fused_stamp, aux_frame->exposure_time);
                    map_updated_by_sensor = true;
                }
            }

            // -------------------------------------------------------------------------
            // 4. Forward Chassis ToF Near-Field Step Pinning + Motion-Only Propagation
            // -------------------------------------------------------------------------
            if (!map_updated_by_sensor) {
                if (has_lio_anchor && lio_fresh) {
                    const auto prop = propagate_from_lio_anchor(
                        current_pose, lio_anchor_base_pos, lio_anchor_base_yaw,
                        lio_anchor_odom_pos, lio_anchor_odom_yaw);
                    map_robot_pos = prop.first;
                    map_robot_yaw = prop.second;
                } else if (!use_direct_vio_mode && !vio_cfg_.enabled) {
                    map_robot_pos = current_pose.odom_position;
                    map_robot_yaw = current_pose.odom_yaw;
                }
                map_core_->move_to(map_robot_pos, map_robot_yaw, dt);
                if (use_direct_vio_mode) {
                    last_cam_pose = kernel::compute_camera_pose_in_odom(
                        current_pose, extrinsics_, true, use_camera_imu_attitude_, &map_robot_pos,
                        map_robot_yaw);
                } else {
                    kernel::PoseSnapshot fused_pose = current_pose;
                    fused_pose.odom_position = map_robot_pos;
                    fused_pose.odom_yaw = map_robot_yaw;
                    last_cam_pose = kernel::compute_camera_pose_in_odom(
                        fused_pose, extrinsics_, false, use_camera_imu_attitude_);
                }
            }

            if (tof_cfg_.enable_front_distance_tof && current_pose.has_front_distance_tof
                && !use_direct_vio_mode) {
                kernel::PoseSnapshot tof_pose = current_pose;
                tof_pose.odom_position = map_robot_pos;
                tof_pose.odom_yaw = map_robot_yaw;
                if (const auto tof_hit = kernel::project_front_tof_to_odom(
                        tof_pose, current_pose.front_distance_tof_m, tof_cfg_)) {
                    const std::array<Eigen::Vector3f, 1> single_pt{tof_hit->first};
                    const kernel::SensorFusionParams tof_params{
                        .noise_base_m2 = 0.0001,
                        .noise_factor = 0.0002,
                        .min_valid_distance_m = tof_cfg_.front_tof_min_m,
                        .max_valid_distance_m = tof_cfg_.front_tof_max_m,
                        .max_height_above_sensor_m = 0.80,
                        .ray_stride = 1,
                        .enable_visibility_cleanup = false,
                    };
                    map_core_->update_from_odom_points(
                        single_pt, tof_hit->second, tof_params, &tof_pose, false);
                }
            }

            // Sample gravity-leveled, base-yaw-aligned RL elevation patch & wheel profiles.
            map_core_->sample_local_patch(scratch_patch, true);
            map_core_->sample_wheel_profiles(scratch_profiles, true);
            const auto stats = map_core_->statistics();
            const auto vio_st = vio_->status();
            ++local_seq;

            const bool any_sensor_healthy = cam_healthy || lidar_healthy;
            {
                const std::scoped_lock lock{output_mutex_};
                published_local_patch_ = scratch_patch;
                published_wheel_profiles_ = scratch_profiles;
                published_elevation_stamp_ = any_sensor_healthy ? fused_stamp : Clock::time_point{};
                published_valid_ = stats.valid_cells > 0 && any_sensor_healthy;
                published_lidar_healthy_ = lidar_healthy;
                published_lio_ok_ = lio_fresh && has_lio_anchor;
                published_coverage_ = stats.under_chassis_coverage;
                published_base_z_ = map_robot_pos.z();
                published_vio_ok_ = vio_st.tracking_ok;
                published_sequence_ = local_seq;
            }

            if (stream_pub_ && stream_cfg_.enabled
                && std::chrono::duration<double>(now - last_web_pub_time).count()
                       >= 1.0 / std::max(stream_cfg_.publish_hz, 0.5)) {
                last_web_pub_time = now;
                map_core_->extract_dense_snapshot(dense_snapshot);
                visualization::StreamTelemetry tel;
                tel.frame_sequence = local_seq;
                tel.depth_fps = depth_fps_ema > 0.0 ? depth_fps_ema : lidar_fps_ema;
                tel.map_fps = map_fps_ema;
                tel.valid_pixel_ratio = std::clamp(last_valid_pixel_ratio, 0.0, 1.0);
                tel.camera_healthy = any_sensor_healthy;
                tel.lidar_healthy = lidar_healthy;
                tel.lio_tracking_ok = lio_fresh && has_lio_anchor;
                tel.using_tf = current_pose.has_tf_yaw_in_base || current_pose.has_tf_pitch_in_base;
                tel.using_camera_imu = use_camera_imu_attitude_ && current_pose.has_camera_imu;
                tel.using_leg_fk = current_pose.has_leg_height || current_pose.has_chassis_height_tof;
                if (lio_fresh && has_lio_anchor)
                    tel.pose_mode_label = cam_healthy ? "PointLIO+Depth" : "PointLIO-Mid360";
                else if (lidar_healthy)
                    tel.pose_mode_label = cam_healthy ? "Mid360+Depth" : "Mid360-Deskew";
                else
                    tel.pose_mode_label =
                        use_direct_vio_mode ? (vio_cfg_.enabled ? "VSLAM-VIO" : "Camera-IMU")
                                            : (vio_cfg_.enabled ? "Robot-VIO" : "Robot-Odom");
                tel.cam_pitch_down_deg = last_cam_pose.look_pitch_down_rad * kernel::kRad2Deg;
                tel.cam_roll_deg = last_cam_pose.look_roll_rad * kernel::kRad2Deg;
                tel.gimbal_yaw_rad = current_pose.gimbal_yaw;
                tel.gimbal_pitch_rad = current_pose.gimbal_pitch;
                tel.odom_x_m = map_robot_pos.x();
                tel.odom_y_m = map_robot_pos.y();
                tel.odom_yaw_rad = map_robot_yaw;
                tel.base_z_m = map_robot_pos.z();
                tel.camera_z_m = last_cam_pose.origin_odom.z();
                tel.camera_look_yaw_odom = last_cam_pose.look_yaw_odom;
                tel.camera_look_pitch_down_rad = last_cam_pose.look_pitch_down_rad;
                tel.vio = vio_st;
                const auto& traj = vio_->trajectory();
                tel.trajectory.assign(traj.begin(), traj.end());
                tel.stats = stats;

                stream_pub_->publish(
                    last_valid_frame.get(), dense_snapshot, scratch_profiles,
                    map_cfg_.profile_points(), map_cfg_.profile_x_min_m, map_cfg_.profile_step_m,
                    map_cfg_.height_scale_m, map_cfg_.blind_zone_radius_m, tel);
            }

            if (publish_ros_topics_
                && std::chrono::duration<double>(now - last_ros_pub_time).count()
                       >= 1.0 / std::max(ros_publish_hz_, 0.5)) {
                last_ros_pub_time = now;
                publish_ros_visualizations(scratch_cloud, scratch_grid);
            }

            if (log_stats_interval_s_ > 0.0
                && std::chrono::duration<double>(now - last_log_time).count()
                       >= log_stats_interval_s_) {
                last_log_time = now;
                RCLCPP_INFO(
                    get_logger(),
                    "ElevationMap[%s]: base=(%.2f,%.2f,%.2f)m yaw=%.1fdeg gyaw=%.1fdeg "
                    "lio=%s lidar=%.1fHz depth=%.1fHz cells=%zu/%zu under=%.1f%%",
                    (lio_fresh && has_lio_anchor)
                        ? "LIO"
                        : (lidar_healthy ? "LIDAR" : (use_direct_vio_mode ? "VIO" : "ROBOT")),
                    map_robot_pos.x(), map_robot_pos.y(), map_robot_pos.z(),
                    map_robot_yaw * kernel::kRad2Deg, current_pose.gimbal_yaw * kernel::kRad2Deg,
                    (lio_active_now || (lio_fresh && has_lio_anchor)) ? "OK" : "OFF", lidar_fps_ema,
                    depth_fps_ema, stats.valid_cells, stats.total_cells,
                    100.0 * stats.under_chassis_coverage);
            }
        }
    }

    static std::pair<Eigen::Vector3d, double> propagate_from_lio_anchor(
        const kernel::PoseSnapshot& target_pose, const Eigen::Vector3d& lio_anchor_base_pos,
        double lio_anchor_base_yaw, const Eigen::Vector3d& lio_anchor_odom_pos,
        double lio_anchor_odom_yaw) {
        const Eigen::Vector2d dxy_odom =
            target_pose.odom_position.head<2>() - lio_anchor_odom_pos.head<2>();
        const double dyaw = kernel::wrap_angle_diff(target_pose.odom_yaw, lio_anchor_odom_yaw);
        const double yaw_align =
            kernel::wrap_angle_diff(lio_anchor_base_yaw, lio_anchor_odom_yaw);
        const double c = std::cos(yaw_align);
        const double s = std::sin(yaw_align);
        Eigen::Vector3d out_pos = lio_anchor_base_pos;
        out_pos.x() += c * dxy_odom.x() - s * dxy_odom.y();
        out_pos.y() += s * dxy_odom.x() + c * dxy_odom.y();
        out_pos.z() += target_pose.odom_position.z() - lio_anchor_odom_pos.z();
        const double out_yaw = kernel::wrap_angle_diff(lio_anchor_base_yaw + dyaw, 0.0);
        return {out_pos, out_yaw};
    }

    static double estimate_initial_height_above_floor(
        const realsense_camera::DepthFrame& frame, const Eigen::Matrix3d& r_lvl_from_opt,
        double fallback_height_m) {
        const auto& intr = frame.intrinsics;
        const double inv_fx = 1.0 / intr.fx;
        const double inv_fy = 1.0 / intr.fy;
        const double dscale = intr.depth_scale_m;
        std::vector<double> z_samples;
        z_samples.reserve(512);
        for (int v = 0; v < intr.height; v += 16) {
            const std::uint16_t* row =
                frame.data.data()
                + static_cast<std::size_t>(v) * static_cast<std::size_t>(intr.width);
            const double yn = (static_cast<double>(v) - intr.cy) * inv_fy;
            for (int u = 0; u < intr.width; u += 16) {
                const std::uint16_t raw = row[u];
                if (raw == 0)
                    continue;
                const double z = static_cast<double>(raw) * dscale;
                if (z < 0.25 || z > 3.0)
                    continue;
                const Eigen::Vector3d p_opt(
                    (static_cast<double>(u) - intr.cx) * inv_fx * z, yn * z, z);
                const double pz = (r_lvl_from_opt * p_opt).z();
                if (pz < -0.18 && pz > -2.2)
                    z_samples.push_back(pz);
            }
        }
        if (z_samples.size() < 24)
            return fallback_height_m;
        const std::size_t idx = z_samples.size() / 10;
        std::nth_element(
            z_samples.begin(), z_samples.begin() + static_cast<std::ptrdiff_t>(idx),
            z_samples.end());
        return std::clamp(-z_samples[idx], 0.20, 2.00);
    }

    void publish_ros_visualizations(
        std::vector<kernel::ElevationPointCloudItem>& cloud_buf,
        std::vector<std::int8_t>& grid_buf) {
        const auto stamp = get_clock()->now();
        if (elevation_cloud_pub_) {
            map_core_->extract_point_cloud(cloud_buf);
            elevation_cloud_pub_->publish(build_pointcloud2(cloud_buf, odom_frame_id_, stamp));
        }
        if (local_patch_cloud_pub_) {
            map_core_->extract_local_patch_cloud(cloud_buf, true);
            local_patch_cloud_pub_->publish(build_pointcloud2(cloud_buf, base_frame_id_, stamp));
        }
        if (elevation_grid_pub_) {
            map_core_->extract_occupancy_grid(grid_buf);
            nav_msgs::msg::OccupancyGrid grid_msg;
            grid_msg.header.stamp = stamp;
            grid_msg.header.frame_id = odom_frame_id_;
            grid_msg.info.resolution = static_cast<float>(map_cfg_.resolution_m);
            grid_msg.info.width = static_cast<std::uint32_t>(map_core_->cell_n());
            grid_msg.info.height = static_cast<std::uint32_t>(map_core_->cell_n());
            const double half =
                0.5 * static_cast<double>(map_core_->cell_n()) * map_cfg_.resolution_m;
            grid_msg.info.origin.position.x = map_core_->center().x() - half;
            grid_msg.info.origin.position.y = map_core_->center().y() - half;
            grid_msg.info.origin.position.z = map_core_->center().z();
            grid_msg.info.origin.orientation.w = 1.0;
            grid_msg.data = grid_buf;
            elevation_grid_pub_->publish(std::move(grid_msg));
        }
    }

    static sensor_msgs::msg::PointCloud2 build_pointcloud2(
        const std::vector<kernel::ElevationPointCloudItem>& items, const std::string& frame_id,
        const rclcpp::Time& stamp) {
        sensor_msgs::msg::PointCloud2 msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = frame_id;
        msg.height = 1;
        msg.width = static_cast<std::uint32_t>(items.size());
        msg.is_bigendian = false;
        msg.is_dense = true;

        auto make_field = [](const std::string& name, std::uint32_t offset) {
            sensor_msgs::msg::PointField f;
            f.name = name;
            f.offset = offset;
            f.datatype = sensor_msgs::msg::PointField::FLOAT32;
            f.count = 1;
            return f;
        };
        msg.fields = {
            make_field("x", 0),          make_field("y", 4),         make_field("z", 8),
            make_field("intensity", 12), make_field("variance", 16), make_field("age", 20),
        };
        msg.point_step = 24;
        msg.row_step = msg.point_step * msg.width;
        msg.data.resize(msg.row_step);
        for (std::size_t i = 0; i < items.size(); ++i) {
            const float vals[6] = {
                items[i].x,          items[i].y,        items[i].z,
                items[i].confidence, items[i].variance, items[i].age_s,
            };
            std::memcpy(msg.data.data() + i * 24, vals, sizeof(vals));
        }
        return msg;
    }

    InputInterface<realsense_camera::DepthFrameConstPtr> depth_frame_;
    InputInterface<std::uint64_t> camera_frame_sequence_;
    InputInterface<bool> camera_healthy_;
    InputInterface<bool> camera_imu_healthy_;
    InputInterface<Eigen::Quaterniond> camera_imu_quaternion_;
    InputInterface<Eigen::Vector3d> camera_imu_gyro_;

    InputInterface<realsense_camera::DepthFrameConstPtr> aux_depth_frame_;
    InputInterface<std::uint64_t> aux_camera_frame_sequence_;
    InputInterface<bool> aux_camera_healthy_;

    InputInterface<rmcs_description::Tf> tf_;
    InputInterface<Eigen::Quaterniond> chassis_imu_quaternion_;
    InputInterface<Eigen::Vector3d> chassis_imu_gyro_;
    InputInterface<rmcs_description::wheel_leg::JointVector> wheel_leg_position_;
    InputInterface<rmcs_description::wheel_leg::JointVector> wheel_leg_velocity_;
    InputInterface<Eigen::Vector3d> wheel_leg_gravity_;
    InputInterface<double> gimbal_yaw_angle_;
    InputInterface<double> gimbal_pitch_angle_;
    InputInterface<double> chassis_height_tof_;
    InputInterface<double> front_distance_tof_;
    InputInterface<std::size_t> reset_count_;
    InputInterface<double> update_rate_;

    OutputInterface<std::vector<double>> local_patch_output_;
    OutputInterface<std::vector<double>> wheel_profiles_output_;
    OutputInterface<Clock::time_point> elevation_stamp_output_;
    OutputInterface<Clock::time_point> depth_exposure_output_;
    OutputInterface<bool> elevation_valid_;
    OutputInterface<bool> lidar_healthy_output_;
    OutputInterface<bool> lio_tracking_output_;
    OutputInterface<double> under_chassis_coverage_;
    OutputInterface<double> base_height_output_;
    OutputInterface<bool> vio_tracking_output_;
    OutputInterface<std::size_t> map_frame_sequence_;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr lio_odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lio_cloud_sub_;
#ifdef RMCS_ELEVATION_HAS_LIVOX_DRIVER2
    rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr raw_livox_sub_;
#endif
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr elevation_cloud_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr local_patch_cloud_pub_;
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr elevation_grid_pub_;

    kernel::GimbalExtrinsicsConfig extrinsics_{};
    kernel::AuxCameraExtrinsicsConfig aux_cam_cfg_{};
    kernel::LidarExtrinsicsConfig lidar_extrinsics_{};
    kernel::TofExtrinsicsConfig tof_cfg_{};
    kernel::ElevationMapConfig map_cfg_{};
    kernel::VioConfig vio_cfg_{};
    visualization::StreamConfig stream_cfg_{};
    std::unique_ptr<kernel::ElevationMapCore> map_core_;
    std::unique_ptr<kernel::VisualInertialOdometry> vio_;
    std::unique_ptr<visualization::StreamPublisher> stream_pub_;
    kernel::PoseHistoryBuffer pose_history_{2048};

    std::string lidar_mode_ = "auto";
    std::string lidar_point_lio_cloud_topic_ = "/cloud_registered_undistort";
    std::string lidar_point_lio_odom_topic_ = "/odom";
    std::string lidar_raw_custom_topic_ = "/livox/lidar";
    double lidar_stale_timeout_ms_ = 250.0;
    int lidar_point_stride_ = 1;
    double lidar_deskew_bucket_ms_ = 1.0;

    std::string pose_mode_ = "auto";
    double wheel_radius_m_ = 0.06;
    double initial_camera_height_m_ = 0.55;
    bool use_camera_imu_attitude_ = true;
    bool use_tf_gimbal_ = true;
    bool use_camera_imu_fallback_ = true;
    bool seed_under_chassis_on_reset_ = false;
    bool robot_chassis_available_ = false;

    double bench_gimbal_yaw_amp_rad_ = 0.0;
    double bench_gimbal_yaw_freq_hz_ = 0.25;
    double bench_gimbal_pitch_amp_rad_ = 0.0;
    double bench_gimbal_pitch_freq_hz_ = 0.20;
    double bench_linear_vx_m_s_ = 0.0;
    double bench_chassis_yaw_rate_rad_s_ = 0.0;

    bool publish_ros_topics_ = true;
    double ros_publish_hz_ = 10.0;
    double log_stats_interval_s_ = 2.0;
    std::string odom_frame_id_ = "odom";
    std::string base_frame_id_ = "base_link";

    double nominal_dt_ = 0.001;
    Clock::time_point start_time_{};
    Clock::time_point last_update_time_{};
    Eigen::Vector2d odom_xy_ = Eigen::Vector2d::Zero();
    double odom_yaw_ = 0.0;
    double cam_imu_yaw_ = 0.0;
    double base_z_m_ = 0.35;
    std::size_t last_reset_count_ = 0;
    std::uint64_t last_submitted_cam_seq_ = 0;
    std::uint64_t last_submitted_aux_seq_ = 0;
    std::size_t ticks_since_motion_notify_ = 0;
    std::size_t motion_notify_divisor_ = 20;

    std::mutex work_mutex_;
    std::condition_variable_any work_cv_;
    realsense_camera::DepthFrameConstPtr pending_frame_;
    realsense_camera::DepthFrameConstPtr pending_aux_frame_;
    kernel::LidarScanPacketPtr pending_lio_scan_;
    kernel::LidarScanPacketPtr pending_raw_scan_;
    std::deque<kernel::LioOdometrySample> lio_odom_history_;
    kernel::ClockOffsetEstimator lio_clock_offset_;
    kernel::ClockOffsetEstimator raw_lidar_clock_offset_;
    std::uint64_t lidar_rx_seq_ = 0;
    Clock::time_point last_lidar_recv_{};
    Clock::time_point last_lio_odom_recv_{};
    kernel::PoseSnapshot latest_pose_for_worker_;
    bool latest_camera_healthy_ = false;
    bool latest_robot_mode_ = false;
    bool work_pending_ = false;
    bool reset_worker_requested_ = false;

    std::mutex output_mutex_;
    std::vector<double> published_local_patch_;
    std::vector<double> published_wheel_profiles_;
    Clock::time_point published_elevation_stamp_{};
    bool published_valid_ = false;
    bool published_lidar_healthy_ = false;
    bool published_lio_ok_ = false;
    double published_coverage_ = 0.0;
    double published_base_z_ = 0.35;
    bool published_vio_ok_ = false;
    std::size_t published_sequence_ = 0;
    std::size_t last_copied_sequence_ = 0;

    std::jthread worker_thread_;
};

} // namespace rmcs_elevation_mapping

#include <pluginlib/class_list_macros.hpp>

PLUGINLIB_EXPORT_CLASS(rmcs_elevation_mapping::ElevationMapperComponent, rmcs_executor::Component)
