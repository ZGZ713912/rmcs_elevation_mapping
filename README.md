# rmcs_elevation_mapping

Standalone RMCS sub-repository (patterned after `rmcs_auto_aim_v2`) for multi-sensor rolling 2.5D elevation mapping on wheel-leg robots, fusing **gimbal-Yaw mounted Livox Mid-360 (Point-LIO or raw `CustomMsg` per-point deskewing)**, **multi-depth RealSense D435i cameras**, and **chassis ToF sensors** into gravity-leveled, base-yaw-aligned terrain observations for RL inference.

## Architecture

- **Multi-Sensor Inputs**:
  - **Livox Mid-360 (`lidar_mode`: `auto` | `point_lio` | `raw_livox` | `disabled`)**:
    - *Point-LIO mode*: Subscribes to `/odom` (`nav_msgs/Odometry`) and `/cloud_registered_undistort` (`sensor_msgs/PointCloud2`), inverts `T_base<-yaw(theta_yaw) * T_yaw<-lidar` in strict SE(3) to recover chassis 6-DoF pose under dynamic chassis Roll/Pitch and gimbal Yaw spin, and fuses dense deskewed points into the shared rolling grid.
    - *Raw Livox fallback*: Subscribes directly to `/livox/lidar` (`livox_ros_driver2/msg/CustomMsg`) and performs 1 ms bucketed per-point SE(3) deskewing using RMCS's 1 kHz `PoseHistoryBuffer`.
  - **Depth Cameras (`realsense_camera::DepthFrame`)**: Optional primary (`/perception/depth_camera/*`) and auxiliary (`/perception/depth_camera_aux/*`) depth cameras for near-field blind-spot coverage with quadratic depth variance weighting.
  - **Chassis ToF**: Optional `/chassis/tof/chassis_height/distance` (tilt-compensated vertical height anchor) and `/chassis/tof/front_distance/distance` (forward near-field step pinning).
- **RMCS `/tf` & Dynamic Roll/Pitch Compensation**: Extracts `BaseLink <- YawLink` and `BaseLink <- PitchLink` directly from `/tf` (`fast_tf::cast`) combined with 1 kHz chassis BMI088 orientation, keeping the RL elevation patch (`/wheel_leg/perception/elevation_map`) and wheel-track profiles (`/wheel_leg/perception/wheel_profiles`) strictly gravity-leveled and base-yaw-aligned.
- **RL Feature Bridge (`rmcs_elevation_mapping::TerrainObservation`)**: Applies freshness and DR16 reset gating to publish `/wheel_leg/rl/features/terrain` (240-dim left/right wheel-track profile) and `/wheel_leg/perception/terrain_score`.
- **Core Mapping (`elevation_mapping_cupy`-modeled)**: Odom-aligned $O(1)$ rolling 2.5D grid, per-sensor Kalman variance fusion, tilted-body articulated self-filter, Mahalanobis outlier gating, edge sharpening, 3D raycasting visibility cleanup, hole inpainting, and 20–30 s under-chassis blind-spot memory.
- **Web Streaming (`tool/`)**: See [doc/streaming.md](doc/streaming.md).
