#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <fcntl.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <sys/stat.h>
#include <unistd.h>

#include <realsense_camera/depth_frame.hpp>

#include "kernel/elevation_map_core.hpp"
#include "kernel/gimbal_kinematics.hpp"
#include "kernel/visual_inertial_odometry.hpp"

namespace rmcs_elevation_mapping::visualization {

struct StreamConfig {
    bool enabled = true;
    std::string ipc_dir = "/tmp/rmcs_elevation";
    double publish_hz = 15.0;
    int jpeg_quality = 82;
    double depth_vis_min_m = 0.22;
    double depth_vis_max_m = 3.20;
    // World-frame elevation visualization color range [m] (ground ~ 0.0 m).
    double elevation_vis_min_m = -0.30;
    double elevation_vis_max_m = 0.90;
    double camera_hfov_deg = 87.0;

    // Optional GStreamer RTP H.264 output (same workflow as rmcs_auto_aim_v2 + mediamtx).
    bool enable_rtp_stream = false;
    std::string rtp_host = "127.0.0.1";
    int rtp_port = 5002;
    int rtp_fps = 15;
};

struct StreamTelemetry {
    std::size_t frame_sequence = 0;
    double depth_fps = 0.0;
    double map_fps = 0.0;
    double valid_pixel_ratio = 0.0;
    bool camera_healthy = false;
    bool lidar_healthy = false;
    bool lio_tracking_ok = false;
    bool using_tf = false;
    bool using_camera_imu = false;
    bool using_leg_fk = false;
    std::string pose_mode_label = "VSLAM-VIO";
    double cam_pitch_down_deg = 0.0;
    double cam_roll_deg = 0.0;
    double gimbal_yaw_rad = 0.0;
    double gimbal_pitch_rad = 0.0;
    double odom_x_m = 0.0;
    double odom_y_m = 0.0;
    double odom_yaw_rad = 0.0;
    double base_z_m = 0.35;
    double camera_z_m = 0.55;
    double camera_look_yaw_odom = 0.0;
    double camera_look_pitch_down_rad = 0.0;
    kernel::VioStatus vio{};
    std::vector<Eigen::Vector3d> trajectory;
    kernel::ElevationMapStatistics stats{};
};

// Renders colorized Depth Camera + World-Frame Rolling Elevation Map + VSLAM trajectory,
// writes atomic JPEG & JSON snapshots to IPC dir for the tool/ Web UI, handles remote reset FIFO,
// and optionally pushes a combined side-by-side RTP/H264 stream (matching rmcs_auto_aim_v2).
class StreamPublisher {
public:
    explicit StreamPublisher(const StreamConfig& config = {})
        : cfg_(config) {
        if (!cfg_.enabled)
            return;
        std::error_code ec;
        std::filesystem::create_directories(cfg_.ipc_dir, ec);
        setup_reset_fifo();
        if (cfg_.enable_rtp_stream)
            open_rtp_pipeline();
    }

    ~StreamPublisher() {
        if (reset_fifo_fd_ >= 0) {
            ::close(reset_fifo_fd_);
            reset_fifo_fd_ = -1;
        }
    }

    StreamPublisher(const StreamPublisher&) = delete;
    StreamPublisher& operator=(const StreamPublisher&) = delete;

    [[nodiscard]] bool poll_reset_request() noexcept {
        if (reset_fifo_fd_ < 0)
            return false;
        char buf[64];
        bool requested = false;
        while (true) {
            const ssize_t n = ::read(reset_fifo_fd_, buf, sizeof(buf));
            if (n > 0)
                requested = true;
            else
                break;
        }
        return requested;
    }

    void publish(
        const realsense_camera::DepthFrame* depth_frame, const kernel::DenseGridSnapshot& grid,
        const std::vector<double>& wheel_profiles, int profile_points, double profile_x_min,
        double profile_step, double height_scale_m, double blind_zone_radius_m,
        const StreamTelemetry& telemetry) {
        if (!cfg_.enabled)
            return;

        cv::Mat depth_bgr = (depth_frame != nullptr && depth_frame->valid())
                              ? render_depth(depth_frame, telemetry)
                              : render_lidar_filter_view(grid, telemetry);
        cv::Mat elev_bgr = render_elevation_map(grid, blind_zone_radius_m, telemetry);

        const std::vector<int> jpg_params{cv::IMWRITE_JPEG_QUALITY, cfg_.jpeg_quality};
        std::vector<std::uint8_t> jpg_buf;
        if (!depth_bgr.empty() && cv::imencode(".jpg", depth_bgr, jpg_buf, jpg_params))
            write_file_atomic(cfg_.ipc_dir + "/depth.jpg", jpg_buf.data(), jpg_buf.size());

        if (!elev_bgr.empty() && cv::imencode(".jpg", elev_bgr, jpg_buf, jpg_params))
            write_file_atomic(cfg_.ipc_dir + "/elevation.jpg", jpg_buf.data(), jpg_buf.size());

        publish_state_json(
            grid, wheel_profiles, profile_points, profile_x_min, profile_step, height_scale_m,
            blind_zone_radius_m, telemetry);

        if (rtp_writer_ && rtp_writer_->isOpened() && !depth_bgr.empty() && !elev_bgr.empty()) {
            cv::Mat combined(480, 1120, CV_8UC3, cv::Scalar(16, 18, 24));
            cv::Mat depth_resized;
            cv::resize(depth_bgr, depth_resized, cv::Size(640, 480));
            cv::Mat elev_resized;
            cv::resize(elev_bgr, elev_resized, cv::Size(480, 480));
            depth_resized.copyTo(combined(cv::Rect(0, 0, 640, 480)));
            elev_resized.copyTo(combined(cv::Rect(640, 0, 480, 480)));
            rtp_writer_->write(combined);
        }
    }

private:
    void setup_reset_fifo() {
        const std::string fifo_path = cfg_.ipc_dir + "/reset";
        ::mkfifo(fifo_path.c_str(), 0666);
        reset_fifo_fd_ = ::open(fifo_path.c_str(), O_RDWR | O_NONBLOCK);
    }

    void open_rtp_pipeline() {
        const std::string pipeline = std::format(
            "appsrc ! videoconvert ! video/x-raw,format=I420,width=1120,height=480,framerate={}/1 "
            "! x264enc tune=zerolatency bitrate=4000 speed-preset=ultrafast key-int-max=30 "
            "! rtph264pay config-interval=1 pt=96 ! udpsink host={} port={}",
            std::max(1, cfg_.rtp_fps), cfg_.rtp_host, cfg_.rtp_port);
        rtp_writer_ = std::make_unique<cv::VideoWriter>(
            pipeline, cv::CAP_GSTREAMER, 0, static_cast<double>(std::max(1, cfg_.rtp_fps)),
            cv::Size(1120, 480), true);
        if (!rtp_writer_->isOpened())
            rtp_writer_.reset();
    }

    static void write_file_atomic(const std::string& path, const void* data, std::size_t size) {
        const std::string tmp = path + ".tmp";
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open())
            return;
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        ofs.close();
        std::rename(tmp.c_str(), path.c_str());
    }

    cv::Mat render_lidar_filter_view(
        const kernel::DenseGridSnapshot& grid, const StreamTelemetry& telemetry) const {
        constexpr int kW = 640;
        constexpr int kH = 480;
        cv::Mat canvas(kH, kW, CV_8UC3, cv::Scalar(14, 17, 23));

        const double map_len =
            grid.n > 0 ? static_cast<double>(grid.n) * grid.resolution_m : 4.0;
        const double half = 0.5 * map_len;
        const double px_per_m = static_cast<double>(kH - 64) / std::max(map_len, 1.0);
        const double cx = 0.5 * kW;
        const double cy = 0.5 * (kH + 22);

        auto to_px = [&](double dx, double dy) -> cv::Point {
            const int px = static_cast<int>(std::lround(cx - dy * px_per_m));
            const int py = static_cast<int>(std::lround(cy - dx * px_per_m));
            return cv::Point(px, py);
        };

        // Metric range rings (0.5m, 1.0m, 1.5m, 2.0m).
        const double rx = grid.robot_xy.x() - grid.center.x();
        const double ry = grid.robot_xy.y() - grid.center.y();
        const auto rpt = to_px(rx, ry);
        for (double r : {0.5, 1.0, 1.5, 2.0}) {
            if (r > half + 0.1)
                continue;
            const int rad = static_cast<int>(std::lround(r * px_per_m));
            cv::circle(canvas, rpt, rad, cv::Scalar(38, 44, 58), 1, cv::LINE_AA);
            cv::putText(
                canvas, std::format("{:.1f}m", r), cv::Point(rpt.x + rad + 3, rpt.y - 2),
                cv::FONT_HERSHEY_SIMPLEX, 0.34, cv::Scalar(110, 120, 140), 1, cv::LINE_AA);
        }
        cv::line(
            canvas, to_px(-half, 0.0), to_px(half, 0.0), cv::Scalar(38, 44, 58), 1);
        cv::line(
            canvas, to_px(0.0, -half), to_px(0.0, half), cv::Scalar(38, 44, 58), 1);

        // Draw categorized Mid-360 points: filtered points first, accepted terrain points on top.
        auto color_for = [](std::uint8_t cat) -> cv::Scalar {
            switch (cat) {
            case 0: return cv::Scalar(115, 235, 125); // Accepted (green)
            case 1: return cv::Scalar(110, 115, 128); // Range blind/far (gray)
            case 2: return cv::Scalar(45, 200, 255);  // Ceiling/height filtered (amber/yellow)
            case 3: return cv::Scalar(230, 95, 245);  // Self-filter (magenta)
            case 4: return cv::Scalar(85, 85, 255);   // Mahalanobis outlier (red)
            case 5: return cv::Scalar(255, 220, 90);  // Edge sharpen (cyan)
            default: return cv::Scalar(180, 180, 180);
            }
        };

        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& pt : grid.debug_points) {
                const bool is_acc = (pt.category == 0);
                if ((pass == 0 && is_acc) || (pass == 1 && !is_acc))
                    continue;
                const auto p = to_px(pt.x_rel, pt.y_rel);
                if (p.x < 4 || p.x >= kW - 4 || p.y < 36 || p.y >= kH - 26)
                    continue;
                cv::circle(canvas, p, is_acc ? 2 : 2, color_for(pt.category), cv::FILLED);
            }
        }

        // Draw chassis footprint & heading.
        const double cyaw = std::cos(grid.robot_yaw);
        const double syaw = std::sin(grid.robot_yaw);
        auto bpt = [&](double bx, double by) {
            return to_px(rx + cyaw * bx - syaw * by, ry + syaw * bx + cyaw * by);
        };
        const std::vector<cv::Point> box{
            bpt(0.28, 0.24), bpt(0.28, -0.24), bpt(-0.28, -0.24), bpt(-0.28, 0.24)};
        cv::polylines(canvas, box, true, cv::Scalar(245, 248, 255), 2, cv::LINE_AA);
        cv::arrowedLine(canvas, rpt, bpt(0.45, 0.0), cv::Scalar(70, 220, 255), 2, cv::LINE_AA, 0, 0.25);

        if (grid.debug_points.empty()) {
            cv::putText(
                canvas, "Waiting for Mid-360 LiDAR point cloud...", cv::Point(135, kH / 2),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(170, 182, 204), 1, cv::LINE_AA);
        }

        // Top HUD bar.
        const auto& fs = grid.filter_stats;
        const double keep_pct = fs.raw_input_points > 0
                                  ? 100.0 * static_cast<double>(fs.accepted_points)
                                        / static_cast<double>(fs.raw_input_points)
                                  : 0.0;
        cv::rectangle(canvas, cv::Rect(0, 0, kW, 34), cv::Scalar(10, 12, 18), cv::FILLED);
        const std::string hud = std::format(
            "Mid-360 Filter  Raw:{}  Keep:{}({:.0f}%)  Ceil:{}  Self:{}  Maha:{}",
            fs.raw_input_points, fs.accepted_points, keep_pct, fs.rejected_ceiling,
            fs.rejected_self_filter, fs.rejected_mahalanobis);
        cv::putText(
            canvas, hud, cv::Point(10, 22), cv::FONT_HERSHEY_SIMPLEX, 0.45,
            cv::Scalar(230, 238, 250), 1, cv::LINE_AA);

        // Bottom legend bar.
        cv::rectangle(canvas, cv::Rect(0, kH - 24, kW, 24), cv::Scalar(10, 12, 18), cv::FILLED);
        const std::array<std::pair<const char*, std::uint8_t>, 6> legend{{
            {"Keep", 0}, {"Ceil", 2}, {"Self", 3}, {"MahaOut", 4}, {"Edge", 5}, {"Range", 1},
        }};
        int lx = 14;
        for (const auto& [name, cat] : legend) {
            cv::circle(canvas, cv::Point(lx, kH - 12), 4, color_for(cat), cv::FILLED);
            cv::putText(
                canvas, name, cv::Point(lx + 9, kH - 8), cv::FONT_HERSHEY_SIMPLEX, 0.38,
                cv::Scalar(210, 218, 232), 1, cv::LINE_AA);
            lx += 96;
        }
        return canvas;
    }

    cv::Mat render_depth(
        const realsense_camera::DepthFrame* frame, const StreamTelemetry& telemetry) const {
        if (frame == nullptr || !frame->valid()) {
            cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(16, 18, 24));
            cv::putText(
                blank, "Waiting for RealSense D435i Z16 stream...", cv::Point(100, 240),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(180, 190, 210), 1, cv::LINE_AA);
            return blank;
        }

        const int w = frame->intrinsics.width;
        const int h = frame->intrinsics.height;
        const double scale = frame->intrinsics.depth_scale_m;
        const double zmin = cfg_.depth_vis_min_m;
        const double inv_span = 1.0 / std::max(cfg_.depth_vis_max_m - zmin, 0.1);

        cv::Mat gray(h, w, CV_8UC1, cv::Scalar(0));
        cv::Mat mask(h, w, CV_8UC1, cv::Scalar(0));
        for (int y = 0; y < h; ++y) {
            const std::uint16_t* src =
                frame->data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
            std::uint8_t* dst = gray.ptr<std::uint8_t>(y);
            std::uint8_t* m = mask.ptr<std::uint8_t>(y);
            for (int x = 0; x < w; ++x) {
                const std::uint16_t raw = src[x];
                if (raw == 0)
                    continue;
                const double d = static_cast<double>(raw) * scale;
                if (d < zmin || d > cfg_.depth_vis_max_m)
                    continue;
                const double norm = 1.0 - std::clamp((d - zmin) * inv_span, 0.0, 1.0);
                dst[x] = static_cast<std::uint8_t>(std::lround(norm * 255.0));
                m[x] = 255;
            }
        }

        cv::Mat color;
        cv::applyColorMap(gray, color, cv::COLORMAP_TURBO);
        color.setTo(cv::Scalar(18, 20, 26), mask == 0);

        const int cx = w / 2;
        const int cy = h / 2;
        cv::line(
            color, cv::Point(cx - 14, cy), cv::Point(cx + 14, cy), cv::Scalar(240, 245, 255), 1);
        cv::line(
            color, cv::Point(cx, cy - 14), cv::Point(cx, cy + 14), cv::Scalar(240, 245, 255), 1);

        const std::uint16_t center_mm =
            frame->data
                [static_cast<std::size_t>(cy) * static_cast<std::size_t>(w)
                 + static_cast<std::size_t>(cx)];
        const std::string center_txt =
            center_mm > 0 ? std::format("{:.2f}m", static_cast<double>(center_mm) * scale) : "--";
        cv::putText(
            color, center_txt, cv::Point(cx + 16, cy - 6), cv::FONT_HERSHEY_SIMPLEX, 0.52,
            cv::Scalar(245, 250, 255), 1, cv::LINE_AA);

        cv::rectangle(color, cv::Rect(0, 0, w, 34), cv::Scalar(12, 14, 20), cv::FILLED);
        const std::string hud = std::format(
            "D435i {}x{} {:.1f}fps  CamIMU PitchDn:{:+.1f} Roll:{:+.1f}  Z:{:.2f}m", w, h,
            telemetry.depth_fps, telemetry.cam_pitch_down_deg, telemetry.cam_roll_deg,
            telemetry.camera_z_m);
        cv::putText(
            color, hud, cv::Point(10, 23), cv::FONT_HERSHEY_SIMPLEX, 0.48,
            cv::Scalar(230, 238, 250), 1, cv::LINE_AA);

        const int bar_w = 140;
        const int bar_h = 10;
        const int bx = w - bar_w - 14;
        const int by = h - 24;
        for (int i = 0; i < bar_w; ++i) {
            cv::Mat px(1, 1, CV_8UC1, cv::Scalar(255 - i * 255 / bar_w));
            cv::Mat cpx;
            cv::applyColorMap(px, cpx, cv::COLORMAP_TURBO);
            const auto bgr = cpx.at<cv::Vec3b>(0, 0);
            cv::line(color, cv::Point(bx + i, by), cv::Point(bx + i, by + bar_h), bgr, 1);
        }
        cv::rectangle(color, cv::Rect(bx, by, bar_w, bar_h), cv::Scalar(220, 225, 235), 1);
        cv::putText(
            color, std::format("{:.1f}m", cfg_.depth_vis_min_m), cv::Point(bx, by - 4),
            cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(230, 235, 245), 1, cv::LINE_AA);
        cv::putText(
            color, std::format("{:.1f}m", cfg_.depth_vis_max_m), cv::Point(bx + bar_w - 32, by - 4),
            cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(230, 235, 245), 1, cv::LINE_AA);
        return color;
    }

    cv::Mat render_elevation_map(
        const kernel::DenseGridSnapshot& grid, double blind_zone_radius_m,
        const StreamTelemetry& telemetry) const {
        constexpr int kSize = 480;
        cv::Mat canvas(kSize, kSize, CV_8UC3, cv::Scalar(16, 18, 24));
        if (grid.n <= 0 || grid.elevation.size() != static_cast<std::size_t>(grid.n * grid.n))
            return canvas;

        const int n = grid.n;
        const double zmin = cfg_.elevation_vis_min_m;
        const double inv_span = 1.0 / std::max(cfg_.elevation_vis_max_m - zmin, 0.1);
        const double base_z = grid.center.z();

        // Render WORLD-FRAME elevation (z_world = center.z + elevation_rel) so lifting/lowering
        // the camera or squatting the chassis keeps the terrain color stable!
        cv::Mat raw_gray(n, n, CV_8UC1, cv::Scalar(0));
        cv::Mat raw_valid(n, n, CV_8UC1, cv::Scalar(0));
        cv::Mat raw_conf(n, n, CV_32FC1, cv::Scalar(0.0f));
        for (int ix = 0; ix < n; ++ix) {
            const int row = n - 1 - ix;
            for (int iy = 0; iy < n; ++iy) {
                const int col = n - 1 - iy;
                const std::size_t idx = static_cast<std::size_t>(ix * n + iy);
                const float h_rel = grid.elevation[idx];
                if (!std::isfinite(h_rel))
                    continue;
                const double h_world = static_cast<double>(h_rel) + base_z;
                const double norm = std::clamp((h_world - zmin) * inv_span, 0.0, 1.0);
                raw_gray.at<std::uint8_t>(row, col) =
                    static_cast<std::uint8_t>(std::lround(norm * 255.0));
                raw_valid.at<std::uint8_t>(row, col) = 255;
                raw_conf.at<float>(row, col) = grid.confidence[idx];
            }
        }

        cv::Mat color_small;
        cv::applyColorMap(raw_gray, color_small, cv::COLORMAP_TURBO);
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                if (raw_valid.at<std::uint8_t>(r, c) == 0) {
                    color_small.at<cv::Vec3b>(r, c) = cv::Vec3b(20, 23, 30);
                } else {
                    const float conf = std::clamp(raw_conf.at<float>(r, c), 0.25f, 1.0f);
                    auto& bgr = color_small.at<cv::Vec3b>(r, c);
                    bgr[0] = static_cast<std::uint8_t>(bgr[0] * conf + 20.0f * (1.0f - conf));
                    bgr[1] = static_cast<std::uint8_t>(bgr[1] * conf + 23.0f * (1.0f - conf));
                    bgr[2] = static_cast<std::uint8_t>(bgr[2] * conf + 30.0f * (1.0f - conf));
                }
            }
        }
        cv::resize(color_small, canvas, cv::Size(kSize, kSize), 0.0, 0.0, cv::INTER_NEAREST);

        const double map_len = static_cast<double>(n) * grid.resolution_m;
        const double px_per_m = static_cast<double>(kSize) / map_len;
        auto odom_to_px = [&](double dx_from_center, double dy_from_center) -> cv::Point {
            const double px = (grid.half_length_m - dy_from_center) * px_per_m;
            const double py = (grid.half_length_m - dx_from_center) * px_per_m;
            return cv::Point(static_cast<int>(std::lround(px)), static_cast<int>(std::lround(py)));
        };

        // Subtle 0.5 m grid lines.
        for (double d = -grid.half_length_m; d <= grid.half_length_m + 1e-6; d += 0.5) {
            const auto p0 = odom_to_px(d, -grid.half_length_m);
            const auto p1 = odom_to_px(d, grid.half_length_m);
            cv::line(canvas, p0, p1, cv::Scalar(48, 54, 68), 1);
            const auto q0 = odom_to_px(-grid.half_length_m, d);
            const auto q1 = odom_to_px(grid.half_length_m, d);
            cv::line(canvas, q0, q1, cv::Scalar(48, 54, 68), 1);
        }

        // Draw short-term VSLAM trajectory trail in cyan.
        if (telemetry.trajectory.size() >= 2) {
            std::vector<cv::Point> trail;
            trail.reserve(telemetry.trajectory.size());
            for (const auto& pt : telemetry.trajectory) {
                trail.push_back(odom_to_px(pt.x() - grid.center.x(), pt.y() - grid.center.y()));
            }
            cv::polylines(canvas, trail, false, cv::Scalar(255, 225, 80), 2, cv::LINE_AA);
        }

        const double rx = grid.robot_xy.x() - grid.center.x();
        const double ry = grid.robot_xy.y() - grid.center.y();
        const auto robot_pt = odom_to_px(rx, ry);

        cv::circle(
            canvas, robot_pt, static_cast<int>(std::lround(blind_zone_radius_m * px_per_m)),
            cv::Scalar(110, 220, 255), 1, cv::LINE_AA);

        const double half_fov = (cfg_.camera_hfov_deg * 0.5) * 3.14159265358979323846 / 180.0;
        const double cone_len = std::min(1.6, grid.half_length_m * 0.85);
        const double yaw_l = telemetry.camera_look_yaw_odom + half_fov;
        const double yaw_r = telemetry.camera_look_yaw_odom - half_fov;
        const auto p_cone_l =
            odom_to_px(rx + cone_len * std::cos(yaw_l), ry + cone_len * std::sin(yaw_l));
        const auto p_cone_r =
            odom_to_px(rx + cone_len * std::cos(yaw_r), ry + cone_len * std::sin(yaw_r));
        cv::line(canvas, robot_pt, p_cone_l, cv::Scalar(80, 255, 190), 1, cv::LINE_AA);
        cv::line(canvas, robot_pt, p_cone_r, cv::Scalar(80, 255, 190), 1, cv::LINE_AA);

        const double cy = std::cos(grid.robot_yaw);
        const double sy = std::sin(grid.robot_yaw);
        auto body_pt = [&](double bx, double by) {
            return odom_to_px(rx + cy * bx - sy * by, ry + sy * bx + cy * by);
        };
        const std::vector<cv::Point> footprint{
            body_pt(0.28, 0.24), body_pt(0.28, -0.24), body_pt(-0.28, -0.24), body_pt(-0.28, 0.24)};
        cv::polylines(canvas, footprint, true, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        cv::arrowedLine(
            canvas, robot_pt, body_pt(0.42, 0.0), cv::Scalar(70, 220, 255), 2, cv::LINE_AA, 0,
            0.25);

        cv::rectangle(canvas, cv::Rect(0, 0, kSize, 34), cv::Scalar(12, 14, 20), cv::FILLED);
        const std::string hud = std::format(
            "{}  LIO:{}  Z:{:.2f}m  cells:{}  under:{:.0f}%", telemetry.pose_mode_label,
            telemetry.lio_tracking_ok ? "OK" : (telemetry.vio.tracking_ok ? "VIO" : "PRED"),
            telemetry.base_z_m, telemetry.stats.valid_cells,
            telemetry.stats.under_chassis_coverage * 100.0);
        cv::putText(
            canvas, hud, cv::Point(10, 23), cv::FONT_HERSHEY_SIMPLEX, 0.44,
            cv::Scalar(230, 238, 250), 1, cv::LINE_AA);

        return canvas;
    }

    void publish_state_json(
        const kernel::DenseGridSnapshot& grid, const std::vector<double>& wheel_profiles,
        int profile_points, double profile_x_min, double profile_step, double height_scale_m,
        double blind_zone_radius_m, const StreamTelemetry& t) const {
        const int step = std::max(1, grid.n / 50);
        const int dn = grid.n / step;
        const double center_z = grid.center.z();

        std::string json;
        json.reserve(98304);
        const auto& fs = grid.filter_stats;
        json += std::format(
            "{{\"seq\":{},\"cameraHealthy\":{},\"lidarHealthy\":{},\"lioTrackingOk\":{},"
            "\"usingTf\":{},\"usingCameraImu\":{},"
            "\"usingLegFk\":{},\"poseMode\":\"{}\","
            "\"depthFps\":{:.1f},\"mapFps\":{:.1f},\"validPixelRatio\":{:.3f},"
            "\"validCells\":{},\"totalCells\":{},\"fusedPoints\":{},"
            "\"underChassisCoverage\":{:.4f},\"driftZ\":{:.4f},"
            "\"minElevation\":{:.4f},\"maxElevation\":{:.4f},"
            "\"minElevationWorld\":{:.4f},\"maxElevationWorld\":{:.4f},"
            "\"imuRollDeg\":{:.2f},\"imuPitchDeg\":{:.2f},"
            "\"gimbalYawRad\":{:.4f},\"gimbalPitchRad\":{:.4f},"
            "\"odomX\":{:.4f},\"odomY\":{:.4f},\"odomYaw\":{:.4f},"
            "\"baseZ\":{:.4f},\"cameraZ\":{:.4f},"
            "\"lookYawOdom\":{:.4f},\"lookPitchDownRad\":{:.4f},"
            "\"blindZoneRadiusM\":{:.3f},\"cameraHfovDeg\":{:.1f},"
            "\"elevVisMinM\":{:.2f},\"elevVisMaxM\":{:.2f},"
            "\"filterStats\":{{\"raw\":{},\"accepted\":{},\"range\":{},\"ceiling\":{},"
            "\"selfFilter\":{},\"outOfMap\":{},\"mahalanobis\":{},\"edgeSharpen\":{},\"visCleared\":{}}},"
            "\"vio\":{{\"ok\":{},\"inliers\":{},\"extracted\":{},\"rmseMm\":{:.1f},"
            "\"submapVoxels\":{},\"degenerateXy\":{}}},"
            "\"trajectory\":[",
            t.frame_sequence, t.camera_healthy ? "true" : "false",
            t.lidar_healthy ? "true" : "false", t.lio_tracking_ok ? "true" : "false",
            t.using_tf ? "true" : "false",
            t.using_camera_imu ? "true" : "false", t.using_leg_fk ? "true" : "false",
            t.pose_mode_label, t.depth_fps, t.map_fps, t.valid_pixel_ratio, t.stats.valid_cells,
            t.stats.total_cells, t.stats.fused_points_last_frame, t.stats.under_chassis_coverage,
            t.stats.cumulative_drift_z_m, t.stats.min_elevation_m, t.stats.max_elevation_m,
            t.stats.min_elevation_m + center_z, t.stats.max_elevation_m + center_z, t.cam_roll_deg,
            t.cam_pitch_down_deg, t.gimbal_yaw_rad, t.gimbal_pitch_rad, t.odom_x_m, t.odom_y_m,
            t.odom_yaw_rad, t.base_z_m, t.camera_z_m, t.camera_look_yaw_odom,
            t.camera_look_pitch_down_rad, blind_zone_radius_m, cfg_.camera_hfov_deg,
            cfg_.elevation_vis_min_m, cfg_.elevation_vis_max_m,
            fs.raw_input_points, fs.accepted_points, fs.rejected_range, fs.rejected_ceiling,
            fs.rejected_self_filter, fs.rejected_out_of_map, fs.rejected_mahalanobis,
            fs.rejected_edge_sharpen, fs.visibility_cleared_cells,
            t.vio.tracking_ok ? "true" : "false", t.vio.inliers, t.vio.extracted_points,
            t.vio.rmse_m * 1000.0, t.vio.submap_voxels, t.vio.degenerate_xy ? "true" : "false");

        const std::size_t max_trail = 160;
        const std::size_t t_stride =
            t.trajectory.size() > max_trail ? (t.trajectory.size() / max_trail + 1) : 1;
        bool first_t = true;
        for (std::size_t i = 0; i < t.trajectory.size(); i += t_stride) {
            if (!first_t)
                json.push_back(',');
            first_t = false;
            const auto& pt = t.trajectory[i];
            json += std::format(
                "[{:.3f},{:.3f},{:.3f}]", pt.x() - grid.center.x(), pt.y() - grid.center.y(),
                pt.z());
        }

        json += std::format(
            "],\"grid\":{{\"n\":{},\"resolutionM\":{:.4f},\"centerX\":{:.4f},\"centerY\":{:.4f},"
            "\"centerZ\":{:.4f},\"heights\":[",
            dn, grid.resolution_m * static_cast<double>(step), grid.center.x(), grid.center.y(),
            center_z);

        std::string conf_arr, inp_arr, trav_arr, ub_arr, age_arr;
        conf_arr.reserve(12000);
        inp_arr.reserve(14000);
        trav_arr.reserve(12000);
        ub_arr.reserve(14000);
        age_arr.reserve(12000);
        const bool has_inp = grid.inpainted.size() == grid.elevation.size();
        const bool has_trav = grid.traversability.size() == grid.elevation.size();
        const bool has_ub = grid.upper_bound.size() == grid.elevation.size();
        const bool has_age = grid.age_s.size() == grid.elevation.size();
        bool first = true;
        for (int ix = 0; ix < dn; ++ix) {
            for (int iy = 0; iy < dn; ++iy) {
                const int src_ix = std::min(grid.n - 1, ix * step + step / 2);
                const int src_iy = std::min(grid.n - 1, iy * step + step / 2);
                const std::size_t idx = static_cast<std::size_t>(src_ix * grid.n + src_iy);
                const float h_rel = grid.elevation[idx];
                const float c = grid.confidence[idx];
                if (!first) {
                    json.push_back(',');
                    conf_arr.push_back(',');
                    inp_arr.push_back(',');
                    trav_arr.push_back(',');
                    ub_arr.push_back(',');
                    age_arr.push_back(',');
                }
                first = false;
                if (std::isfinite(h_rel)) {
                    json += std::format("{:.3f}", static_cast<double>(h_rel) + center_z);
                    conf_arr += std::format("{:.2f}", c);
                } else {
                    json += "null";
                    conf_arr += "0";
                }
                if (has_inp && std::isfinite(grid.inpainted[idx]))
                    inp_arr += std::format("{:.3f}", static_cast<double>(grid.inpainted[idx]) + center_z);
                else
                    inp_arr += "null";

                if (has_trav && std::isfinite(grid.traversability[idx]))
                    trav_arr += std::format("{:.2f}", grid.traversability[idx]);
                else
                    trav_arr += "null";

                if (has_ub && std::isfinite(grid.upper_bound[idx]))
                    ub_arr += std::format("{:.3f}", static_cast<double>(grid.upper_bound[idx]) + center_z);
                else
                    ub_arr += "null";

                if (has_age && std::isfinite(h_rel))
                    age_arr += std::format("{:.1f}", grid.age_s[idx]);
                else
                    age_arr += "null";
            }
        }
        json += "],\"inpainted\":[";
        json += inp_arr;
        json += "],\"traversability\":[";
        json += trav_arr;
        json += "],\"upperBound\":[";
        json += ub_arr;
        json += "],\"age\":[";
        json += age_arr;
        json += "],\"confidence\":[";
        json += conf_arr;
        json += "]},\"wheelProfiles\":{\"xMin\":";
        json += std::format(
            "{:.3f},\"step\":{:.3f},\"points\":{},\"left\":[", profile_x_min, profile_step,
            profile_points);

        const auto append_side = [&](int side) {
            for (int i = 0; i < profile_points; ++i) {
                if (i > 0)
                    json.push_back(',');
                const std::size_t base = static_cast<std::size_t>((side * profile_points + i) * 3);
                if (base + 2 < wheel_profiles.size()) {
                    const double h_m = wheel_profiles[base + 0] * height_scale_m;
                    const double conf = wheel_profiles[base + 1];
                    json += std::format("[{:.3f},{:.2f}]", h_m, conf);
                } else {
                    json += "[0,0]";
                }
            }
        };
        append_side(0);
        json += "],\"right\":[";
        append_side(1);
        json += "]}}";

        write_file_atomic(cfg_.ipc_dir + "/state.json", json.data(), json.size());
    }

    StreamConfig cfg_{};
    int reset_fifo_fd_ = -1;
    std::unique_ptr<cv::VideoWriter> rtp_writer_;
};

} // namespace rmcs_elevation_mapping::visualization
