#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <rclcpp/node.hpp>
#include <rclcpp/qos.hpp>
#include <rclcpp/subscription.hpp>
#include <rmcs_executor/component.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include "kernel/terrain_observation.hpp"

namespace rmcs_elevation_mapping {

class TerrainObservation
    : public rmcs_executor::Component
    , public rclcpp::Node {
    using Clock = kernel::TerrainClock;
    using Cloud = sensor_msgs::msg::PointCloud2;

public:
    TerrainObservation()
        : Node(
              get_component_name(),
              rclcpp::NodeOptions{}.automatically_declare_parameters_from_overrides(true)) {
        register_input("/chassis/reset_count", reset_, false);
        register_input("/wheel_leg/perception/wheel_profiles", map_profiles_, false);
        register_input("/wheel_leg/perception/elevation_stamp", map_stamp_, false);
        register_input("/wheel_leg/perception/depth_exposure", depth_exposure_, false);
        register_input("/wheel_leg/perception/elevation_valid", valid_, false);
        register_input("/perception/depth_camera/healthy", depth_healthy_, false);
        register_input("/wheel_leg/perception/lidar_healthy", lidar_healthy_, false);
        register_output(
            "/wheel_leg/rl/features/terrain", output_,
            std::vector<double>(kernel::WheelProfile{}.size()));
        register_output("/wheel_leg/perception/terrain_score", score_, 0.0);

        max_age_s_ = get_parameter_or<double>("max_age_s", 0.18);
        const auto topic = get_parameter_or<std::string>("leveled_cloud_topic", "");
        if (!topic.empty()) {
            subscription_ = create_subscription<Cloud>(
                topic, rclcpp::SensorDataQoS().keep_last(1),
                [this](Cloud::ConstSharedPtr cloud) { read_cloud(*cloud); });
        }
    }

    void update() override {
        const auto time = Clock::now();
        std::fill(output_->begin(), output_->end(), 0.0);
        *score_ = 0.0;
        if (reset_.ready() && *reset_ != last_reset_) {
            last_reset_ = *reset_;
            reset_at_ = time;
            cached_ = {};
            return;
        }
        const bool any_sensor_ok = (lidar_healthy_.ready() && *lidar_healthy_)
                                || (depth_healthy_.ready() && *depth_healthy_);
        const Clock::time_point stamp =
            map_stamp_.ready()
                ? *map_stamp_
                : (depth_exposure_.ready() ? *depth_exposure_ : Clock::time_point{});
        if (valid_.ready() && *valid_ && map_profiles_.ready() && any_sensor_ok) {
            *score_ = kernel::select_profile(
                *map_profiles_, stamp, reset_at_, time, 0.0, *output_, max_age_s_);
        }
        if (subscription_) {
            if (std::unique_lock lock{mutex_, std::try_to_lock};
                lock.owns_lock() && pending_.exposure > cached_.exposure) {
                cached_ = pending_;
            }
            *score_ = kernel::select_profile(
                cached_.profile, cached_.exposure, reset_at_, time, *score_, *output_, max_age_s_);
        }
    }

private:
    // Only gravity-leveled, time-aligned, self-filtered XYZ maps. Never consume raw Livox packets.
    void read_cloud(const Cloud& cloud) {
        if (cloud.header.frame_id != "base_footprint" || cloud.is_bigendian || cloud.point_step < 12
            || !cloud.width || !cloud.height
            || std::uint64_t{cloud.width} * cloud.point_step > cloud.row_step
            || std::uint64_t{cloud.height} * cloud.row_step > cloud.data.size()
            || cloud.header.stamp.sec <= 0 || cloud.header.stamp.nanosec >= 1000000000u)
            return;
        const auto received = Clock::now();
        const auto age = now().nanoseconds() - rclcpp::Time(cloud.header.stamp).nanoseconds();
        const auto max_age_ns = static_cast<std::int64_t>(max_age_s_ * 1.0e9);
        if (age < 0 || age >= max_age_ns)
            return;
        std::array<std::size_t, 3> offsets{};
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            const auto field =
                std::find_if(cloud.fields.begin(), cloud.fields.end(), [i](const auto& f) {
                    return f.name.size() == 1 && f.name[0] == "xyz"[i];
                });
            if (field == cloud.fields.end()
                || field->datatype != sensor_msgs::msg::PointField::FLOAT32 || field->count != 1
                || field->offset > cloud.point_step - sizeof(float))
                return;
            offsets[i] = field->offset;
        }
        kernel::TrackBins bins;
        for (std::size_t row = 0; row < cloud.height; ++row) {
            for (std::size_t col = 0; col < cloud.width; ++col) {
                const auto* point =
                    cloud.data.data() + row * cloud.row_step + col * cloud.point_step;
                std::array<float, 3> xyz{};
                for (std::size_t i = 0; i < xyz.size(); ++i)
                    std::memcpy(&xyz[i], point + offsets[i], sizeof(float));
                bins.add(xyz[0], xyz[1], xyz[2]);
            }
        }
        kernel::TerrainCloud next{received - std::chrono::nanoseconds{age}, bins.sample()};
        std::scoped_lock lock{mutex_};
        if (next.exposure > pending_.exposure)
            pending_ = next;
    }

    InputInterface<std::size_t> reset_;
    InputInterface<std::vector<double>> map_profiles_;
    InputInterface<Clock::time_point> map_stamp_;
    InputInterface<Clock::time_point> depth_exposure_;
    InputInterface<bool> valid_, depth_healthy_, lidar_healthy_;
    OutputInterface<std::vector<double>> output_;
    OutputInterface<double> score_;

    double max_age_s_ = 0.18;
    std::size_t last_reset_ = 0;
    Clock::time_point reset_at_ = Clock::now();
    std::mutex mutex_;
    kernel::TerrainCloud pending_, cached_;
    rclcpp::Subscription<Cloud>::SharedPtr subscription_;
};

} // namespace rmcs_elevation_mapping

#include <pluginlib/class_list_macros.hpp>

PLUGINLIB_EXPORT_CLASS(rmcs_elevation_mapping::TerrainObservation, rmcs_executor::Component)
