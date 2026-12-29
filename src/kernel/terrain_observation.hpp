#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <span>

namespace rmcs_elevation_mapping::kernel {

using TerrainClock = std::chrono::steady_clock;
using WheelProfile = std::array<double, 2 * 40 * 3>;

struct TerrainCloud {
    TerrainClock::time_point exposure{};
    WheelProfile profile{};
};

class TrackBins {
public:
    void add(double x, double y, double z) {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || x < -0.425 || x >= 1.575
            || std::abs(std::abs(y) - 0.22) > 0.04 || std::abs(z) > 1.0)
            return;
        const auto index = static_cast<std::size_t>((x + 0.425) / 0.05) + (y < 0 ? 40 : 0);
        if (index >= bins_.size())
            return;
        auto& bin = bins_[index];
        bin.minimum = std::min(bin.minimum, z);
        bin.maximum = std::max(bin.maximum, z);
        bin.sum += z;
        ++bin.count;
    }

    WheelProfile sample() const {
        WheelProfile result{};
        for (std::size_t i = 0; i < bins_.size(); ++i) {
            const auto& bin = bins_[i];
            if (bin.count < 2 || bin.maximum - bin.minimum > 0.06)
                continue;
            result[3 * i] = 2.0 * bin.sum / static_cast<double>(bin.count);
            result[3 * i + 1] = std::min(0.9, 0.3 * static_cast<double>(bin.count));
        }
        return result;
    }

private:
    struct Bin {
        double minimum = 1.0, maximum = -1.0, sum = 0.0;
        std::size_t count = 0;
    };
    std::array<Bin, 80> bins_{};
};

// Select a fresh, high-coverage wheel-track profile while rejecting stale or pre-reset maps.
inline double select_profile(
    std::span<const double> source, TerrainClock::time_point exposure,
    TerrainClock::time_point reset, TerrainClock::time_point now, double best,
    std::span<double> out, double max_age_s = 0.12) {
    const double elapsed = std::chrono::duration<double>(now - exposure).count();
    if (exposure <= reset || elapsed < 0.0 || elapsed >= max_age_s
        || source.size() != WheelProfile{}.size() || out.size() != source.size())
        return best;
    WheelProfile clean{};
    std::array<double, 2> mass{};
    for (std::size_t i = 0; i < source.size(); i += 3) {
        const double h = source[i], c = source[i + 1], a = source[i + 2];
        if (!(std::abs(h) <= 2.0 && c >= 0.2 && c <= 1.0 && a >= 0.0 && a < 1.0 / 30.0))
            continue;
        clean[i] = h;
        clean[i + 1] = c;
        clean[i + 2] = a;
        mass[i / 120] += c * (1.0 - a * 30.0);
    }
    const double score = std::min(mass[0], mass[1]);
    if (score <= std::max(best, 3.0))
        return best;
    std::copy(clean.begin(), clean.end(), out.begin());
    return score;
}

} // namespace rmcs_elevation_mapping::kernel
