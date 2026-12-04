#include "radial.hpp"
#include "core.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace bocp {
  RadialGrid::RadialGrid(const double radius, const double width) : radius_(radius), width_(width) {
    // Limit each MPI histogram to a representable MPI count.
    if (radius <= 0 || width <= 0 || radius / width > INT_MAX / 2) {
      throw std::invalid_argument("Invalid radial bin width or too many radial shells");
    }
    wall_bin_count_ = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(radius / width)));
    // A quotient just above an integer can round its multiple back onto R.
    if (wall_bin_count_ > 1 && static_cast<double>(wall_bin_count_ - 1) * width >= radius) { --wall_bin_count_; }
  }

  double RadialGrid::edge(const std::size_t index) const noexcept(true) {
    if (index == size()) { return 2 * radius_; }
    if (index >= wall_bin_count_) { return radius_ + static_cast<double>(index - wall_bin_count_) * width_; }
    return static_cast<double>(index) * width_;
  }

  std::size_t RadialGrid::bin(const double distance) const noexcept(true) {
    const auto offset = distance > radius_ ? wall_bin_count_ : 0;
    const auto local  = static_cast<std::size_t>((distance - edge(offset)) / width_);
    auto index        = offset + std::min(local, wall_bin_count_ - 1);
    // Compare with the actual edges for right-closed shells and rounded ratios.
    if (index > offset && distance <= edge(index)) {
      --index;
    } else if (index + 1 < size() && distance > edge(index + 1)) {
      ++index;
    }
    return index;
  }

  ShellCounts RadialGrid::histogram(const Vectors& positions) const {
    ShellCounts counts(size());
    if (positions.size() == 0U) { throw std::invalid_argument("Empty radial frame"); }
    std::size_t reference  = 0;
    double nearest_squared = std::numeric_limits<double>::max();
    for (std::size_t i = 0; i < positions.size(); ++i) {
      const auto p          = positions.get(i);
      const double squared  = dot(p, p);
      const double distance = std::sqrt(squared);
      if (!(distance <= radius_ * (1.0 + 64 * std::numeric_limits<double>::epsilon()))) {
        throw std::runtime_error("Trajectory ion outside the reflecting sphere");
      }
      ++counts.center[bin(std::min(distance, radius_))];
      if (squared < nearest_squared) {
        nearest_squared = squared;
        reference       = i;
      }
    }
    const auto origin = positions.get(reference);
    for (std::size_t i = 0; i < positions.size(); ++i) {
      if (i != reference) { ++counts.pair[bin(std::min(norm(positions.get(i) - origin), 2 * radius_))]; }
    }
    return counts;
  }

  std::size_t RadialGrid::extent(const ShellCounts& counts) const noexcept(true) {
    auto end = size();
    while (end > wall_bin_count_ && (counts.pair[end - 1] == 0U)) { --end; }
    return end;
  }
}    // namespace bocp
