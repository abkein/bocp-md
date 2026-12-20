#pragma once
#include "core.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bocp {
  using Counts = std::vector<std::uint64_t>;

  struct RadialGrid {
    double dr{};
    std::vector<double> edges;
    [[nodiscard]] std::size_t bins() const noexcept(true) { return edges.empty() ? 0 : edges.size() - 1; }
  };

  RadialGrid width_grid(const double limit, const double dr);
  RadialGrid density_grid(const double radius, const std::size_t bins);
  // Return the first enclosing shell in center-to-wall order. The outermost
  // shell contains all remaining confined ions. Requires at least one shell.
  template <class SquaredEdge>
  std::size_t enclosing_shell(const double r2, const std::size_t bins,
                              const SquaredEdge& squared_edge) noexcept(noexcept(squared_edge(std::size_t{}))) {
    std::size_t first = 0, last = bins - 1;
    while (first < last) {
      const auto mid = first + (last - first) / 2;
      if (r2 <= squared_edge(mid)) {
        last = mid;
      } else {
        first = mid + 1;
      }
    }
    return first;
  }
  void extend_pair_grid(RadialGrid& grid, const double farthest);
  double farthest_pair_distance(const Vectors& positions) noexcept(true);

  enum class ReferenceMode : std::uint8_t { border, core };
  struct ProfileGrids {
    RadialGrid fp, fc, g;
    ReferenceMode mode = ReferenceMode::border;
    double radius{}, core_radius{};
  };
  struct ProfileCounts {
    explicit ProfileCounts(const ProfileGrids& grids);
    Counts fp, fc, cab, mab;
  };
  std::vector<double> normalized_profile(const RadialGrid& grid, const Counts& counts, const std::size_t frames, const Counts& references = {});
  ProfileCounts count_profiles(const Vectors& positions, const ProfileGrids& grids);
}    // namespace bocp
