#pragma once
#include "core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bocp {
  // A cell is at least cutoff wide, so its 26 neighbors cover every candidate.
  // Limit the number of cells to O(N) even for a tiny cutoff.
  class NeighborCells {
   public:
    NeighborCells(const std::size_t particles, const double radius, const double cutoff) :
        radius_(radius), width_(std::max(cutoff, radius / std::cbrt(static_cast<double>(particles)))),
        side_(static_cast<std::size_t>(std::ceil(2.0 * radius / width_))), heads_(side_ * side_ * side_, -1), next_(particles, -1) {}

    void insert(const std::size_t index, const Vec3& point) noexcept(true) {
      const auto cell = coordinates(point);
      auto& head      = heads_[flatten(cell[0], cell[1], cell[2])];
      next_[index]    = head;
      head            = static_cast<std::int32_t>(index);
    }

    template <class Predicate>
    [[nodiscard]] bool any_candidate(const Vec3& point, Predicate predicate) const noexcept(noexcept(predicate(std::size_t{}))) {
      const auto cell  = coordinates(point);
      const auto lower = [](const std::size_t i) noexcept(true) {
        return i == 0 ? 0 : i - 1;
      };
      for (auto x = lower(cell[0]); x <= std::min(cell[0] + 1, side_ - 1); ++x) {
        for (auto y = lower(cell[1]); y <= std::min(cell[1] + 1, side_ - 1); ++y) {
          for (auto z = lower(cell[2]); z <= std::min(cell[2] + 1, side_ - 1); ++z) {
            for (auto j = heads_[flatten(x, y, z)]; j >= 0; j = next_[j]) {
              if (predicate(static_cast<std::size_t>(j))) { return true; }
            }
          }
        }
      }
      return false;
    }

    template <class Visitor>
    void for_each_candidate(const Vec3& point, Visitor visit) const noexcept(noexcept(visit(std::size_t{}))) {
      (void) any_candidate(point, [&](const std::size_t j) noexcept(noexcept(visit(j))) {
        visit(j);
        return false;
      });
    }

   private:
    [[nodiscard]] std::array<std::size_t, 3> coordinates(const Vec3& p) const noexcept(true) {
      const auto coordinate = [this](const double x) noexcept(true) {
        return std::min(static_cast<std::size_t>(std::max(0.0, (x + radius_) / width_)), side_ - 1);
      };
      return {coordinate(p.x), coordinate(p.y), coordinate(p.z)};
    }
    [[nodiscard]] std::size_t flatten(const std::size_t x, const std::size_t y, const std::size_t z) const noexcept(true) {
      return (x * side_ + y) * side_ + z;
    }
    double radius_, width_;
    std::size_t side_;
    std::vector<std::int32_t> heads_, next_;
  };
}    // namespace bocp
