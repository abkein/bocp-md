#pragma once
#include "core.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bocp {
  struct ShellCounts {
    explicit ShellCounts(const std::size_t bins) : pair(bins), center(bins) {}
    std::vector<std::uint64_t> pair, center;
  };

  class RadialGrid {
   public:
    RadialGrid(const double radius, const double width);
    [[nodiscard]] std::size_t size() const noexcept(true) { return 2 * wall_bin_count_; }
    [[nodiscard]] double edge(const std::size_t index) const noexcept(true);
    [[nodiscard]] std::size_t extent(const ShellCounts& counts) const noexcept(true);
    [[nodiscard]] ShellCounts histogram(const Vectors& positions) const;

   private:
    [[nodiscard]] std::size_t bin(const double distance) const noexcept(true);
    double radius_, width_;
    std::size_t wall_bin_count_;
  };
}    // namespace bocp
