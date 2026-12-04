#include "../src/core.hpp"
#include "../src/radial.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
  // Compare the cutoff cell search to exhaustive ordered pairs in 3D.
  void compare(const bocp::Vectors& positions, const bocp::ProfileGrids& grids) {
    const auto actual   = bocp::count_profiles(positions, grids);
    const auto distance = [](const bocp::Vec3& p) {
      return std::hypot(p.x, p.y, p.z);
    };
    for (std::size_t bin = 0; bin < grids.g.bins(); ++bin) {
      const auto a = grids.g.edges[bin], b = grids.g.edges[bin + 1];
      std::size_t references = 0, pairs = 0;
      for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto origin   = positions.get(i);
        const double r      = distance(origin);
        const bool eligible = grids.mode == bocp::ReferenceMode::border ? r + b <= grids.radius : r + grids.g.edges.back() <= grids.core_radius;
        if (!eligible) { continue; }
        ++references;
        for (std::size_t j = 0; j < positions.size(); ++j) {
          const double separation = distance(positions.get(j) - origin);
          if (j != i && a <= separation && separation < b) { ++pairs; }
        }
      }
      if (actual.cab[bin] != pairs || actual.mab[bin] != references) {
        throw std::runtime_error("Bulk profile disagrees with exhaustive ordered pairs");
      }
    }
  }

  void check_wall_rounding() {
    constexpr double tiny = 0x1p-55;
    bocp::Vectors positions(3);
    positions.set(1, {.x = tiny});
    positions.set(2, {.x = 1});
    bocp::ProfileGrids grids;
    grids.radius = grids.core_radius = 1;
    for (const auto mode : {bocp::ReferenceMode::border, bocp::ReferenceMode::core}) {
      grids.mode = mode;
      grids.g    = bocp::width_grid(tiny, tiny);
      if (bocp::count_profiles(positions, grids).mab[0] != 2) { throw std::runtime_error("A wall ion cannot serve as a reference"); }
      grids.g = bocp::width_grid(1, 1);
      if (bocp::count_profiles(positions, grids).mab[0] != 1) { throw std::runtime_error("Only the center qualifies for a shell reaching R"); }
    }
  }
}    // namespace

int main() try {
  check_wall_rounding();
  constexpr std::size_t n = 343;
  constexpr double radius = 7;
  bocp::State state(n);
  bocp::initialize(state, radius, 1, 23, {.min_distance = 0});
  bocp::ProfileGrids grids;
  grids.radius      = radius;
  grids.core_radius = 5.5;
  for (const double cutoff : {0.83, 2.4}) {
    grids.g = bocp::width_grid(cutoff, 0.19);
    for (const auto mode : {bocp::ReferenceMode::border, bocp::ReferenceMode::core}) {
      grids.mode = mode;
      compare(state.position, grids);
    }
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
