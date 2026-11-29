#pragma once

#include "core.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace bocp {
  struct PressureSphere {
    double radius_fraction{}, radius_squared{}, volume{};
  };

  std::vector<PressureSphere> make_pressure_spheres(const std::size_t particles, const std::size_t count);
  // State is confined by the system wall, so sphere 0 contains every ion.
  // Internal sphere boundaries are inclusive. Requires a nonempty sphere list.
  std::size_t innermost_pressure_sphere(const Vec3& position, const std::span<const PressureSphere> spheres) noexcept(true);
  // Pair energies must have been evaluated at these positions. Kinetic moments
  // are evaluated here, after the final Verlet kick and thermostat update.
  std::vector<double> sphere_pressures(const State& state, const std::span<const PressureSphere> spheres,
                                       const std::span<const double> pair_energies);
}    // namespace bocp
