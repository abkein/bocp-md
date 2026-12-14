#pragma once

#include "core.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace bocp {
  struct PressureSphere {
    double radius_fraction{}, radius_squared{}, volume{};
  };

  std::vector<PressureSphere> make_pressure_spheres(const double radius, const std::size_t count);
  // State is confined by the system wall, so sphere 0 contains every ion.
  // Internal sphere boundaries are inclusive. Requires a nonempty sphere list.
  std::size_t innermost_pressure_sphere(const Vec3& position, const std::span<const PressureSphere> spheres) noexcept(true);
  struct SpherePressures {
    explicit SpherePressures(const std::size_t n) : pressure(n), kinetic(n), ion_ion(n), ion_background(n) {}
    std::vector<double> pressure, kinetic, ion_ion, ion_background;
  };
  // The outer virial uses saved total forces. Interior virials include only pairs
  // with both members in the sphere.
  SpherePressures sphere_pressures(const State& state, const std::span<const PressureSphere> spheres);
}    // namespace bocp
