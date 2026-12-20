#pragma once

#include "core.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <utility>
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
    explicit SpherePressures(const std::size_t n) :
        pressure(n), kinetic(n), ion_ion(n), ion_background(n), ion_ion_restricted(n), pressure_restricted(n) {}
    std::vector<double> pressure, kinetic, ion_ion, ion_background, ion_ion_restricted, pressure_restricted;
  };
  // Keep the order of the MPI transfers and the file fields in sync.
  inline constexpr std::array sphere_fields{std::pair{"pressure", &SpherePressures::pressure},
                                            std::pair{"kinetic", &SpherePressures::kinetic},
                                            std::pair{"ion_ion", &SpherePressures::ion_ion},
                                            std::pair{"ion_background", &SpherePressures::ion_background},
                                            std::pair{"ion_ion_restricted", &SpherePressures::ion_ion_restricted},
                                            std::pair{"pressure_restricted", &SpherePressures::pressure_restricted}};
  // Enclosed pairs require both ions inside. The restricted virial uses
  // the saved conservative force on each interior ion, including exterior sources.
  SpherePressures sphere_pressures(const State& state, const std::span<const PressureSphere> spheres);
}    // namespace bocp
