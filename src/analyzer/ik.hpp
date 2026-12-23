#pragma once
#include "core.hpp"
#include "radial.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace bocp {
  enum class IKAlgorithm : std::uint8_t { direct, accelerated };
  inline constexpr std::size_t ik_terms = 16;

  struct IKGrid {
    IKGrid(const double radius, const std::size_t shells, const IKAlgorithm method);
    IKAlgorithm algorithm;
    RadialGrid radial;
    std::vector<double> volumes;
  };

  struct IKPressures {
    explicit IKPressures(const std::size_t n) : kinetic_rr(n), kinetic_tt(n), pair_rr(n), pair_tt(n), pressure_rr(n), pressure_tt(n) {}
    std::vector<double> kinetic_rr, kinetic_tt, pair_rr, pair_tt, pressure_rr, pressure_tt;
  };
  inline constexpr std::array ik_fields{std::pair{"kinetic_rr", &IKPressures::kinetic_rr},   std::pair{"kinetic_tt", &IKPressures::kinetic_tt},
                                        std::pair{"pair_rr", &IKPressures::pair_rr},         std::pair{"pair_tt", &IKPressures::pair_tt},
                                        std::pair{"pressure_rr", &IKPressures::pressure_rr}, std::pair{"pressure_tt", &IKPressures::pressure_tt}};

  // Straight-line ion stress, with the background treated as a body force.
  IKPressures ik_pressures(const Vectors& positions, const Vectors& velocities, const IKGrid& grid);
}    // namespace bocp
