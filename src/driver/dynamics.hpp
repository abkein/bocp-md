#pragma once

#include "core.hpp"

#include <cstddef>
#include <cstdint>

namespace bocp {
  enum class Initialization : std::uint8_t { uniform, bcc };
  struct InitializationOptions {
    Initialization method = Initialization::uniform;
    double min_distance   = 0.1;
    std::size_t max_tries = 10000;
    Vec3 bcc_offset{};    // Fractions of the conventional cubic cell side.
  };
  struct InitializationReport {
    std::size_t bcc_iterations{};
  };
  double bcc_lattice_spacing() noexcept(true);
  InitializationReport initialize(State& state, const double radius, const double temperature, const std::uint64_t seed,
                                  const InitializationOptions& options = {});
  // Exact free-flight billiard map. On success, wall_impulse receives the total
  // outward normal momentum delivered to the wall by this ion (unit mass).
  bool reflected_drift(Vec3& position, Vec3& velocity, const double radius, const double dt, double* wall_impulse = nullptr) noexcept(true);
  void kick(State& state, const double dt) noexcept(true);
  // The particle state is replicated, so each rank obtains the full impulse.
  double drift(State& state, const double radius, const double dt);
  void thermostat(State& state, const double temperature, const double friction, const double duration, const std::uint64_t seed,
                  const std::uint64_t stream) noexcept(true);
  bool finite_state(const State& state) noexcept(true);

}    // namespace bocp
