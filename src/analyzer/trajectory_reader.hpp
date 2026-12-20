#pragma once

#include "core.hpp"
#include "schema.hpp"
#include <adios2/cxx/ADIOS.h>
#include <adios2/cxx/Engine.h>
#include <adios2/cxx/IO.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bocp {
  struct FrameSample {
    std::uint64_t phase_step;
    double time, wall_virial;
  };

  class TrajectoryReader {
   public:
    explicit TrajectoryReader(const std::string& path);
    [[nodiscard]] std::size_t particles() const noexcept(true) { return particles_; }
    [[nodiscard]] double radius() const noexcept(true) { return radius_; }
    [[nodiscard]] const auto& steps() const noexcept(true) { return steps_; }
    [[nodiscard]] const auto& phases() const noexcept(true) { return phases_; }
    Attributes attributes();
    // Intervals use adjacent dumps in the full trajectory, independently of frame selection.
    std::vector<FrameSample> sample_intervals();
    void read(const std::size_t frame, Vectors& positions, Vectors* velocities, Vectors* forces);

   private:
    adios2::ADIOS adios_;
    adios2::IO io_;
    adios2::Engine engine_;
    std::size_t particles_;
    double radius_;
    std::vector<std::uint64_t> steps_;
    std::vector<std::uint8_t> phases_;
  };
}    // namespace bocp
