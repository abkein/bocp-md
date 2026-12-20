#pragma once

#include "core.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "trajectory_reader.hpp"

#include <adios2/cxx/ADIOS.h>
#include <adios2/cxx/Engine.h>
#include <adios2/cxx/IO.h>
#include <cstddef>
#include <cstdint>
#include <string>

namespace bocp {
  class AnalysisWriter {
   public:
    AnalysisWriter(const std::string& path, const bool overwrite, const ProfileGrids& grids, const std::size_t spheres, const bool whole_system);
    void write(const std::uint64_t step, const std::uint8_t phase, const ProfileCounts& counts, const SpherePressures& spheres,
               const FrameSample* sample, const Observables::Values& values);
    void close();

   private:
    adios2::ADIOS adios_;
    adios2::IO io_;
    adios2::Engine engine_;
  };
}    // namespace bocp
