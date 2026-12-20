#include "analysis_writer.hpp"
#include "core.hpp"
#include "output.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "sample.hpp"
#include "trajectory_reader.hpp"

#include <adios2/common/ADIOSTypes.h>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace bocp {
  AnalysisWriter::AnalysisWriter(const std::string& path, const bool overwrite, const ProfileGrids& grids, const std::size_t spheres,
                                 const bool whole_system) : io_(adios_.DeclareIO("analysis")) {
    io_.SetEngine("BP5");
    io_.DefineAttribute<std::uint32_t>("bocp_analysis_version", 1);
    io_.DefineAttribute("radius", grids.radius);
    io_.DefineVariable<std::uint64_t>("step");
    io_.DefineVariable<std::uint8_t>("phase");
    const auto define_counts = [&](const char* name, const std::size_t bins) {
      if (bins != 0) { io_.DefineVariable<std::uint64_t>(name, {bins}, {0}, {bins}, adios2::ConstantDims); }
    };
    define_counts("fp_counts", grids.fp.bins());
    define_counts("fc_counts", grids.fc.bins());
    define_counts("g_cab", grids.g.bins());
    define_counts("g_mab", grids.g.bins());
    if (spheres != 0) {
      for (const auto* name : {"sphere_pressure", "sphere_kinetic", "sphere_ion_ion", "sphere_ion_background"}) {
        io_.DefineVariable<double>(name, {spheres}, {0}, {spheres}, adios2::ConstantDims);
      }
    }
    if (whole_system) {
      io_.DefineVariable<std::uint64_t>("phase_step");
      io_.DefineVariable<double>("time");
      for (const auto* name : observable_names) { io_.DefineVariable<double>(name); }
    }
    if (!std::filesystem::create_directory(path)) { check_trajectory_output(path, overwrite); }
    engine_ = io_.Open(path, adios2::Mode::Write);
  }

  void AnalysisWriter::write(const std::uint64_t step, const std::uint8_t phase, const ProfileCounts& counts, const SpherePressures& spheres,
                             const FrameSample* sample, const Observables::Values& values) {
    engine_.BeginStep();
    engine_.Put("step", step);
    engine_.Put("phase", phase);
    if (!counts.fp.empty()) { engine_.Put("fp_counts", counts.fp.data()); }
    if (!counts.fc.empty()) { engine_.Put("fc_counts", counts.fc.data()); }
    if (!counts.cab.empty()) {
      engine_.Put("g_cab", counts.cab.data());
      engine_.Put("g_mab", counts.mab.data());
    }
    if (phase == 1 && !spheres.pressure.empty()) {
      engine_.Put("sphere_pressure", spheres.pressure.data());
      engine_.Put("sphere_kinetic", spheres.kinetic.data());
      engine_.Put("sphere_ion_ion", spheres.ion_ion.data());
      engine_.Put("sphere_ion_background", spheres.ion_background.data());
    }
    if (sample != nullptr) {
      engine_.Put("phase_step", sample->phase_step);
      engine_.Put("time", sample->time);
      for (std::size_t i = 0; i < values.size(); ++i) { engine_.Put(observable_names[i], values[i]); }
    }
    engine_.EndStep();
  }

  void AnalysisWriter::close() {
    engine_.Close();
  }
}    // namespace bocp
