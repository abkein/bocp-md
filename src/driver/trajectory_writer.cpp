#include "trajectory_writer.hpp"
#include "core.hpp"
#include "output.hpp"
#include "schema.hpp"

#include <adios2/common/ADIOSTypes.h>
#include <adios2/cxx/Engine.h>
#include <adios2/cxx/IO.h>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <variant>

namespace bocp {
  TrajectoryWriter::TrajectoryWriter(const std::string& path, const Attributes& attributes, const bool overwrite, const bool async) :
      io_(adios_.DeclareIO("trajectory")), particles_(std::get<std::uint64_t>(attributes.at("particles"))) {
    io_.SetEngine("BP5");
    if (async) { io_.SetParameter("AsyncWrite", "true"); }
    for (const auto& [key, value] : attributes) {
      std::visit(
          [&](const auto& scalar) {
            io_.DefineAttribute(key, scalar);
          },
          value);
    }
    io_.DefineVariable<std::uint64_t>("step");
    io_.DefineVariable<std::uint64_t>("phase_step");
    io_.DefineVariable<std::uint8_t>("phase");
    io_.DefineVariable<double>("time");
    io_.DefineVariable<double>("cumulative_wall_impulse");
    for (const auto* name : {"position", "velocity", "force"}) {
      io_.DefineVariable<double>(name, {3, particles_}, {0, 0}, {3, particles_}, adios2::ConstantDims);
    }
    // Reserve a new dataset immediately before ADIOS opens it. Initialization
    // may have taken substantial time since the initial output preflight.
    if (!std::filesystem::create_directory(path)) { check_trajectory_output(path, overwrite); }
    engine_ = io_.Open(path, adios2::Mode::Write);
  }

  void TrajectoryWriter::write(const State& state, const std::uint64_t step, const std::uint64_t phase_step, const bool production, const double time,
                               const double cumulative_impulse) {
    if (state.position.size() != particles_ || state.velocity.size() != particles_ || state.force.size() != particles_) {
      throw std::invalid_argument("Trajectory particle count changed");
    }
    engine_.BeginStep();
    // BP5 persists newly defined attributes at EndStep. Do not append a timing-only frame.
    for (const auto& [name, value] : pending_) { io_.DefineAttribute(name, value); }
    pending_.clear();
    engine_.Put("step", step);
    engine_.Put("phase_step", phase_step);
    engine_.Put("phase", static_cast<std::uint8_t>(production));
    engine_.Put("time", time);
    engine_.Put("cumulative_wall_impulse", cumulative_impulse);
    engine_.Put("position", state.position.x());
    engine_.Put("velocity", state.velocity.x());
    engine_.Put("force", state.force.x());
    engine_.EndStep();
  }

  void TrajectoryWriter::close() {
    engine_.Close();
  }

}    // namespace bocp
