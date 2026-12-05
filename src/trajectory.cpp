#include "trajectory.hpp"
#include "build_options.hpp"
#include "core.hpp"
#include "output.hpp"
#include <adios2/common/ADIOSTypes.h>
#include <adios2/cxx/Engine.h>
#include <adios2/cxx/IO.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

#include <algorithm>
#include <climits>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace bocp {
  namespace {
    constexpr std::uint32_t schema_version = 1;

    template <typename T>
    T attribute(adios2::IO& io, const std::string& name) {
      const auto attr = io.InquireAttribute<T>(name);
      if (!attr || !attr.IsValue()) { throw std::runtime_error("Missing or invalid BOCP trajectory attribute " + name); }
      return attr.Data().at(0);
    }

    template <typename T>
    std::vector<T> scalar_series(adios2::IO& io, adios2::Engine& engine, const std::string& name) {
      auto variable = io.InquireVariable<T>(name);
      if (!variable || variable.ShapeID() != adios2::ShapeID::GlobalValue || variable.Steps() != engine.Steps()) {
        throw std::runtime_error("Missing or invalid trajectory scalar " + name);
      }
      variable.SetStepSelection({0, engine.Steps()});
      std::vector<T> series(engine.Steps());
      engine.Get(variable, series.data(), adios2::Mode::Sync);
      return series;
    }
  }    // namespace

  void check_trajectory_output(const std::string& path, const bool overwrite) {
    namespace fs = std::filesystem;
    Output::check_path(path, overwrite);
    if ((fs::exists(path) || fs::is_symlink(path)) && !fs::is_regular_file(fs::path(path) / "md.idx")) {
      throw std::invalid_argument("Expected an existing BP dataset to overwrite at " + path);
    }
  }

  TrajectoryWriter::TrajectoryWriter(const std::string& path, const std::size_t particles, const double radius, const double dt, const bool overwrite,
                                     const bool async) : io_(adios_.DeclareIO("trajectory")), particles_(particles) {
    io_.SetEngine("BP5");
    if (async) { io_.SetParameter("AsyncWrite", "true"); }
    io_.DefineAttribute("bocp_trajectory_version", schema_version);
    io_.DefineAttribute<std::string>("units", "m=q=r_s=1; time=tau_0");
    io_.DefineAttribute("particles", static_cast<std::uint64_t>(particles));
    io_.DefineAttribute("radius", radius);
    io_.DefineAttribute("dt", dt);
    io_.DefineVariable<std::uint64_t>("step");
    io_.DefineVariable<std::uint64_t>("phase_step");
    io_.DefineVariable<std::uint8_t>("phase");
    io_.DefineVariable<double>("time");
    io_.DefineVariable<double>("cumulative_wall_impulse");
    for (const auto* name : {"position", "velocity", "force"}) {
      io_.DefineVariable<double>(name, {3, particles}, {0, 0}, {3, particles}, adios2::ConstantDims);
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

  TrajectoryReader::TrajectoryReader(const std::string& path) : io_(adios_.DeclareIO("trajectory")) {
    io_.SetEngine("BP5");
    engine_ = io_.Open(path, adios2::Mode::ReadRandomAccess);
    if (attribute<std::uint32_t>(io_, "bocp_trajectory_version") != schema_version) {
      throw std::runtime_error("Unsupported BOCP trajectory version");
    }
    const auto particles = attribute<std::uint64_t>(io_, "particles");
    radius_              = attribute<double>(io_, "radius");
    if (particles == 0 || particles > INT_MAX / 3 || !finite_binary64(radius_) || !(radius_ > 0) || (engine_.Steps() == 0U)
        || std::abs(radius_ - std::cbrt(static_cast<double>(particles))) > 16 * std::numeric_limits<double>::epsilon() * radius_) {
      throw std::runtime_error("Invalid BOCP trajectory dimensions or empty trajectory");
    }
    particles_ = particles;
    steps_     = scalar_series<std::uint64_t>(io_, engine_, "step");
    phases_    = scalar_series<std::uint8_t>(io_, engine_, "phase");
    if (std::ranges::adjacent_find(steps_, std::greater_equal<>()) != steps_.end() || std::ranges::any_of(phases_, [](const auto phase) {
          return phase > 1;
        })) {
      throw std::runtime_error("Invalid steps or phase codes in BOCP trajectory");
    }
  }

  void TrajectoryReader::read(const std::size_t frame, Vectors& positions, Vectors* velocities, Vectors* forces) {
    const auto get = [&](const std::string& name, Vectors& target) {
      auto variable = io_.InquireVariable<double>(name);
      if (target.size() != particles_ || !variable || variable.Steps() != steps_.size() || variable.Shape(frame) != adios2::Dims{3, particles_}) {
        throw std::runtime_error("Invalid trajectory array " + name + " (expected float64[3,particles] on every frame)");
      }
      variable.SetStepSelection({frame, 1});
      variable.SetSelection({{0, 0}, {3, particles_}});
      engine_.Get(variable, target.x());
    };
    get("position", positions);
    if (velocities != nullptr) { get("velocity", *velocities); }
    if (forces != nullptr) { get("force", *forces); }
    engine_.PerformGets();
    for (const auto* field : {&positions, velocities, forces}) {
      if ((field != nullptr) && !std::ranges::all_of(field->data(), finite_binary64)) { throw std::runtime_error("Nonfinite data in trajectory"); }
    }
  }
}    // namespace bocp
