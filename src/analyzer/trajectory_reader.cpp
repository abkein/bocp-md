#include "trajectory_reader.hpp"
#include "build_options.hpp"
#include "core.hpp"
#include "schema.hpp"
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

  TrajectoryReader::TrajectoryReader(const std::string& path) : io_(adios_.DeclareIO("trajectory")) {
    io_.SetEngine("BP5");
    engine_        = io_.Open(path, adios2::Mode::ReadRandomAccess);
    bool versioned = false;
    for (const auto* name : {"trajectory_schema", "bocp_trajectory_version"}) {
      if (io_.AttributeType(name).empty()) { continue; }
      if (attribute<std::uint32_t>(io_, name) != trajectory_schema) { throw std::runtime_error("Unsupported BOCP trajectory schema"); }
      versioned = true;
    }
    if (!versioned) { throw std::runtime_error("Missing BOCP trajectory schema"); }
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

  Attributes TrajectoryReader::attributes() {
    Attributes result;
    for (const auto& [name, info] : io_.AvailableAttributes()) {
      const auto& type = info.at("Type");
      if (type == "uint64_t") {
        result.emplace(name, attribute<std::uint64_t>(io_, name));
      } else if (type == "uint32_t") {
        result.emplace(name, attribute<std::uint32_t>(io_, name));
      } else if (type == "uint8_t") {
        result.emplace(name, attribute<std::uint8_t>(io_, name));
      } else if (type == "double") {
        result.emplace(name, attribute<double>(io_, name));
      } else if (type == "string") {
        result.emplace(name, attribute<std::string>(io_, name));
      } else {
        throw std::runtime_error("Unsupported trajectory attribute type: " + name + " (" + type + ")");
      }
    }
    result.try_emplace("trajectory_schema", trajectory_schema);
    return result;
  }

  std::vector<FrameSample> TrajectoryReader::sample_intervals() {
    const auto dt = attribute<double>(io_, "dt");
    if (!finite_binary64(dt) || dt <= 0) { throw std::runtime_error("Invalid trajectory timestep"); }
    const auto phase_steps = scalar_series<std::uint64_t>(io_, engine_, "phase_step");
    const auto times       = scalar_series<double>(io_, engine_, "time");
    const auto impulses    = scalar_series<double>(io_, engine_, "cumulative_wall_impulse");
    std::vector<FrameSample> samples;
    samples.reserve(steps_.size());
    for (std::size_t i = 0; i < steps_.size(); ++i) {
      if (!finite_binary64(times[i]) || times[i] < 0 || !finite_binary64(impulses[i]) || impulses[i] < 0
          || (i != 0 && impulses[i] < impulses[i - 1])) {
        throw std::runtime_error("Invalid trajectory time or cumulative wall impulse");
      }
      double wall_virial = 0.0;
      if (i == 0 || phases_[i] != phases_[i - 1]) {
        if (phase_steps[i] != 0) { throw std::runtime_error("Missing trajectory phase start for wall impulse interval"); }
      } else {
        const auto stride = steps_[i] - steps_[i - 1];
        if (phase_steps[i] < stride || phase_steps[i] - stride != phase_steps[i - 1]) {
          throw std::runtime_error("Inconsistent trajectory phase steps");
        }
        const double duration = static_cast<double>(stride) * dt;
        wall_virial           = -radius_ * (impulses[i] - impulses[i - 1]) / duration;
        if (!finite_binary64(duration) || !finite_binary64(wall_virial)) { throw std::runtime_error("Invalid trajectory wall impulse interval"); }
      }
      samples.push_back({.phase_step = phase_steps[i], .time = times[i], .wall_virial = wall_virial});
    }
    return samples;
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
