#include "core.hpp"
#include "dynamics.hpp"
#include "force.hpp"
#include "trajectory_writer.hpp"

#include <adios2/common/ADIOSTypes.h>
#include <adios2/cxx/ADIOS.h>
#include <adios2/cxx/Engine.h>
#include <adios2/cxx/IO.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
  void check(const bool valid, const char* message) {
    if (!valid) { throw std::runtime_error(message); }
  }
  void close(const double a, const double b) {
    check(std::abs(a - b) <= 5e-11 * std::max(1.0, std::abs(b)), "Trajectory data disagree with integrated state");
  }

  // Distances are exact multiples of 1/2. Frame zero ties two references and
  // has a neighbor beyond R. In frame one a different ion reaches the origin.
  void write_fixture(const std::string& path) {
    bocp::State state(8);
    const std::array<double, 8> x{0.5, -0.5, -2, 1.5, -1.5, 1, -1, 2};
    for (std::size_t i = 0; i < x.size(); ++i) { state.position.set(i, {.x = x[i]}); }
    for (std::size_t i = 0; i < x.size(); ++i) { state.velocity.set(i, {.y = static_cast<double>(i)}); }
    bocp::ForceCalculator forces(8, MPI_COMM_SELF, 1);
    forces.evaluate(state, false);
    bocp::TrajectoryWriter writer(path,
                                  {{"bocp_trajectory_version", std::uint32_t{1}},
                                   {"units", "m=q=r_s=1; time=tau_0"},
                                   {"particles", std::uint64_t{8}},
                                   {"radius", 2.0},
                                   {"dt", 0.1}},
                                  true);
    writer.write(state, 0, 0, true, 0, 0);
    state.position.set(7, {});
    forces.evaluate(state, false);
    writer.write(state, 1, 1, true, 0.1, 0);
    writer.close();
  }

  template <class T>
  nlohmann::json read_field(adios2::IO& io, adios2::Engine& reader, const std::string& name) {
    auto field = io.InquireVariable<T>(name);
    if (field.ShapeID() == adios2::ShapeID::GlobalValue) {
      T value{};
      reader.Get(field, value, adios2::Mode::Sync);
      return value;
    }
    check(field.Shape().size() == 1, "Expected a one-dimensional analysis array");
    std::vector<T> values;
    reader.Get(field, values, adios2::Mode::Sync);
    return values;
  }

  void read_analysis(const std::string& path) {
    adios2::ADIOS adios;
    auto io     = adios.DeclareIO("analysis-readback");
    auto reader = io.Open(path, adios2::Mode::Read);
    while (reader.BeginStep() == adios2::StepStatus::OK) {
      nlohmann::json row;
      for (const auto& [name, info] : io.AvailableVariables()) {
        const auto& type = info.at("Type");
        if (type == "double") {
          row[name] = read_field<double>(io, reader, name);
        } else if (type == "uint64_t") {
          row[name] = read_field<std::uint64_t>(io, reader, name);
        } else if (type == "uint8_t") {
          row[name] = read_field<std::uint8_t>(io, reader, name);
        } else {
          throw std::runtime_error("Unexpected analysis field type " + type);
        }
      }
      reader.EndStep();
      std::cout << row.dump() << '\n';
    }
    reader.Close();
  }

  // Read the driver output independently of its reader, including all three
  // SoA components, and compare each frame to an in-memory integration.
  void verify_run(const std::string& path) {
    constexpr std::size_t n = 8;
    constexpr double dt = 0.125, temperature = 10, friction = 0.09;
    constexpr std::uint64_t equil = 5, production = 7, seed = 13;
    bocp::State state(n);
    bocp::initialize(state, 2, temperature, seed);
    bocp::ForceCalculator forces(n, MPI_COMM_SELF, 1);
    forces.evaluate(state, false);
    adios2::ADIOS adios;
    auto io     = adios.DeclareIO("verify");
    auto reader = io.Open(path, adios2::Mode::Read);
    bocp::Sum impulse;
    std::cout << std::setprecision(17) << "step,p0,impulse\n";
    for (std::uint64_t step = 0; step <= equil + production; ++step) {
      if (step > 0) {
        if (step <= equil) { bocp::thermostat(state, temperature, friction, dt / 2, seed, 2 * (step - 1)); }
        bocp::kick(state, dt / 2);
        impulse.add(bocp::drift(state, 2, dt));
        forces.evaluate(state, false);
        bocp::kick(state, dt / 2);
        if (step <= equil) { bocp::thermostat(state, temperature, friction, dt / 2, seed, 2 * (step - 1) + 1); }
      }
      const auto phase_step = step < equil ? step : step - equil;
      if (phase_step % 2 != 0 && step != equil + production) { continue; }
      check(reader.BeginStep() == adios2::StepStatus::OK, "Missing saved frame");
      if (step == 0) {
        check(io.InquireAttribute<std::string>("units") && io.InquireAttribute<std::uint64_t>("particles").Data().at(0) == n,
              "Missing trajectory metadata");
        check(io.InquireAttribute<std::uint32_t>("trajectory_schema").Data().at(0) == 1, "Bad trajectory schema");
        check(io.InquireAttribute<std::uint64_t>("seed").Data().at(0) == seed, "Wrong seed");
        check(!io.InquireAttribute<std::string>("id").Data().at(0).empty(), "Missing run ID");
        close(io.InquireAttribute<double>("dt").Data().at(0), dt);
        close(io.InquireAttribute<double>("radius").Data().at(0), 2);
      }
      std::uint64_t saved_step{}, saved_phase_step{};
      std::uint8_t phase{};
      double time{}, wall{};
      reader.Get("step", saved_step, adios2::Mode::Sync);
      reader.Get("phase_step", saved_phase_step, adios2::Mode::Sync);
      reader.Get("phase", phase, adios2::Mode::Sync);
      reader.Get("time", time, adios2::Mode::Sync);
      reader.Get("cumulative_wall_impulse", wall, adios2::Mode::Sync);
      check(saved_step == step && saved_phase_step == phase_step && phase == static_cast<unsigned>(step >= equil), "Wrong frame phase or step");
      close(time, static_cast<double>(step) * dt);
      close(wall, impulse.value());
      const auto compare = [&](const char* name, const bocp::Vectors& expected) {
        auto variable = io.InquireVariable<double>(name);
        check(variable && variable.Shape() == adios2::Dims{3, n}, "Invalid array shape");
        std::vector<double> field;
        reader.Get(variable, field, adios2::Mode::Sync);
        check(field.size() == expected.data().size(), "Invalid array length");
        for (std::size_t k = 0; k < field.size(); ++k) { close(field[k], expected.data()[k]); }
      };
      compare("position", state.position);
      compare("velocity", state.velocity);
      compare("force", state.force);
      if (step == equil + production) {
        const double eq    = io.InquireAttribute<double>("equilibration_start").Data().at(0);
        const double begin = io.InquireAttribute<double>("production_start").Data().at(0);
        const double end   = io.InquireAttribute<double>("production_end").Data().at(0);
        check(eq >= 0 && eq <= begin && begin <= end, "Invalid run timing");
      }
      reader.EndStep();
      bocp::Sum virial;
      for (std::size_t i = 0; i < n; ++i) {
        const auto v = state.velocity.get(i);
        virial.add(bocp::dot(v, v) + bocp::dot(state.position.get(i), state.force.get(i)));
      }
      std::cout << step << ',' << virial.value() / (4 * std::numbers::pi * n) << ',' << wall << '\n';
    }
    check(impulse.value() > 0 && reader.BeginStep() == adios2::StepStatus::EndOfStream, "Missing impulses or duplicate frames");
    reader.Close();
  }
}    // namespace

int main(int argc, char** argv) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  try {
    check(argc == 3, "Expected fixture or verify and a trajectory path");
    if (std::string_view(argv[1]) == "fixture") {
      write_fixture(argv[2]);
    } else if (std::string_view(argv[1]) == "analysis") {
      read_analysis(argv[2]);
    } else {
      verify_run(argv[2]);
    }
    MPI_Finalize();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
