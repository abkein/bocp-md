#include "build_options.hpp"
#include "config.hpp"
#include "core.hpp"
#include "dynamics.hpp"
#include "force.hpp"
#include "mpi.hpp"
#include "output.hpp"
#include "sample.hpp"
#include "schema.hpp"
#include "trajectory_writer.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>

namespace {
  using bocp::Output;

  void save_metadata(const bocp::Config& c, const nlohmann::json& record, const bool first) {
    namespace fs    = std::filesystem;
    const auto text = record.dump(2) + '\n';
    if (first && !c.in_place) {
      Output file(c.metadata_output, c.overwrite);
      file.write(text);
      file.close();
      return;
    }
    const auto target    = fs::canonical(c.metadata_output);
    const auto temporary = target.string() + ".new." + std::to_string(getpid());
    Output file(temporary, false);
    try {
      file.write(text);
      file.close();
      fs::permissions(temporary, fs::status(target).permissions());
      fs::rename(temporary, target);
    } catch (...) {
      std::error_code ignored;
      fs::remove(temporary, ignored);
      throw;
    }
  }

  nlohmann::json metadata(const bocp::Config& c, const std::size_t requested_particles, const std::size_t bcc_iterations, const int ranks,
                          const int threads, const std::size_t scratch_bytes) {
    auto out = bocp::parameters(c);
    out.update({
        {"driver_run", true},
        {"bocp_version", "0.2.4"},
        {"units", "m=q=r_s=1; energy_per_ion; time=tau_0"},
        {"model", "direct_coulomb+uniform_background; wall=collision_resolved_specular"},
        {"initialization_rng", "mt19937_64; thermostat_rng=philox4x32-10+box_muller"},
        {"fast_math", bocp::fast_math},
        {"requested_particles", requested_particles},
        {"bcc_lattice_spacing", bocp::bcc_lattice_spacing()},
        {"bcc_iterations", bcc_iterations},
        {"radius", std::cbrt(static_cast<double>(c.particles))},
        {"mpi_ranks", ranks},
        {"omp_threads_per_rank", threads},
        {"force_tile_size", bocp::ForceCalculator::tile_size},
        {"scratch_bytes_per_rank", scratch_bytes},
        {"particle_state_bytes_per_rank", 9 * c.particles * sizeof(double)},
        {"system_pressure_definition", "p0 plus signed wall-on-ion impulse virial / (3 V sample_duration); wall term zero at phase start"},
    });
    return out;
  }

  bocp::Attributes attributes(const nlohmann::json& record) {
    bocp::Attributes result;
    for (const auto& [name, value] : record.items()) {
      if (name == "trajectory_schema") {
        result.emplace(name, bocp::trajectory_schema);
      } else if (value.is_boolean()) {
        result.emplace(name, static_cast<std::uint8_t>(value.get<bool>()));
      } else if (value.is_number_integer()) {
        result.emplace(name, value.get<std::uint64_t>());
      } else if (value.is_number_float()) {
        result.emplace(name, value.get<double>());
      } else {
        result.emplace(name, value.get<std::string>());
      }
    }
    return result;
  }

  struct Start {
    std::chrono::system_clock::time_point wall   = std::chrono::system_clock::now();
    std::chrono::steady_clock::time_point steady = std::chrono::steady_clock::now();
    [[nodiscard]] double seconds() const noexcept(true) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - steady).count(); }
    [[nodiscard]] std::string timestamp() const {
      using namespace std::chrono;
      auto t = system_clock::to_time_t(floor<std::chrono::seconds>(wall));
      std::tm utc{};
      if (gmtime_r(&t, &utc) == nullptr) { throw std::runtime_error("Cannot determine UTC start"); }
      std::ostringstream out;
      out << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S") << '.' << std::setfill('0') << std::setw(6)
          << duration_cast<microseconds>(wall - floor<std::chrono::seconds>(wall)).count() << 'Z';
      return out.str();
    }
  };

  int run(const int argc, char** argv, const int rank, const int ranks, const Start& started) {
    auto config = bocp::parse_config(argc, argv, rank);
    if (config.help) { return 0; }
    omp_set_dynamic(0);
    if (config.threads != 0) { omp_set_num_threads(config.threads); }
    const int threads = omp_get_max_threads();
    int min_threads = 0, max_threads = 0;
    bocp::mpi_check(MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce(thread count)");
    bocp::mpi_check(MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce(thread count)");
    if (min_threads != max_threads) { throw std::runtime_error("Use the same OpenMP thread count on every rank"); }
    // Open output before allocating large state or starting expensive work.
    nlohmann::json run_metadata;
    std::unique_ptr<Output> output;
    std::unique_ptr<bocp::TrajectoryWriter> trajectory;
    if (rank == 0) {
      // Check all existing paths before opening any output.
      Output::check_path(config.output, config.overwrite);
      Output::check_path(config.metadata_output, config.overwrite || config.in_place);
      if (config.dump_every != 0U) { bocp::check_trajectory_output(config.dump_output, config.overwrite); }
      output = std::make_unique<Output>(config.output, config.overwrite);
      if (config.id.empty()) {
        config.id = std::to_string(std::chrono::duration_cast<std::chrono::seconds>(started.wall.time_since_epoch()).count());
      }
      run_metadata = bocp::parameters(config);
      run_metadata.update({{"driver_run", true}, {"trajectory_schema", bocp::trajectory_schema}, {"start", started.timestamp()}});
      save_metadata(config, run_metadata, true);
    }
    bocp::mpi_check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(start)");
    const double start = MPI_Wtime();
    bocp::State state(config.particles);
    const auto requested_particles = config.particles;
    const double requested_radius  = std::cbrt(static_cast<double>(requested_particles));
    const double temperature       = 1.0 / config.gamma;
    std::array<std::uint64_t, 2> initialization{};
    if (rank == 0) {
      const auto report = bocp::initialize(state, requested_radius, temperature, config.seed, config.initialization);
      initialization    = {state.position.size(), report.bcc_iterations};
    }
    bocp::mpi_check(MPI_Bcast(initialization.data(), 2, MPI_UINT64_T, 0, MPI_COMM_WORLD), "MPI_Bcast(initialization count)");
    config.particles = initialization[0];
    if (rank != 0 && state.position.size() != config.particles) { state = bocp::State(config.particles); }
    const double radius = std::cbrt(static_cast<double>(config.particles));
    bocp::mpi_check(MPI_Bcast(state.position.data().data(), static_cast<int>(3 * config.particles), MPI_DOUBLE, 0, MPI_COMM_WORLD),
                    "MPI_Bcast(positions)");
    bocp::mpi_check(MPI_Bcast(state.velocity.data().data(), static_cast<int>(3 * config.particles), MPI_DOUBLE, 0, MPI_COMM_WORLD),
                    "MPI_Bcast(velocities)");
    bocp::ForceCalculator forces(config.particles, MPI_COMM_WORLD, threads);
    if (rank == 0) {
      run_metadata.update(metadata(config, requested_particles, initialization[1], ranks, threads, forces.scratch_bytes()));
      if (config.dump_every != 0U) {
        trajectory = std::make_unique<bocp::TrajectoryWriter>(config.dump_output, attributes(run_metadata), config.overwrite, config.dump_async);
      }
      save_metadata(config, run_metadata, false);
      if (config.initialization.method == bocp::Initialization::bcc) {
        std::cerr << "BCC initialization: requested " << requested_particles << ", actual " << config.particles << " ions after " << initialization[1]
                  << " spherical cuts\n";
      }
      std::cerr << "BOCP: " << config.particles << " ions, " << ranks << " ranks x " << threads << " threads; force scratch "
                << static_cast<double>(forces.scratch_bytes()) / (1024.0 * 1024.0) << " MiB/rank\n";
    }
    double pair_energy = forces.evaluate(state, true);
    if constexpr (!bocp::fast_math) {
      if (!bocp::finite_state(state)) { throw std::runtime_error("Nonfinite initial state"); }
    }

    if (config.benchmark) {
      if (rank == 0) { output->write("evaluation,seconds,distinct_pairs,pairs_per_second\n"); }
      const double pairs = 0.5 * static_cast<double>(config.particles) * static_cast<double>(config.particles - 1);
      for (int i = 0; i < config.benchmark_repeats; ++i) {
        bocp::mpi_check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(benchmark)");
        forces.evaluate(state, false);
        const double local = forces.last_seconds();
        double seconds     = 0.0;
        bocp::mpi_check(MPI_Reduce(&local, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD), "MPI_Reduce(benchmark time)");
        if (rank == 0) {
          std::ostringstream row;
          row << std::setprecision(17) << i + 1 << ',' << seconds << ',' << pairs << ',' << (seconds > 0.0 ? pairs / seconds : 0.0) << '\n';
          output->write(row.str());
          std::cerr << "Force evaluation " << i + 1 << ": " << seconds << " s, " << pairs / seconds << " distinct pairs/s\n";
        }
      }
    } else {
      if (rank == 0) { output->write(bocp::sample_columns() + ",elapsed_seconds\n"); }
      const auto sample_now = [&](const char* phase, const std::uint64_t step, const std::uint64_t phase_step, const double wall_virial) {
        if (rank == 0) {
          const double elapsed = MPI_Wtime() - start;
          const auto values    = bocp::observe(state, pair_energy, wall_virial).values();
          output->write(bocp::sample_row(phase, step, phase_step, static_cast<double>(step) * config.dt, values, elapsed));
        }
      };
      const auto mark = [&](const char* name, const double seconds) {
        run_metadata[name] = seconds;
        if (trajectory) { trajectory->mark(name, seconds); }
      };
      bocp::Sum cumulative_impulse;
      std::uint64_t step = 0;
      for (int phase = 0; phase < 2; ++phase) {
        const bool equilibrating = phase == 0;
        const auto length        = equilibrating ? config.equil_steps : config.steps;
        if (equilibrating && length == 0) { continue; }
        if (rank == 0) {
          const double seconds = started.seconds();
          if (equilibrating || config.equil_steps == 0) { mark("equilibration_start", seconds); }
          if (!equilibrating) { mark("production_start", seconds); }
          save_metadata(config, run_metadata, false);
        }
        const char* name      = equilibrating ? "equilibration" : "production";
        const bool dump_phase = trajectory && (!equilibrating || config.dump_equilibration);
        const auto dump       = [&](const std::uint64_t phase_step) {
          trajectory->write(state, step, phase_step, !equilibrating, static_cast<double>(step) * config.dt, cumulative_impulse.value());
        };
        if (dump_phase) { dump(0); }
        sample_now(name, step, 0, 0.0);
        bocp::Sum wall_impulse;
        std::uint64_t previous_sample = 0;
        for (std::uint64_t local_step = 1; local_step <= length; ++local_step) {
          if (equilibrating) { bocp::thermostat(state, temperature, config.friction, config.dt / 2.0, config.seed, 2 * (local_step - 1)); }
          bocp::kick(state, config.dt / 2.0);
          const double impulse = bocp::drift(state, radius, config.dt);
          wall_impulse.add(impulse);
          if (trajectory) { cumulative_impulse.add(impulse); }
          const bool sampled = local_step % config.sample_every == 0 || local_step == length;
          pair_energy        = forces.evaluate(state, sampled);
          bocp::kick(state, config.dt / 2.0);
          if (equilibrating) { bocp::thermostat(state, temperature, config.friction, config.dt / 2.0, config.seed, 2 * (local_step - 1) + 1); }
          if constexpr (!bocp::fast_math) {
            if (!bocp::finite_state(state)) { throw std::runtime_error("Nonfinite integrated state; reduce timestep"); }
          }
          ++step;
          if (rank == 0 && !equilibrating && local_step == length) { mark("production_end", started.seconds()); }
          // The next phase writes the shared boundary as production step zero.
          if (dump_phase && (local_step == length ? !equilibrating : local_step % config.dump_every == 0)) { dump(local_step); }
          if (sampled) {
            const double duration = static_cast<double>(local_step - previous_sample) * config.dt;
            // The wall transfers inward momentum to the ions at radius R.
            sample_now(name, step, local_step, -radius * wall_impulse.value() / duration);
            wall_impulse    = {};
            previous_sample = local_step;
          }
        }
        if (rank == 0) { std::cerr << "Completed " << name << ": " << length << " steps\n"; }
      }
    }
    bocp::mpi_check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(finish)");
    if (rank == 0) {
      output->close();
      if (trajectory) { trajectory->close(); }
      run_metadata["elapsed_seconds"] = MPI_Wtime() - start;
      save_metadata(config, run_metadata, false);
      std::cerr << "Output: " << config.output << '\n';
      std::cerr << "Metadata output: " << config.metadata_output << '\n';
      if (trajectory) { std::cerr << "Trajectory: " << config.dump_output << '\n'; }
    }
    return 0;
  }
}    // namespace

int main(int argc, char** argv) {
  const Start started;
  return bocp::mpi_main(argc, argv, "bocp", [&](const int count, char** args, const int rank, const int ranks) {
    return run(count, args, rank, ranks, started);
  });
}
