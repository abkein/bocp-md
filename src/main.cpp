#include "build_options.hpp"
#include "config.hpp"
#include "core.hpp"
#include "force.hpp"
#include "mpi.hpp"
#include "output.hpp"
#include "trajectory.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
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

namespace {
  using bocp::Output;

  nlohmann::json metadata(const bocp::Config& c, const std::size_t requested_particles, const std::size_t bcc_iterations, const int ranks,
                          const int threads, const std::size_t scratch_bytes) {
    nlohmann::json out = {
        {"bocp_version", "0.2.2"},
        {"units", "m=q=r_s=1; energy_per_ion; time=tau_0"},
        {"model", "direct_coulomb+uniform_background; wall=collision_resolved_specular"},
        {"initialization_rng", "mt19937_64; thermostat_rng=philox4x32-10+box_muller"},
        {"fast_math", bocp::fast_math},
        {"initialization", c.initialization.method == bocp::Initialization::bcc ? "bcc" : "uniform"},
        {"requested_particles", requested_particles},
        {"min_distance", c.initialization.min_distance},
        {"max_tries", c.initialization.max_tries},
        {"bcc_dx", c.initialization.bcc_offset.x},
        {"bcc_dy", c.initialization.bcc_offset.y},
        {"bcc_dz", c.initialization.bcc_offset.z},
        {"bcc_lattice_spacing", bocp::bcc_lattice_spacing()},
        {"bcc_iterations", bcc_iterations},
        {"particles", c.particles},
        {"radius", std::cbrt(static_cast<double>(c.particles))},
        {"gamma_target", c.gamma},
        {"dt", c.dt},
        {"friction", c.friction},
        {"equil_steps", c.equil_steps},
        {"production_steps", c.steps},
        {"seed", c.seed},
        {"sample_every", c.sample_every},
        {"mpi_ranks", ranks},
        {"omp_threads_per_rank", threads},
        {"force_tile_size", bocp::ForceCalculator::tile_size},
        {"scratch_bytes_per_rank", scratch_bytes},
        {"particle_state_bytes_per_rank", 9 * c.particles * sizeof(double)},
        {"benchmark", c.benchmark},
        {"system_pressure_definition", "p0 plus signed wall-on-ion impulse virial / (3 V sample_duration); wall term zero at phase start"},
        {"dump_every", c.dump_every},
        {"dump_equilibration", c.dump_equilibration},
        {"dump_async", c.dump_async},
        {"dump_output", c.dump_output},
    };
    return out;
  }

  void sample(Output& output, const bocp::State& state, const double pair_energy, const char* phase, const std::uint64_t step,
              const std::uint64_t phase_step, const double dt, const double elapsed, const double wall_virial) {
    const auto o = bocp::observe(state, pair_energy, wall_virial);
    if constexpr (!bocp::fast_math) {
      for (double const value : {o.temperature, o.kinetic, o.pair, o.background, o.background_self, o.electrostatic, o.total, o.pressure}) {
        if (!bocp::finite_or_unchecked(value)) { throw std::runtime_error("Nonfinite observable"); }
      }
    }
    std::ostringstream row;
    row << std::setprecision(17) << phase << ',' << step << ',' << phase_step << ',' << static_cast<double>(step) * dt << ',' << o.temperature << ','
        << o.kinetic << ',' << o.pair << ',' << o.background << ',' << o.background_self << ',' << o.electrostatic << ',' << o.total << ','
        << o.pressure << ',' << elapsed << '\n';
    output.write(row.str());
  }

  int run(const int argc, char** argv, const int rank, const int ranks) {
    auto config = bocp::parse_config(argc, argv);
    if (config.help) {
      if (rank == 0) { std::cout << bocp::usage(); }
      return 0;
    }
    omp_set_dynamic(0);
    if (config.threads != 0) { omp_set_num_threads(config.threads); }
    const int threads = omp_get_max_threads();
    int min_threads = 0, max_threads = 0;
    bocp::mpi_check(MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce(thread count)");
    bocp::mpi_check(MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce(thread count)");
    if (min_threads != max_threads) { throw std::runtime_error("Use the same OpenMP thread count on every rank"); }
    // Open output before allocating large state or starting expensive work.
    std::unique_ptr<Output> output, metadata_output;
    std::unique_ptr<bocp::TrajectoryWriter> trajectory;
    if (rank == 0) {
      // Check all existing paths before opening any output.
      Output::check_path(config.output, config.overwrite);
      Output::check_path(config.metadata_output, config.overwrite);
      if (config.dump_every != 0U) { bocp::check_trajectory_output(config.dump_output, config.overwrite); }
      output          = std::make_unique<Output>(config.output, config.overwrite);
      metadata_output = std::make_unique<Output>(config.metadata_output, config.overwrite);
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
    nlohmann::json run_metadata;
    if (rank == 0) {
      run_metadata = metadata(config, requested_particles, initialization[1], ranks, threads, forces.scratch_bytes());
      if (config.dump_every != 0U) {
        trajectory =
            std::make_unique<bocp::TrajectoryWriter>(config.dump_output, config.particles, radius, config.dt, config.overwrite, config.dump_async);
      }
      metadata_output->write(run_metadata.dump(2) + '\n');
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
      if (rank == 0) {
        output->write("phase,step,phase_step,time,temperature,kinetic_per_ion,"
                      "pair_per_ion,background_per_ion,background_self_per_ion,electrostatic_per_ion,"
                      "total_per_ion,pressure,elapsed_seconds\n");
      }
      const auto sample_now = [&](const char* phase, const std::uint64_t step, const std::uint64_t phase_step, const double wall_virial) {
        if (rank == 0) { sample(*output, state, pair_energy, phase, step, phase_step, config.dt, MPI_Wtime() - start, wall_virial); }
      };
      bocp::Sum cumulative_impulse;
      std::uint64_t step = 0;
      for (int phase = 0; phase < 2; ++phase) {
        const bool equilibrating = phase == 0;
        const auto length        = equilibrating ? config.equil_steps : config.steps;
        if (equilibrating && length == 0) { continue; }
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
      metadata_output->replace(run_metadata.dump(2) + '\n');
      metadata_output->close();
      std::cerr << "Output: " << config.output << '\n';
      std::cerr << "Metadata output: " << config.metadata_output << '\n';
      if (trajectory) { std::cerr << "Trajectory: " << config.dump_output << '\n'; }
    }
    return 0;
  }
}    // namespace

int main(int argc, char** argv) {
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) { return 1; }
  int rank = 0, ranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
  try {
    if (provided < MPI_THREAD_FUNNELED) { throw std::runtime_error("MPI_THREAD_FUNNELED is required"); }
    const int result = run(argc, argv, rank, ranks);
    return MPI_Finalize() == MPI_SUCCESS ? result : 1;
  } catch (const std::exception& error) {
    std::cerr << "bocp rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
