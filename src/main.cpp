#include "build_options.hpp"
#include "config.hpp"
#include "core.hpp"
#include "force.hpp"
#include "pressure.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <omp.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace {
  std::string safe_strerror(const int errnum) {
    return std::generic_category().message(errnum);
  }

  class Output {
   public:
    static void check_path(const std::string& filename, const bool overwrite) {
      if (!overwrite && std::filesystem::exists(filename)) {
        throw std::runtime_error("Cannot create " + filename + ": file already exists (use --overwrite)");
      }
    }
    Output(std::string filename, const bool overwrite) : path(std::move(filename)) {
      check_path(path, overwrite);
      file.open(path, std::ios::out | std::ios::trunc);
      if (!file) { throw std::runtime_error("Cannot create " + path + ": " + safe_strerror(errno)); }
    }
    ~Output()                        = default;
    Output(const Output&)            = delete;
    Output(Output&&)                 = delete;
    Output& operator=(const Output&) = delete;
    Output& operator=(Output&&)      = delete;
    void write(const std::string& text) {
      file << text;
      file.flush();
      if (!file) { throw std::runtime_error("Failed to write " + path + ": " + safe_strerror(errno)); }
    }
    void close() {
      file.close();
      if (!file) { throw std::runtime_error("Failed to close " + path + ": " + safe_strerror(errno)); }
    }

   private:
    std::ofstream file;
    std::string path;
  };

  std::string metadata(const bocp::Config& c, const std::size_t requested_particles, const std::size_t bcc_iterations, const int ranks,
                       const int threads, const std::size_t scratch_bytes, const std::span<const bocp::PressureSphere> spheres) {
    std::ostringstream out;
    out << std::setprecision(17) << "# bocp_version=0.1.0\n# units=m=q=r_s=1; energy_per_ion; time=tau_0\n"
        << "# model=direct_coulomb+uniform_background; wall=collision_resolved_specular\n"
        << "# initialization_rng=mt19937_64; thermostat_rng=philox4x32-10+box_muller\n"
        << "# fast_math=" << bocp::fast_math << "\n# check_mpi_hot=" << bocp::check_mpi_hot << '\n'
        << "# initialization=" << (c.initialization.method == bocp::Initialization::bcc ? "bcc" : "uniform")
        << "\n# requested_particles=" << requested_particles << "\n# min_distance=" << c.initialization.min_distance
        << "\n# max_tries=" << c.initialization.max_tries << "\n# bcc_dx=" << c.initialization.bcc_offset.x
        << "\n# bcc_dy=" << c.initialization.bcc_offset.y << "\n# bcc_dz=" << c.initialization.bcc_offset.z
        << "\n# bcc_lattice_spacing=" << bocp::bcc_lattice_spacing() << "\n# bcc_iterations=" << bcc_iterations << '\n'
        << "# particles=" << c.particles << "\n# radius=" << std::cbrt(static_cast<double>(c.particles)) << "\n# gamma_target=" << c.gamma
        << "\n# dt=" << c.dt << "\n# friction=" << c.friction << "\n# equil_steps=" << c.equil_steps << "\n# production_steps=" << c.steps
        << "\n# seed=" << c.seed << "\n# sample_every=" << c.sample_every << "\n# mpi_ranks=" << ranks << "\n# omp_threads_per_rank=" << threads
        << "\n# force_tile_size=" << bocp::ForceCalculator::tile_size << "\n# scratch_bytes_per_rank=" << scratch_bytes
        << "\n# particle_state_bytes_per_rank=" << 9 * c.particles * sizeof(double) << "\n# benchmark=" << (c.benchmark ? "true" : "false") << '\n';
    out << "# pressure_spheres=" << spheres.size() << "\n# pressure_radii_over_R=";
    for (std::size_t s = 0; s < spheres.size(); ++s) {
      if (s > 0) { out << ','; }
      out << spheres[s].radius_fraction;
    }
    out << "\n# pressure_output=" << c.pressure_output << "\n# pressure_phase=production"
        << "\n# pressure_units=epsilon/r_s^3; kinetic=local; pairs=both_inside; boundary=inclusive\n";
    return out.str();
  }

  void sample(Output& output, const bocp::State& state, const double pair_energy, const char* phase, const std::uint64_t step,
              const std::uint64_t phase_step, const double dt, const double elapsed, const double force_seconds) {
    const auto o = bocp::observe(state, pair_energy);
    if constexpr (!bocp::fast_math) {
      for (double const value : {o.temperature, o.kinetic, o.pair, o.background, o.background_self, o.electrostatic, o.total}) {
        if (!bocp::finite_or_unchecked(value)) { throw std::runtime_error("Nonfinite observable"); }
      }
    }
    std::ostringstream row;
    row << std::setprecision(17) << phase << ',' << step << ',' << phase_step << ',' << static_cast<double>(step) * dt << ',' << o.temperature << ','
        << o.kinetic << ',' << o.pair << ',' << o.background << ',' << o.background_self << ',' << o.electrostatic << ',' << o.total << ',' << elapsed
        << ',' << force_seconds << '\n';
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
    std::unique_ptr<Output> output, pressure_output;
    if (rank == 0) {
      // Check both existing paths before opening either one.
      Output::check_path(config.output, config.overwrite);
      if (config.pressure_spheres > 0) { Output::check_path(config.pressure_output, config.overwrite); }
      output = std::make_unique<Output>(config.output, config.overwrite);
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
    bocp::ForceCalculator forces(config.particles, MPI_COMM_WORLD, threads, config.pressure_spheres);
    if (rank == 0) {
      output->write(metadata(config, requested_particles, initialization[1], ranks, threads, forces.scratch_bytes(), forces.pressure_spheres()));
      if (config.initialization.method == bocp::Initialization::bcc) {
        std::cerr << "BCC initialization: requested " << requested_particles << ", actual " << config.particles << " ions after " << initialization[1]
                  << " spherical cuts\n";
      }
      std::cerr << "BOCP: " << config.particles << " ions, " << ranks << " ranks x " << threads << " threads; force scratch "
                << static_cast<double>(forces.scratch_bytes()) / (1024.0 * 1024.0) << " MiB/rank\n";
    }
    double pair_energy = forces.evaluate(state, true, config.equil_steps == 0);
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
                      "total_per_ion,elapsed_seconds,force_seconds\n");
      }
      const auto sample_now = [&](const char* phase, const std::uint64_t step, const std::uint64_t phase_step) {
        if (rank == 0) {
          sample(*output, state, pair_energy, phase, step, phase_step, config.dt, MPI_Wtime() - start, forces.last_seconds());
          if (pressure_output) {
            const auto pressures = bocp::sphere_pressures(state, forces.pressure_spheres(), forces.pressure_pair_energies());
            std::ostringstream row;
            row << std::setprecision(17) << step;
            for (const double pressure : pressures) { row << ',' << pressure; }
            row << '\n';
            pressure_output->write(row.str());
          }
        }
      };
      std::uint64_t step = 0;
      for (int phase = 0; phase < 2; ++phase) {
        const bool equilibrating = phase == 0;
        const auto length        = equilibrating ? config.equil_steps : config.steps;
        if (equilibrating && length == 0) { continue; }
        const char* name = equilibrating ? "equilibration" : "production";
        if (!equilibrating && config.pressure_spheres > 0) {
          if (rank == 0) {
            pressure_output = std::make_unique<Output>(config.pressure_output, config.overwrite);
            std::ostringstream header;
            header << "step";
            for (std::size_t s = 0; s < config.pressure_spheres; ++s) { header << ",p" << s; }
            header << '\n';
            pressure_output->write(header.str());
          }
          // No pressure sums were collected during equilibration. Refresh them
          // now for the initial production sample, without advancing the state.
          if (config.equil_steps > 0) { pair_energy = forces.evaluate(state, true); }
        }
        sample_now(name, step, 0);
        for (std::uint64_t local_step = 1; local_step <= length; ++local_step) {
          if (equilibrating) { bocp::thermostat(state, temperature, config.friction, config.dt / 2.0, config.seed, 2 * (local_step - 1)); }
          bocp::kick(state, config.dt / 2.0);
          bocp::drift(state, radius, config.dt);
          const bool sampled = local_step % config.sample_every == 0 || local_step == length;
          pair_energy        = forces.evaluate(state, sampled, !equilibrating);
          bocp::kick(state, config.dt / 2.0);
          if (equilibrating) { bocp::thermostat(state, temperature, config.friction, config.dt / 2.0, config.seed, 2 * (local_step - 1) + 1); }
          if constexpr (!bocp::fast_math) {
            if (!bocp::finite_state(state)) { throw std::runtime_error("Nonfinite integrated state; reduce timestep"); }
          }
          ++step;
          if (sampled) { sample_now(name, step, local_step); }
        }
        if (rank == 0) { std::cerr << "Completed " << name << ": " << length << " steps\n"; }
      }
    }
    bocp::mpi_check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(finish)");
    if (rank == 0) {
      std::ostringstream footer;
      footer << std::setprecision(17) << "# elapsed_seconds=" << MPI_Wtime() - start << '\n';
      output->write(footer.str());
      output->close();
      if (pressure_output) { pressure_output->close(); }
      std::cerr << "Output: " << config.output << '\n';
      if (pressure_output) { std::cerr << "Pressure output: " << config.pressure_output << '\n'; }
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
