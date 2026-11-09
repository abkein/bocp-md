#include "bocp/config.hpp"
#include "bocp/core.hpp"
#include "bocp/force.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
// C11 exclusive creation avoids the check-then-truncate race of exists()+ofstream.
class Output {
  public:
    explicit Output(const bocp::Config &config) {
        file_ = std::fopen(config.output.c_str(), config.overwrite ? "w" : "wx");
        if (!file_)
            throw std::runtime_error("Cannot create " + config.output + ": " +
                                     std::strerror(errno));
    }
    ~Output() {
        if (file_)
            std::fclose(file_);
    }
    Output(const Output &) = delete;
    Output &operator=(const Output &) = delete;
    void write(const std::string &text) {
        if (std::fwrite(text.data(), 1, text.size(), file_) != text.size() ||
            std::fflush(file_) != 0)
            throw std::runtime_error("Failed to write simulation output");
    }
    void close() {
        auto *file = file_;
        file_ = nullptr;
        if (std::fclose(file) != 0)
            throw std::runtime_error("Failed to close simulation output");
    }

  private:
    std::FILE *file_{};
};

std::string metadata(const bocp::Config &c, int ranks, int threads, std::size_t scratch_bytes) {
    std::ostringstream out;
    out << std::setprecision(17)
        << "# bocp_version=0.1.0\n# units=m=q=r_s=1; energy_per_ion; time=tau_0\n"
        << "# model=direct_coulomb+uniform_background; wall=collision_resolved_specular\n"
        << "# initialization_rng=mt19937_64; thermostat_rng=philox4x32-10+box_muller\n"
        << "# particles=" << c.particles
        << "\n# radius=" << std::cbrt(static_cast<double>(c.particles))
        << "\n# gamma_target=" << c.gamma << "\n# dt=" << c.dt << "\n# friction=" << c.friction
        << "\n# equil_steps=" << c.equil_steps << "\n# production_steps=" << c.steps
        << "\n# seed=" << c.seed << "\n# sample_every=" << c.sample_every
        << "\n# mpi_ranks=" << ranks << "\n# omp_threads_per_rank=" << threads
        << "\n# force_tile_size=" << bocp::ForceCalculator::tile_size
        << "\n# scratch_bytes_per_rank=" << scratch_bytes
        << "\n# particle_state_bytes_per_rank=" << 9 * c.particles * sizeof(double)
        << "\n# benchmark=" << (c.benchmark ? "true" : "false") << '\n';
    return out.str();
}

void sample(Output &output, const bocp::State &state, double pair_energy, const char *phase,
            std::uint64_t step, std::uint64_t phase_step, double dt, double elapsed,
            double force_seconds) {
    const auto o = bocp::observe(state, pair_energy);
    for (double value : {o.temperature, o.kinetic, o.pair, o.background, o.background_self,
                         o.electrostatic, o.total})
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite observable");
    std::ostringstream row;
    row << std::setprecision(17) << phase << ',' << step << ',' << phase_step << ','
        << static_cast<double>(step) * dt << ',' << o.temperature << ',' << o.kinetic << ','
        << o.pair << ',' << o.background << ',' << o.background_self << ',' << o.electrostatic
        << ',' << o.total << ',' << elapsed << ',' << force_seconds << '\n';
    output.write(row.str());
}

int run(int argc, char **argv, int rank, int ranks) {
    auto config = bocp::parse_config(argc, argv);
    if (config.help) {
        if (rank == 0)
            std::cout << bocp::usage();
        return 0;
    }
    omp_set_dynamic(0);
    if (config.threads != 0)
        omp_set_num_threads(config.threads);
    const int threads = omp_get_max_threads();
    int min_threads = 0, max_threads = 0;
    bocp::mpi_check(MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD),
                    "MPI_Allreduce(thread count)");
    bocp::mpi_check(MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD),
                    "MPI_Allreduce(thread count)");
    if (min_threads != max_threads)
        throw std::runtime_error("Use the same OpenMP thread count on every rank");
    // Open output before allocating large state or starting expensive work.
    std::unique_ptr<Output> output;
    if (rank == 0)
        output = std::make_unique<Output>(config);
    bocp::mpi_check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(start)");
    const double start = MPI_Wtime();
    bocp::State state(config.particles);
    const double radius = std::cbrt(static_cast<double>(config.particles));
    const double temperature = 1.0 / config.gamma;
    if (rank == 0)
        bocp::initialize(state, radius, temperature, config.seed);
    bocp::mpi_check(MPI_Bcast(state.position.data().data(), static_cast<int>(3 * config.particles),
                              MPI_DOUBLE, 0, MPI_COMM_WORLD),
                    "MPI_Bcast(positions)");
    bocp::mpi_check(MPI_Bcast(state.velocity.data().data(), static_cast<int>(3 * config.particles),
                              MPI_DOUBLE, 0, MPI_COMM_WORLD),
                    "MPI_Bcast(velocities)");
    bocp::ForceCalculator forces(config.particles, MPI_COMM_WORLD, threads);
    if (rank == 0) {
        output->write(metadata(config, ranks, threads, forces.scratch_bytes()));
        std::cerr << "BOCP: " << config.particles << " ions, " << ranks << " ranks x " << threads
                  << " threads; force scratch " << forces.scratch_bytes() / (1024.0 * 1024.0)
                  << " MiB/rank\n";
    }
    double pair_energy = forces.evaluate(state, true);
    if (!bocp::finite_state(state))
        throw std::runtime_error("Nonfinite initial state");

    if (config.benchmark) {
        if (rank == 0)
            output->write("evaluation,seconds,distinct_pairs,pairs_per_second\n");
        const double pairs =
            0.5 * static_cast<double>(config.particles) * static_cast<double>(config.particles - 1);
        for (int i = 0; i < config.benchmark_repeats; ++i) {
            bocp::mpi_check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(benchmark)");
            forces.evaluate(state, false);
            const double local = forces.last_seconds();
            double seconds = 0.0;
            bocp::mpi_check(MPI_Reduce(&local, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD),
                            "MPI_Reduce(benchmark time)");
            if (rank == 0) {
                std::ostringstream row;
                row << std::setprecision(17) << i + 1 << ',' << seconds << ',' << pairs << ','
                    << (seconds > 0.0 ? pairs / seconds : 0.0) << '\n';
                output->write(row.str());
                std::cerr << "Force evaluation " << i + 1 << ": " << seconds << " s, "
                          << pairs / seconds << " distinct pairs/s\n";
            }
        }
    } else {
        if (rank == 0)
            output->write(
                "phase,step,phase_step,time,temperature,kinetic_per_ion,"
                "pair_per_ion,background_per_ion,background_self_per_ion,electrostatic_per_ion,"
                "total_per_ion,elapsed_seconds,force_seconds\n");
        const auto sample_now = [&](const char *phase, std::uint64_t step,
                                    std::uint64_t phase_step) {
            if (rank == 0)
                sample(*output, state, pair_energy, phase, step, phase_step, config.dt,
                       MPI_Wtime() - start, forces.last_seconds());
        };
        std::uint64_t step = 0;
        for (int phase = 0; phase < 2; ++phase) {
            const bool equilibrating = phase == 0;
            const auto length = equilibrating ? config.equil_steps : config.steps;
            if (equilibrating && length == 0)
                continue;
            const char *name = equilibrating ? "equilibration" : "production";
            sample_now(name, step, 0);
            for (std::uint64_t local_step = 1; local_step <= length; ++local_step) {
                if (equilibrating)
                    bocp::thermostat(state, temperature, config.friction, config.dt / 2.0,
                                     config.seed, 2 * (local_step - 1));
                bocp::kick(state, config.dt / 2.0);
                bocp::drift(state, radius, config.dt);
                const bool sampled = local_step % config.sample_every == 0 || local_step == length;
                pair_energy = forces.evaluate(state, sampled);
                bocp::kick(state, config.dt / 2.0);
                if (equilibrating)
                    bocp::thermostat(state, temperature, config.friction, config.dt / 2.0,
                                     config.seed, 2 * (local_step - 1) + 1);
                if (!bocp::finite_state(state))
                    throw std::runtime_error("Nonfinite integrated state; reduce timestep");
                ++step;
                if (sampled)
                    sample_now(name, step, local_step);
            }
            if (rank == 0)
                std::cerr << "Completed " << name << ": " << length << " steps\n";
        }
    }
    bocp::mpi_check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier(finish)");
    if (rank == 0) {
        std::ostringstream footer;
        footer << std::setprecision(17) << "# elapsed_seconds=" << MPI_Wtime() - start << '\n';
        output->write(footer.str());
        output->close();
        std::cerr << "Output: " << config.output << '\n';
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
        return 1;
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    try {
        if (provided < MPI_THREAD_FUNNELED)
            throw std::runtime_error("MPI_THREAD_FUNNELED is required");
        const int result = run(argc, argv, rank, ranks);
        return MPI_Finalize() == MPI_SUCCESS ? result : 1;
    } catch (const std::exception &error) {
        std::cerr << "bocp rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
