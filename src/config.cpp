#include "bocp/config.hpp"

#include <charconv>
#include <climits>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace bocp {
namespace {
template <typename T> T number(std::string_view text, const std::string &option) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("Invalid value for " + option + ": " + std::string(text));
    return value;
}
} // namespace

Config parse_config(int argc, char **argv) {
    Config c;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (!seen.insert(option).second)
            throw std::invalid_argument("Repeated option: " + option);
        if (option == "--help" || option == "-h") {
            c.help = true;
            continue;
        }
        if (option == "--benchmark") {
            c.benchmark = true;
            continue;
        }
        if (option == "--overwrite") {
            c.overwrite = true;
            continue;
        }
        const bool known = option == "--particles" || option == "--gamma" || option == "--dt" ||
                           option == "--equil-steps" || option == "--steps" || option == "--seed" ||
                           option == "--friction" || option == "--sample-every" ||
                           option == "--output" || option == "--threads" ||
                           option == "--benchmark-repeats";
        if (!known)
            throw std::invalid_argument("Unknown option: " + option);
        if (++i == argc)
            throw std::invalid_argument("Missing value for " + option);
        const std::string_view value(argv[i]);
        if (option == "--particles")
            c.particles = number<std::size_t>(value, option);
        else if (option == "--gamma")
            c.gamma = number<double>(value, option);
        else if (option == "--dt")
            c.dt = number<double>(value, option);
        else if (option == "--equil-steps")
            c.equil_steps = number<std::uint64_t>(value, option);
        else if (option == "--steps")
            c.steps = number<std::uint64_t>(value, option);
        else if (option == "--seed")
            c.seed = number<std::uint64_t>(value, option);
        else if (option == "--friction")
            c.friction = number<double>(value, option);
        else if (option == "--sample-every")
            c.sample_every = number<std::uint64_t>(value, option);
        else if (option == "--threads")
            c.threads = number<int>(value, option);
        else if (option == "--benchmark-repeats")
            c.benchmark_repeats = number<int>(value, option);
        else
            c.output = std::string(value);
    }
    if (c.help)
        return c;
    if (!seen.contains("--particles"))
        throw std::invalid_argument("--particles is required");
    if (!c.benchmark) {
        for (const auto *required : {"--gamma", "--dt", "--equil-steps", "--steps"})
            if (!seen.contains(required))
                throw std::invalid_argument(std::string(required) + " is required");
        if (seen.contains("--benchmark-repeats"))
            throw std::invalid_argument("--benchmark-repeats requires --benchmark");
    }
    if (c.particles == 0 || c.particles > static_cast<std::size_t>(INT_MAX / 3))
        throw std::invalid_argument("--particles must be between 1 and INT_MAX/3");
    if (!(c.gamma > 0.0) || !std::isfinite(c.gamma) || !std::isfinite(1.0 / c.gamma))
        throw std::invalid_argument("--gamma must be finite and positive with finite reciprocal");
    if (!(c.dt > 0.0) || !std::isfinite(c.dt))
        throw std::invalid_argument("--dt must be finite and positive");
    if (!(c.friction >= 0.0) || !std::isfinite(c.friction))
        throw std::invalid_argument("--friction must be finite and nonnegative");
    if (c.sample_every == 0)
        throw std::invalid_argument("--sample-every must be positive");
    if (c.steps == 0 && !c.benchmark)
        throw std::invalid_argument("--steps must be positive");
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max() / 2;
    if (c.equil_steps > maximum || c.steps > maximum || c.steps > maximum - c.equil_steps ||
        !std::isfinite(static_cast<double>(c.equil_steps + c.steps) * c.dt))
        throw std::invalid_argument("Run length or total time is too large");
    if ((seen.contains("--threads") && c.threads <= 0) || c.benchmark_repeats <= 0)
        throw std::invalid_argument("Thread and benchmark repeat counts must be positive");
    if (c.output.empty())
        throw std::invalid_argument("--output cannot be empty");
    return c;
}

std::string usage() {
    return R"(Usage:
  bocp --particles N --gamma G --dt DT --equil-steps E --steps S [options]
  bocp --particles N --benchmark [options]

Exact Coulomb BOCP in a reflecting sphere, in units m=q=r_s=1.
Langevin equilibration is followed by velocity-Verlet NVE production.

Required for simulation:
  --particles N          Number of ions (positive integer)
  --gamma G              Target coupling; initial/equilibration T = 1/G
  --dt DT                Timestep in Coulomb time units
  --equil-steps E         Langevin steps; zero starts NVE immediately
  --steps S              Production steps (positive integer)

Options:
  --friction F           Langevin friction (default 0.09; zero disables it)
  --seed SEED            Unsigned 64-bit seed (default 1)
  --sample-every K        Sample interval within each phase (default 100)
  --threads T            OpenMP threads per rank (default OMP_NUM_THREADS/runtime)
  --output PATH          CSV output (default bocp.csv)
  --overwrite            Explicitly permit replacement of existing output
  --benchmark            Time force evaluations of a fixed random configuration
  --benchmark-repeats K  Timed evaluations, after one warmup (default 3)
  --help, -h             Show this help

Initial state, phase boundaries and final state are always sampled.
No checkpoints or trajectories are written. Use --help with mpiexec or directly.
)";
}
} // namespace bocp
