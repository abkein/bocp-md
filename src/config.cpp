#include "config.hpp"
#include "build_options.hpp"
#include "core.hpp"

#include <charconv>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace bocp {
  namespace {
    template <typename T>
    T number(const std::string_view text, const std::string& option) {
      T value{};
      const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
      if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("Invalid value for " + option + ": " + std::string(text));
      }
      return value;
    }

    bool same_file(const std::string& first, const std::string& second) {
      return std::filesystem::weakly_canonical(first) == std::filesystem::weakly_canonical(second)
          || (std::filesystem::exists(first) && std::filesystem::exists(second) && std::filesystem::equivalent(first, second));
    }
  }    // namespace

  Config parse_config(const int argc, char** argv) {
    Config c;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
      const std::string option(argv[i]);
      if (!seen.insert(option).second) { throw std::invalid_argument("Repeated option: " + option); }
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
      const bool known = option == "--particles" || option == "--gamma" || option == "--dt" || option == "--equil-steps" || option == "--steps"
                      || option == "--seed" || option == "--friction" || option == "--sample-every" || option == "--output" || option == "--threads"
                      || option == "--benchmark-repeats" || option == "--init" || option == "--min-distance" || option == "--max-tries"
                      || option == "--bcc-dx" || option == "--bcc-dy" || option == "--bcc-dz" || option == "--pressure-spheres"
                      || option == "--pressure-output";
      if (!known) { throw std::invalid_argument("Unknown option: " + option); }
      if (++i == argc) { throw std::invalid_argument("Missing value for " + option); }
      const std::string_view value(argv[i]);
      if (option == "--particles") {
        c.particles = number<std::size_t>(value, option);
      } else if (option == "--gamma") {
        c.gamma = number<double>(value, option);
      } else if (option == "--dt") {
        c.dt = number<double>(value, option);
      } else if (option == "--equil-steps") {
        c.equil_steps = number<std::uint64_t>(value, option);
      } else if (option == "--steps") {
        c.steps = number<std::uint64_t>(value, option);
      } else if (option == "--seed") {
        c.seed = number<std::uint64_t>(value, option);
      } else if (option == "--friction") {
        c.friction = number<double>(value, option);
      } else if (option == "--sample-every") {
        c.sample_every = number<std::uint64_t>(value, option);
      } else if (option == "--threads") {
        c.threads = number<int>(value, option);
      } else if (option == "--benchmark-repeats") {
        c.benchmark_repeats = number<int>(value, option);
      } else if (option == "--init") {
        if (value == "uniform") {
          c.initialization.method = Initialization::uniform;
        } else if (value == "bcc") {
          c.initialization.method = Initialization::bcc;
        } else {
          throw std::invalid_argument("--init must be uniform or bcc");
        }
      } else if (option == "--min-distance") {
        c.initialization.min_distance = number<double>(value, option);
      } else if (option == "--max-tries") {
        c.initialization.max_tries = number<std::size_t>(value, option);
      } else if (option == "--bcc-dx") {
        c.initialization.bcc_offset.x = number<double>(value, option);
      } else if (option == "--bcc-dy") {
        c.initialization.bcc_offset.y = number<double>(value, option);
      } else if (option == "--bcc-dz") {
        c.initialization.bcc_offset.z = number<double>(value, option);
      } else if (option == "--pressure-spheres") {
        c.pressure_spheres = number<std::size_t>(value, option);
      } else if (option == "--pressure-output") {
        c.pressure_output = std::string(value);
      } else {
        c.output = std::string(value);
      }
    }
    if (c.help) { return c; }
    if (!seen.contains("--particles")) { throw std::invalid_argument("--particles is required"); }
    if (!c.benchmark) {
      for (const auto* required : {"--gamma", "--dt", "--equil-steps", "--steps"}) {
        if (!seen.contains(required)) { throw std::invalid_argument(std::string(required) + " is required"); }
      }
      if (seen.contains("--benchmark-repeats")) { throw std::invalid_argument("--benchmark-repeats requires --benchmark"); }
    }
    if (c.particles == 0 || c.particles > static_cast<std::size_t>(INT_MAX / 3)) {
      throw std::invalid_argument("--particles must be between 1 and INT_MAX/3");
    }
    if (!(c.gamma > 0.0) || !finite_or_unchecked(c.gamma) || !finite_or_unchecked(1.0 / c.gamma)) {
      throw std::invalid_argument("--gamma must be finite and positive with finite reciprocal");
    }
    if (!(c.dt > 0.0) || !finite_or_unchecked(c.dt)) { throw std::invalid_argument("--dt must be finite and positive"); }
    if (!(c.friction >= 0.0) || !finite_or_unchecked(c.friction)) { throw std::invalid_argument("--friction must be finite and nonnegative"); }
    if (c.sample_every == 0) { throw std::invalid_argument("--sample-every must be positive"); }
    if (c.steps == 0 && !c.benchmark) { throw std::invalid_argument("--steps must be positive"); }
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max() / 2;
    if (c.equil_steps > maximum || c.steps > maximum || c.steps > maximum - c.equil_steps
        || !finite_or_unchecked(static_cast<double>(c.equil_steps + c.steps) * c.dt)) {
      throw std::invalid_argument("Run length or total time is too large");
    }
    if ((seen.contains("--threads") && c.threads <= 0) || c.benchmark_repeats <= 0) {
      throw std::invalid_argument("Thread and benchmark repeat counts must be positive");
    }
    if (c.output.empty()) { throw std::invalid_argument("--output cannot be empty"); }
    const std::filesystem::path main_path(c.output);
    c.metadata_output = std::filesystem::path(main_path).replace_extension(".json").string();
    if (same_file(c.output, c.metadata_output)) {
      throw std::invalid_argument("Main and metadata output paths must be different files (metadata uses <output stem>.json)");
    }
    if (c.pressure_spheres > static_cast<std::size_t>(INT_MAX)) { throw std::invalid_argument("--pressure-spheres must be between 0 and INT_MAX"); }
    if (c.benchmark) {
      if (seen.contains("--pressure-spheres") || seen.contains("--pressure-output")) {
        throw std::invalid_argument("Pressure output is available only for simulation runs");
      }
      c.pressure_spheres = 0;
    }
    if (seen.contains("--pressure-output") && (c.pressure_output.empty() || c.pressure_spheres == 0)) {
      throw std::invalid_argument("--pressure-output requires a nonempty path and positive --pressure-spheres");
    }
    if (c.pressure_spheres > 0 && c.pressure_output.empty()) {
      const auto extension = main_path.has_extension() ? main_path.extension().string() : ".csv";
      c.pressure_output    = (main_path.parent_path() / (main_path.stem().string() + "-pressure" + extension)).string();
    }
    if (c.pressure_spheres > 0 && (same_file(c.output, c.pressure_output) || same_file(c.metadata_output, c.pressure_output))) {
      throw std::invalid_argument("Main, metadata, and pressure output paths must be different files");
    }
    if (!(c.initialization.min_distance >= 0.0) || !finite_or_unchecked(c.initialization.min_distance)) {
      throw std::invalid_argument("--min-distance must be finite and nonnegative");
    }
    if (c.initialization.max_tries == 0) { throw std::invalid_argument("--max-tries must be positive"); }
    for (const double d : {c.initialization.bcc_offset.x, c.initialization.bcc_offset.y, c.initialization.bcc_offset.z}) {
      if (!finite_or_unchecked(d) || d < 0.0 || d >= 1.0) { throw std::invalid_argument("BCC offsets must be in [0,1) cell units"); }
    }
    if (c.initialization.method == Initialization::uniform && (seen.contains("--bcc-dx") || seen.contains("--bcc-dy") || seen.contains("--bcc-dz"))) {
      throw std::invalid_argument("BCC offsets require --init bcc");
    }
    if (c.initialization.method == Initialization::bcc && (seen.contains("--min-distance") || seen.contains("--max-tries"))) {
      throw std::invalid_argument("--min-distance and --max-tries apply only to --init uniform");
    }
    return c;
  }

  std::string usage() noexcept(true) {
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
  --init MODE            uniform (default) or bcc
  --min-distance D       Minimum uniform-init separation in r_s (default 0.1; zero disables)
  --max-tries MAXTRY     Candidate positions per uniform-init ion (default 10000)
  --bcc-dx DX            BCC cell displacement along x in [0,1) (default 0)
  --bcc-dy DY            BCC cell displacement along y in [0,1) (default 0)
  --bcc-dz DZ            BCC cell displacement along z in [0,1) (default 0)
  --friction F           Langevin friction (default 0.09; zero disables it)
  --seed SEED            Unsigned 64-bit seed (default 1)
  --sample-every K        Sample interval within each phase (default 100)
  --threads T            OpenMP threads per rank (default OMP_NUM_THREADS/runtime)
  --output PATH          CSV output (default bocp.csv); metadata in <output stem>.json
  --pressure-spheres S   Equally spaced radii R, (S-1)R/S, ..., R/S (default 1; 0 disables)
  --pressure-output PATH Pressure CSV (default <output stem>-pressure<extension>)
  --overwrite            Explicitly permit replacement of existing output
  --benchmark            Time force evaluations of a fixed random configuration
  --benchmark-repeats K  Timed evaluations, after one warmup (default 3)
  --help, -h             Show this help

Initial state, phase boundaries and final state are always sampled.
No checkpoints or trajectories are written. Use --help with mpiexec or directly.
)";
  }
}    // namespace bocp
