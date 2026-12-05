#include "config.hpp"
#include "build_options.hpp"
#include "cli.hpp"
#include "core.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace bocp {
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
      if (option == "--pressure-spheres" || option == "--pressure-output") {
        throw std::invalid_argument(option
                                    + " moved to bocp-analyze. Save frames with --dump-every K, then run bocp-analyze RUN.bp --pressure-spheres S");
      }
      if (option == "--dump-equilibration") {
        c.dump_equilibration = true;
        continue;
      }
      if (option == "--dump-async") {
        c.dump_async = true;
        continue;
      }
      const bool known = option == "--particles" || option == "--gamma" || option == "--dt" || option == "--equil-steps" || option == "--steps"
                      || option == "--seed" || option == "--friction" || option == "--sample-every" || option == "--output" || option == "--threads"
                      || option == "--benchmark-repeats" || option == "--init" || option == "--min-distance" || option == "--max-tries"
                      || option == "--bcc-dx" || option == "--bcc-dy" || option == "--bcc-dz" || option == "--dump-every"
                      || option == "--dump-output";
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
      } else if (option == "--dump-every") {
        c.dump_every = number<std::uint64_t>(value, option);
      } else if (option == "--dump-output") {
        c.dump_output = std::string(value);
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
    require_distinct_paths(c.output, c.metadata_output);
    if (seen.contains("--dump-every") && (c.benchmark || c.dump_every == 0)) {
      throw std::invalid_argument("--dump-every requires a positive stride and a simulation run");
    }
    if ((seen.contains("--dump-output") || c.dump_equilibration || c.dump_async) && (c.dump_every == 0U)) {
      throw std::invalid_argument("--dump-output, --dump-equilibration and --dump-async require --dump-every");
    }
    if (c.dump_every != 0U) {
      if (!seen.contains("--dump-output")) { c.dump_output = std::filesystem::path(main_path).replace_extension(".bp").string(); }
      if (c.dump_output.empty()) { throw std::invalid_argument("--dump-output requires a nonempty path"); }
      require_distinct_paths(c.output, c.dump_output);
      require_distinct_paths(c.metadata_output, c.dump_output);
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
  --dump-every K         Save a BP5 frame every K production steps (default off)
  --dump-output PATH     Trajectory dataset (default <output stem>.bp)
  --dump-equilibration   Include equilibration frames at the same stride
  --dump-async           Overlap BP5 writes with integration (requires --dump-every)
  --overwrite            Explicitly permit replacement of existing output
  --benchmark            Time force evaluations of a fixed random configuration
  --benchmark-repeats K  Timed evaluations, after one warmup (default 3)
  --help, -h             Show this help

Initial state, phase boundaries and final state are always sampled.
Analyze trajectories with bocp-analyze. Use --help with mpiexec or directly.
)";
  }
}    // namespace bocp
