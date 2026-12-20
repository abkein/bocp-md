#include "config.hpp"
#include "build_options.hpp"
#include "cli.hpp"
#include "core.hpp"
#include "dynamics.hpp"
#include "mpi.hpp"

#include <argparse/argparse.hpp>
#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace bocp {
  namespace {
    using Json   = nlohmann::json;
    namespace fs = std::filesystem;

    // One mapping for CLI names, JSON keys, help, types and parameter round trips.
    template <class Settings, class Visit>
    void fields(Settings& c, const Visit& visit) {
      visit("--id", "id", c.id, "Run ID (default Unix epoch seconds at startup)");
      visit("--particles", "particles", c.particles, "Requested ion count");
      visit("--gamma", "gamma_target", c.gamma, "Target coupling (T = 1/Gamma)");
      visit("--dt", "dt", c.dt, "Timestep in Coulomb time units");
      visit("--equil-steps", "equil_steps", c.equil_steps, "Langevin steps (0 for immediate NVE)");
      visit("--steps", "production_steps", c.steps, "Production steps");
      visit("--seed", "seed", c.seed, "Unsigned 64-bit seed (default 1)");
      visit("--friction", "friction", c.friction, "Langevin friction (default 0.09)");
      visit("--sample-every", "sample_every", c.sample_every, "Sample stride within each phase (default 100)");
      visit("--threads", "omp_threads_per_rank", c.threads, "OpenMP threads per rank (default from runtime)");
      visit("--init", "initialization", c.initialization.method, "uniform (default) or bcc");
      visit("--min-distance", "min_distance", c.initialization.min_distance, "Uniform minimum separation (default 0.1)");
      visit("--max-tries", "max_tries", c.initialization.max_tries, "Uniform placement attempts per ion (default 10000)");
      visit("--bcc-dx", "bcc_dx", c.initialization.bcc_offset.x, "BCC displacement along x in cell units");
      visit("--bcc-dy", "bcc_dy", c.initialization.bcc_offset.y, "BCC displacement along y in cell units");
      visit("--bcc-dz", "bcc_dz", c.initialization.bcc_offset.z, "BCC displacement along z in cell units");
      visit("--output", "output", c.output, "CSV path (default bocp.csv), metadata beside it as .json");
      visit("--dump-every", "dump_every", c.dump_every, "BP5 trajectory stride (default off)");
      visit("--dump-output", "dump_output", c.dump_output, "Trajectory directory (default <output stem>.bp)");
      visit("--dump-equilibration", "dump_equilibration", c.dump_equilibration, "Also save equilibration frames");
      visit("--dump-async", "dump_async", c.dump_async, "Overlap BP5 writing with integration");
      visit("--benchmark", "benchmark", c.benchmark, "Time force evaluation only");
      visit("--benchmark-repeats", "benchmark_repeats", c.benchmark_repeats, "Timed force evaluations (default 3)");
    }

    template <class T>
    void assign(T& dest, const Json& value, const std::string& flag, const bool cli) {
      if constexpr (std::is_same_v<T, Initialization>) {
        if (value == "uniform") {
          dest = Initialization::uniform;
        } else if (value == "bcc") {
          dest = Initialization::bcc;
        } else {
          throw std::invalid_argument("--init must be uniform or bcc");
        }
      } else if constexpr (std::is_same_v<T, std::string>) {
        dest = value.get<std::string>();
        if (dest.find('\0') != std::string::npos) { throw std::invalid_argument("Invalid string for " + flag); }
      } else if constexpr (std::is_same_v<T, bool>) {
        dest = value.get<bool>();
      } else {
        if (!cli && !(std::floating_point<T> ? value.is_number() : value.is_number_integer())) {
          throw std::invalid_argument("Invalid JSON number for " + flag);
        }
        dest = number<T>(cli ? value.get<std::string>() : value.dump(), flag);
      }
    }

    void validate(Config& c, const std::set<std::string>& seen) {
      if (seen.contains("--id") && c.id.empty()) { throw std::invalid_argument("--id cannot be empty"); }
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
      if (c.initialization.method == Initialization::uniform
          && (seen.contains("--bcc-dx") || seen.contains("--bcc-dy") || seen.contains("--bcc-dz"))) {
        throw std::invalid_argument("BCC offsets require --init bcc");
      }
      if (c.initialization.method == Initialization::bcc && (seen.contains("--min-distance") || seen.contains("--max-tries"))) {
        throw std::invalid_argument("--min-distance and --max-tries apply only to --init uniform");
      }
    }

    Json read_input(const fs::path& path) {
      std::ifstream input(path);
      if (!input) { throw std::runtime_error("Cannot open metadata " + path.string()); }
      auto j = Json::parse(input);
      if (!j.is_object()) { throw std::invalid_argument("Metadata must be a JSON object"); }
      const bool previous = j.value("driver_run", false) || j.contains("bocp_version");
      if (j.contains("requested_particles")) { j["particles"] = j.at("requested_particles"); }
      // Older records included both sets of initialization defaults.
      if (previous) {
        if (j.value("initialization", "uniform") == "bcc") {
          j.erase("min_distance");
          j.erase("max_tries");
        } else {
          j.erase("bcc_dx");
          j.erase("bcc_dy");
          j.erase("bcc_dz");
        }
        if (j.value("dump_every", Json(nullptr)) == 0) {
          j.erase("dump_every");
          if (j.value("dump_output", "").empty()) { j.erase("dump_output"); }
        }
      }
      return j;
    }

    Config parse_root(const int argc, char** argv) {
      Config c;
      argparse::ArgumentParser parser("bocp", "", argparse::default_arguments::none);
      parser.add_description("BOCP simulation. Supply particles, gamma, dt, equil-steps and steps via JSON or CLI. CLI takes precedence.");
      parser.add_argument("-h", "--help").flag().help("Show help");
      parser.add_argument("--metadata").help("Read parameters from JSON (default bocp.json when present)");
      parser.add_argument("--overwrite").flag().help("Replace previous outputs");
      for (const auto* name : {"--pressure-output", "--pressure-spheres"}) {
        parser.add_argument(name).hidden().action([](const std::string&) {
          throw std::invalid_argument("Pressure moved to bocp-analyze. Save frames with --dump-every K.");
        });
      }
      fields(c, [&](const char* flag, const char*, const auto& dest, const char* help) {
        auto& arg = parser.add_argument(flag).help(help);
        if constexpr (std::is_same_v<std::decay_t<decltype(dest)>, bool>) { arg.flag(); }
      });
      parser.parse_args(argc, argv);
      if (parser.is_used("--help")) {
        std::cout << parser;
        c.help = true;
        return c;
      }
      c.overwrite         = parser.is_used("--overwrite");
      const auto path     = parser.present("--metadata").value_or("bocp.json");
      const bool input    = parser.is_used("--metadata") || fs::exists(path);
      auto j              = input ? read_input(path) : Json::object();
      const bool previous = j.value("driver_run", false) || j.contains("bocp_version");
      for (const auto* key : {"driver_run",
                              "trajectory_schema",
                              "start",
                              "equilibration_start",
                              "production_start",
                              "production_end",
                              "bocp_version",
                              "units",
                              "model",
                              "initialization_rng",
                              "fast_math",
                              "requested_particles",
                              "bcc_lattice_spacing",
                              "bcc_iterations",
                              "radius",
                              "mpi_ranks",
                              "force_tile_size",
                              "scratch_bytes_per_rank",
                              "particle_state_bytes_per_rank",
                              "system_pressure_definition",
                              "elapsed_seconds"}) {
        j.erase(key);
      }
      std::set<std::string> seen;
      fields(c, [&](const char* flag, const char* key, auto& dest, const char*) {
        const bool cli = parser.is_used(flag);
        if (cli) {
          if constexpr (std::is_same_v<std::decay_t<decltype(dest)>, bool>) {
            dest = true;
          } else {
            assign(dest, parser.get<std::string>(flag), flag, true);
          }
        } else if (j.contains(key)) {
          assign(dest, j.at(key), flag, false);
        } else {
          return;
        }
        seen.insert(flag);
        j.erase(key);
      });
      if (!j.empty()) { throw std::invalid_argument("Unknown metadata field: " + j.begin().key()); }
      validate(c, seen);
      if (input) {
        require_distinct_paths(path, c.output);
        if (c.dump_every != 0) { require_distinct_paths(path, c.dump_output); }
        c.in_place = fs::weakly_canonical(fs::absolute(path)) == fs::weakly_canonical(fs::absolute(c.metadata_output));
        if (!c.in_place) {
          require_distinct_paths(path, c.metadata_output);
        } else if (previous && !c.overwrite) {
          throw std::invalid_argument("Metadata already used for a run: " + path + " (use --overwrite)");
        }
      }
      return c;
    }
  }    // namespace

  Json parameters(const Config& config) {
    Json result = Json::object();
    fields(config, [&](const char*, const char* key, const auto& value, const char*) {
      if constexpr (std::is_same_v<std::decay_t<decltype(value)>, Initialization>) {
        result[key] = value == Initialization::bcc ? "bcc" : "uniform";
      } else {
        result[key] = value;
      }
    });
    if (!config.benchmark) { result.erase("benchmark_repeats"); }
    if (config.threads == 0) { result.erase("omp_threads_per_rank"); }
    return result;
  }

  Config parse_config(const int argc, char** argv, const int rank) {
    Config c;
    std::string data;
    if (rank == 0) {
      c = parse_root(argc, argv);
      if (!c.help) { data = parameters(c).dump(); }
      if (data.size() > INT_MAX) { throw std::invalid_argument("Configuration too large"); }
    }
    int length = static_cast<int>(data.size());
    mpi_check(MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Bcast(config length)");
    if (length == 0) {
      c.help = true;
      return c;
    }
    data.resize(length);
    mpi_check(MPI_Bcast(data.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD), "MPI_Bcast(config)");
    if (rank != 0) {
      const auto j = Json::parse(data);
      fields(c, [&](const char* flag, const char* key, auto& dest, const char*) {
        if (j.contains(key)) { assign(dest, j.at(key), flag, false); }
      });
    }
    return c;
  }
}    // namespace bocp
