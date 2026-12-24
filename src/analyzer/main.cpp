#include "analysis_writer.hpp"
#include "cli.hpp"
#include "core.hpp"
#include "ik.hpp"
#include "mpi.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "trajectory_reader.hpp"

#include <algorithm>
#include <argparse/argparse.hpp>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mpi.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  struct Options {
    std::string input, analysis_output;
    std::optional<double> fp_dr, fc_dr, g_dr, smax, core_radius;
    std::size_t fc_bins{}, spheres{}, ik_shells{};
    bocp::IKAlgorithm ik_algorithm = bocp::IKAlgorithm::direct;
    bocp::ReferenceMode mode       = bocp::ReferenceMode::border;
    std::uint64_t first{}, last = std::numeric_limits<std::uint64_t>::max();
    bool whole_system{}, equilibration{}, overwrite{};
    [[nodiscard]] bool profiles() const noexcept(true) { return fp_dr || fc_dr || (fc_bins != 0U) || g_dr; }
  };

  double length(const std::string& value, const std::string& flag) {
    const auto x = bocp::number<double>(value, flag);
    if (!(x > 0)) { throw std::invalid_argument(flag + " requires a positive length"); }
    return x;
  }

  std::size_t shell_count(const std::string& value, const std::string& flag) {
    const auto n = bocp::number<std::size_t>(value, flag);
    if (n == 0 || n > INT_MAX) { throw std::invalid_argument(flag + " must be between 1 and INT_MAX"); }
    return n;
  }

  std::optional<Options> parse_options(const int argc, char** argv, const int rank) {
    Options options;
    argparse::ArgumentParser parser("bocp-analyze", "", argparse::default_arguments::none);
    parser.add_argument("-h", "--help").flag().help("Show help");
    parser.add_argument("RUN.bp").nargs(argparse::nargs_pattern::optional).help("Input trajectory");
    parser.add_argument("--overwrite").flag().help("Replace existing analysis outputs");
    parser.add_argument("--whole-system").flag().help("Whole-system observables at dump steps");
    parser.add_argument("--include-equilibration").flag().help("Include saved equilibration in profiles, IK shells and whole-system data");
    for (const auto* name : {"--radial-output", "--radial-counts", "--pressure-output"}) {
      parser.add_argument(name).hidden().action([name](const std::string&) {
        throw std::invalid_argument(std::string(name) + " was replaced. Use --analysis-output PATH.");
      });
    }
    std::optional<double> shared_dr;
    std::string prefix;
    bool match_pressure = false;
    const auto option   = [&](const char* flag, const char* help, const auto& set) {
      parser.add_argument(flag).help(help).action([flag, set](const std::string& value) {
        if (value.empty()) { throw std::invalid_argument(std::string("Empty value for ") + flag); }
        set(value);
      });
    };
    option("--radial-dr", "Width for f_p and f_c unless overridden", [&](const auto& v) {
      shared_dr = length(v, "--radial-dr");
    });
    option("--fp-dr", "Nearest central ion neighbor shell width", [&](const auto& v) {
      options.fp_dr = length(v, "--fp-dr");
    });
    option("--fc-dr", "Center density width or 'pressure' to match pressure spheres", [&](const auto& v) {
      match_pressure = v == "pressure";
      if (!match_pressure) { options.fc_dr = length(v, "--fc-dr"); }
    });
    option("--fc-bins", "Number of equal density shells", [&](const auto& v) {
      options.fc_bins = shell_count(v, "--fc-bins");
    });
    option("--g-dr", "Bulk pair distribution bin width", [&](const auto& v) {
      options.g_dr = length(v, "--g-dr");
    });
    option("--g-smax", "Maximum separation (default R in border mode)", [&](const auto& v) {
      options.smax = length(v, "--g-smax");
    });
    option("--g-core-radius", "Core boundary (default R)", [&](const auto& v) {
      options.core_radius = length(v, "--g-core-radius");
    });
    option("--g-mode", "Reference selection: border (default) or core", [&](const auto& v) {
      if (v == "core") {
        options.mode = bocp::ReferenceMode::core;
      } else if (v != "border") {
        throw std::invalid_argument("--g-mode must be border or core");
      }
    });
    option("--ik-shells", "Number of Irving-Kirkwood pressure shells, from center to wall", [&](const auto& v) {
      options.ik_shells = shell_count(v, "--ik-shells");
    });
    option("--ik-algorithm", "Shell integration: direct (default) or accelerated", [&](const auto& v) {
      if (v == "accelerated") {
        options.ik_algorithm = bocp::IKAlgorithm::accelerated;
      } else if (v != "direct") {
        throw std::invalid_argument("--ik-algorithm must be direct or accelerated");
      }
    });
    option("--pressure-spheres", "Number of production pressure spheres", [&](const auto& v) {
      options.spheres = shell_count(v, "--pressure-spheres");
    });
    option("--first-step", "Inclusive first global step", [&](const auto& v) {
      options.first = bocp::number<std::uint64_t>(v, "--first-step");
    });
    option("--last-step", "Inclusive last global step", [&](const auto& v) {
      options.last = bocp::number<std::uint64_t>(v, "--last-step");
    });
    option("--output-prefix", "Output stem (default trajectory stem)", [&](const auto& v) {
      prefix = v;
    });
    option("--analysis-output", "BP5 dataset (default <prefix>-analysis.bp)", [&](const auto& v) {
      options.analysis_output = v;
    });
    parser.parse_args(argc, argv);
    if (parser.is_used("--help")) {
      if (rank == 0) { std::cout << parser; }
      return std::nullopt;
    }
    options.input = parser.present("RUN.bp").value_or("");
    if (options.input.empty()) { throw std::invalid_argument("Trajectory path required"); }
    options.overwrite     = parser.is_used("--overwrite");
    options.equilibration = parser.is_used("--include-equilibration");
    options.whole_system  = parser.is_used("--whole-system");
    if ((options.fc_bins != 0U) && parser.is_used("--fc-dr")) { throw std::invalid_argument("Choose one of --fc-bins and --fc-dr"); }
    if (match_pressure) {
      if (options.spheres == 0U) {
        throw std::invalid_argument("--fc-dr pressure requires --pressure-spheres S (use --fc-bins S for density alone)");
      }
      options.fc_bins = options.spheres;
    }
    if (!options.fp_dr) { options.fp_dr = shared_dr; }
    if (!options.fc_dr && (options.fc_bins == 0U)) { options.fc_dr = shared_dr; }
    if (!options.g_dr && (options.core_radius || options.smax || parser.is_used("--g-mode"))) {
      throw std::invalid_argument("g options require --g-dr");
    }
    if (options.mode == bocp::ReferenceMode::core && !options.smax) { throw std::invalid_argument("Core mode requires --g-smax"); }
    if (options.mode == bocp::ReferenceMode::border && options.core_radius) { throw std::invalid_argument("--g-core-radius requires --g-mode core"); }
    if (parser.is_used("--ik-algorithm") && options.ik_shells == 0U) { throw std::invalid_argument("--ik-algorithm requires --ik-shells"); }
    if ((options.spheres == 0U) && options.ik_shells == 0U && !options.profiles() && !options.whole_system) {
      throw std::invalid_argument("Request --whole-system, a radial profile, --ik-shells or --pressure-spheres");
    }
    if (options.first > options.last) { throw std::invalid_argument("Reversed global step bounds"); }
    if (!options.profiles() && !options.whole_system && options.ik_shells == 0U && options.equilibration) {
      throw std::invalid_argument("--include-equilibration requires --whole-system, --ik-shells or a radial profile");
    }
    if (prefix.empty()) {
      const auto path = std::filesystem::path(options.input).lexically_normal();
      auto base       = path.has_filename() ? path : path.parent_path();
      prefix          = base.replace_extension().string();
    }
    if (options.analysis_output.empty()) { options.analysis_output = prefix + "-analysis.bp"; }
    return options;
  }

  bocp::ProfileGrids make_grids(const Options& options, const double radius) {
    bocp::ProfileGrids grids;
    grids.radius      = radius;
    grids.core_radius = options.core_radius.value_or(radius);
    grids.mode        = options.mode;
    if (options.fp_dr) { grids.fp = bocp::width_grid(radius, *options.fp_dr); }
    if (options.fc_bins != 0U) { grids.fc = bocp::density_grid(radius, options.fc_bins); }
    if (options.fc_dr) { grids.fc = bocp::width_grid(radius, *options.fc_dr); }
    if (options.g_dr) {
      const auto smax = options.smax.value_or(radius);
      if (grids.core_radius > radius || smax > grids.core_radius) { throw std::invalid_argument("g requires s_max <= core radius <= wall radius"); }
      grids.g = bocp::width_grid(smax, *options.g_dr);
    }
    return grids;
  }

  // Determine the common bin count from positions alone, retaining bounded memory
  // even when a long trajectory first populates its outermost bin in the last frame.
  void find_pair_extent(bocp::TrajectoryReader& reader, const std::vector<std::size_t>& frames, bocp::Vectors& positions, bocp::RadialGrid& grid,
                        const int rank, const int ranks) {
    double farthest = 0;
    for (std::size_t f = rank; f < frames.size(); f += ranks) {
      reader.read(frames[f], positions, nullptr, nullptr);
      farthest = std::max(farthest, bocp::farthest_pair_distance(positions));
    }
    bocp::mpi_check(MPI_Allreduce(MPI_IN_PLACE, &farthest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce(pair extent)");
    bocp::extend_pair_grid(grid, farthest);
  }

  void check_existing_output(const Options& options) {
    namespace fs     = std::filesystem;
    const auto& path = options.analysis_output;
    if (!options.overwrite) { throw std::runtime_error(path + " already exists. Choose a different --output-prefix or use --overwrite"); }
    if (!fs::is_regular_file(fs::path(path) / "md.idx")) { throw std::invalid_argument("Expected an existing BP dataset to overwrite at " + path); }
    // BP5 reopens members in place. A link could redirect that write into the trajectory.
    for (const auto& member : fs::directory_iterator(path)) {
      if (member.is_symlink() || (member.is_regular_file() && member.hard_link_count() > 1)) {
        throw std::invalid_argument("Refusing to overwrite linked BP member " + member.path().string());
      }
    }
  }

  void accumulate(const bocp::Counts& counts, bocp::Counts& totals) {
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (counts[i] > std::numeric_limits<std::uint64_t>::max() - totals[i]) { throw std::overflow_error("Pooled radial count overflow"); }
      totals[i] += counts[i];
    }
  }

  void reduce_counts(bocp::Counts& totals, const int rank) {
    if (totals.empty()) { return; }
    // Sum 32-bit halves separately so even INT_MAX ranks cannot wrap MPI_SUM.
    bocp::Counts high(totals.size());
    for (std::size_t i = 0; i < totals.size(); ++i) {
      high[i]    = totals[i] >> 32;
      totals[i] &= UINT32_MAX;
    }
    for (auto* part : {&totals, &high}) {
      auto* receive = rank == 0 ? part->data() : nullptr;
      bocp::mpi_check(MPI_Reduce(rank == 0 ? MPI_IN_PLACE : part->data(), receive, static_cast<int>(part->size()),    // NOLINT(mpi-type-mismatch)
                                 MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD),
                      "MPI_Reduce(profile counts)");
    }
    if (rank != 0) { return; }
    for (std::size_t i = 0; i < totals.size(); ++i) {
      high[i] += totals[i] >> 32;
      if (high[i] > UINT32_MAX) { throw std::overflow_error("Pooled radial count overflow"); }
      totals[i] = (high[i] << 32) | (totals[i] & UINT32_MAX);
    }
  }

  void analyze(const Options& options, const int rank, const int ranks) {
    bocp::TrajectoryReader reader(options.input);
    std::vector<std::size_t> frames;
    bool has_production = false;
    for (std::size_t frame = 0; frame < reader.steps().size(); ++frame) {
      const auto step       = reader.steps()[frame];
      const bool production = reader.phases()[frame] == 1;
      if (step >= options.first && step <= options.last && (production || options.equilibration)) {
        frames.push_back(frame);
        has_production |= production;
      }
    }
    if (frames.empty() || ((options.spheres != 0U) && !has_production)) { throw std::invalid_argument("No matching frames for requested analysis"); }
    auto grids = make_grids(options, reader.radius());
    if (rank == 0) {
      bocp::require_distinct_paths(options.input, options.analysis_output);
      if (std::filesystem::exists(options.analysis_output)) { check_existing_output(options); }
    }
    const auto spheres = bocp::make_pressure_spheres(reader.radius(), options.spheres);
    bocp::SpherePressures pressures(spheres.size());
    const bocp::IKGrid ik_grid(reader.radius(), options.ik_shells, options.ik_algorithm);
    bocp::IKPressures ik(options.ik_shells);
    const auto samples = options.whole_system ? reader.sample_intervals() : std::vector<bocp::FrameSample>{};
    bocp::Observables::Values values{};
    const bool full_state = options.whole_system || options.spheres != 0U;
    bocp::State state(full_state ? reader.particles() : 0);
    if (!full_state) {
      state.position = bocp::Vectors(reader.particles());
      if (options.ik_shells != 0U) { state.velocity = bocp::Vectors(reader.particles()); }
    }
    if (grids.fp.bins() != 0U) { find_pair_extent(reader, frames, state.position, grids.fp, rank, ranks); }
    bocp::ProfileCounts counts(grids), totals(grids);
    auto attributes = reader.attributes();
    attributes.emplace("first_step", options.first);
    attributes.emplace("last_step", options.last);
    attributes.emplace("include_equilibration", static_cast<std::uint8_t>(options.equilibration));
    // Reserve the directory immediately before the collective open. The pair
    // extent pass can take substantial time after the initial path check.
    if (rank == 0 && !std::filesystem::create_directory(options.analysis_output)) { check_existing_output(options); }
    bocp::AnalysisWriter output(options.analysis_output, rank, attributes, grids, spheres, ik_grid, options.whole_system, frames.size());

    // Split each batch into contiguous blocks, including the short final batch.
    // Ranks without rows still participate in collective writes and reductions.
    const auto capacity = output.block_size() * ranks;
    for (std::size_t batch = 0; batch < frames.size(); batch += capacity) {
      const auto size  = std::min(frames.size() - batch, capacity);
      const auto extra = static_cast<int>(size % ranks);
      const auto start = batch + rank * (size / ranks) + std::min(rank, extra);
      const auto rows  = size / ranks + (rank < extra ? 1U : 0U);
      for (std::size_t row = start; row < start + rows; ++row) {
        const auto frame         = frames[row];
        const bool pressure      = (options.spheres != 0U) && reader.phases()[frame] == 1;
        const bool read_force    = options.whole_system || pressure;
        const bool read_velocity = read_force || options.ik_shells != 0U;
        reader.read(frame, state.position, read_velocity ? &state.velocity : nullptr, read_force ? &state.force : nullptr);
        if (options.whole_system) { values = bocp::observe(state, std::nullopt, samples[frame].wall_virial).values(); }
        if (options.profiles()) {
          counts = bocp::count_profiles(state.position, grids);
          accumulate(counts.fp, totals.fp);
          accumulate(counts.fc, totals.fc);
          accumulate(counts.cab, totals.cab);
          accumulate(counts.mab, totals.mab);
        }
        if (options.ik_shells != 0U) { ik = bocp::ik_pressures(state.position, state.velocity, ik_grid); }
        if (pressure) { pressures = bocp::sphere_pressures(state, spheres); }
        output.append(reader.steps()[frame], reader.phases()[frame], counts, pressures, ik, options.whole_system ? &samples[frame] : nullptr, values);
      }
      output.write_block(start, rows, batch + size == frames.size());
    }
    reduce_counts(totals.fp, rank);
    reduce_counts(totals.fc, rank);
    reduce_counts(totals.cab, rank);
    reduce_counts(totals.mab, rank);
    output.finish(grids, totals);
  }
}    // namespace

int main(int argc, char** argv) {
  return bocp::mpi_main(argc, argv, "bocp-analyze", [](const int argc, char** argv, const int rank, const int ranks) {
    if (const auto options = parse_options(argc, argv, rank)) { analyze(*options, rank, ranks); }
    return 0;
  });
}
