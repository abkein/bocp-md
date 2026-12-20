#include "analysis_writer.hpp"
#include "build_options.hpp"
#include "cli.hpp"
#include "core.hpp"
#include "mpi.hpp"
#include "output.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "sample.hpp"
#include "trajectory_reader.hpp"

#include <algorithm>
#include <argparse/argparse.hpp>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
  struct Options {
    std::string input, analysis_output, summary_output, system_output;
    std::optional<double> fp_dr, fc_dr, g_dr, smax, core_radius;
    std::size_t fc_bins{}, spheres{};
    bocp::ReferenceMode mode = bocp::ReferenceMode::border;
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
    parser.add_argument("--include-equilibration").flag().help("Include saved equilibration in profiles and whole-system data");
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
    option("--analysis-output", "Analysis output path", [&](const auto& v) {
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
    if ((options.spheres == 0U) && !options.profiles() && !options.whole_system) {
      throw std::invalid_argument("Request --whole-system, a radial profile or --pressure-spheres");
    }
    if (options.first > options.last) { throw std::invalid_argument("Reversed global step bounds"); }
    if (!options.profiles() && !options.whole_system && options.equilibration) {
      throw std::invalid_argument("--include-equilibration requires --whole-system or a radial profile");
    }
    if (prefix.empty()) {
      const auto path = std::filesystem::path(options.input).lexically_normal();
      auto base       = path.has_filename() ? path : path.parent_path();
      prefix          = base.replace_extension().string();
    }
    if (options.analysis_output.empty()) { options.analysis_output = prefix + "-analysis.bp"; }
    options.summary_output = prefix + "-analysis.json";
    if (options.whole_system) { options.system_output = prefix + "-whole-system.csv"; }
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

  nlohmann::json profile_summary(const bocp::RadialGrid& grid, const bocp::Counts& counts, const std::size_t frames,
                                 const bocp::Counts& references = {}) {
    auto values = nlohmann::json::array();
    for (std::size_t i = 0; i < counts.size(); ++i) {
      const auto samples = references.empty() ? frames : references[i];
      if (samples == 0) {
        values.push_back(nullptr);
        continue;
      }
      const long double a = grid.edges[i], b = grid.edges[i + 1];
      const long double denominator = static_cast<long double>(samples) * (b - a) * (b * b + b * a + a * a);
      const auto value              = static_cast<double>(static_cast<long double>(counts[i]) / denominator);
      if (!bocp::finite_binary64(value)) { throw std::overflow_error("Normalized radial value exceeds float64 range"); }
      values.push_back(value);
    }
    return {{"dr", grid.dr}, {"bin_edges", grid.edges}, {"values", values}};
  }

  void check_output_paths(const Options& options) {
    std::vector<std::string> paths{options.input};
    for (const auto* path : {&options.analysis_output, &options.summary_output, &options.system_output}) {
      if (path->empty()) { continue; }
      for (const auto& existing : paths) { bocp::require_distinct_paths(*path, existing); }
      bocp::Output::check_path(*path, options.overwrite, "choose a different --output-prefix or use --overwrite to replace existing outputs");
      paths.push_back(*path);
    }
    bocp::check_trajectory_output(options.analysis_output, options.overwrite);
    if (std::filesystem::is_directory(options.analysis_output)) {
      for (const auto& member : std::filesystem::directory_iterator(options.analysis_output)) {
        if (member.is_regular_file()) { bocp::require_distinct_paths(options.input, member.path()); }
      }
    }
    for (const auto* path : {&options.system_output, &options.summary_output}) {
      if (!path->empty() && std::filesystem::is_directory(*path)) { throw std::invalid_argument("Expected an output file at " + *path); }
    }
  }

  struct Outputs {
    std::optional<bocp::AnalysisWriter> dataset;
    std::optional<bocp::Output> summary, system;

    void open(const Options& options, const bocp::ProfileGrids& grids) {
      dataset.emplace(options.analysis_output, options.overwrite, grids, options.spheres, options.whole_system);
      summary.emplace(options.summary_output, options.overwrite);
      if (options.whole_system) {
        system.emplace(options.system_output, options.overwrite);
        system->write(bocp::sample_columns() + '\n');
      }
    }

    void write_summary(const bocp::ProfileGrids& grids, const bocp::ProfileCounts& totals, const std::size_t frames) {
      if (!summary) { return; }
      nlohmann::json result = {{"frames", frames}, {"radius", grids.radius}};
      if (!totals.fp.empty()) { result["f_p"] = profile_summary(grids.fp, totals.fp, frames); }
      if (!totals.fc.empty()) { result["f_c"] = profile_summary(grids.fc, totals.fc, frames); }
      if (!totals.cab.empty()) {
        auto& bulk    = result["g"];
        bulk          = profile_summary(grids.g, totals.cab, frames, totals.mab);
        bulk["cab"]   = totals.cab;
        bulk["mab"]   = totals.mab;
        bulk["s_max"] = grids.g.edges.back();
        bulk["mode"]  = grids.mode == bocp::ReferenceMode::core ? "core" : "border";
        if (grids.mode == bocp::ReferenceMode::core) { bulk["core_radius"] = grids.core_radius; }
      }
      summary->write(result.dump(2) + '\n');
    }

    void close() {
      if (dataset) { dataset->close(); }
      if (summary) { summary->close(); }
      if (system) { system->close(); }
    }
  };

  // Each batch contains one frame per active rank. The writer receives them
  // in step order and pools the same integers that go into the BP5 arrays.
  template <class Buffer>
  void to_writer(Buffer& values, const MPI_Datatype type, const int source, const int rank) {    //NOLINT(misc-misplaced-const)
    if (source == 0) { return; }
    const int count = static_cast<int>(values.size());
    if (rank == source) {
      bocp::mpi_check(MPI_Send(values.data(), count, type, 0, 0, MPI_COMM_WORLD), "MPI_Send(frame result)");
    } else if (rank == 0) {
      bocp::mpi_check(MPI_Recv(values.data(), count, type, source, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE), "MPI_Recv(frame result)");
    }
  }

  void collect_counts(bocp::Counts& counts, bocp::Counts& totals, const int source, const int rank) {
    if (counts.empty()) { return; }
    to_writer(counts, MPI_UINT64_T, source, rank);
    if (rank != 0) { return; }
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (counts[i] > std::numeric_limits<std::uint64_t>::max() - totals[i]) { throw std::overflow_error("Pooled radial count overflow"); }
      totals[i] += counts[i];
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
    if (rank == 0) { check_output_paths(options); }
    const auto spheres = bocp::make_pressure_spheres(reader.radius(), options.spheres);
    bocp::SpherePressures pressures(spheres.size());
    const auto samples = options.whole_system ? reader.sample_intervals() : std::vector<bocp::FrameSample>{};
    bocp::Observables::Values values{};
    const bool full_state = options.whole_system || options.spheres != 0U;
    bocp::State state(full_state ? reader.particles() : 0);
    if (!full_state) { state.position = bocp::Vectors(reader.particles()); }
    if (grids.fp.bins() != 0U) { find_pair_extent(reader, frames, state.position, grids.fp, rank, ranks); }
    bocp::ProfileCounts counts(grids), totals(grids);
    Outputs output;
    if (rank == 0) { output.open(options, grids); }
    for (std::size_t batch = 0; batch < frames.size(); batch += ranks) {
      const int active = static_cast<int>(std::min<std::size_t>(frames.size() - batch, ranks));
      if (rank < active) {
        const auto frame       = frames[batch + rank];
        const bool pressure    = (options.spheres != 0U) && reader.phases()[frame] == 1;
        const bool read_fields = options.whole_system || pressure;
        reader.read(frame, state.position, read_fields ? &state.velocity : nullptr, read_fields ? &state.force : nullptr);
        if (options.whole_system) { values = bocp::observe(state, std::nullopt, samples[frame].wall_virial).values(); }
        if (options.profiles()) { counts = bocp::count_profiles(state.position, grids); }
        if (pressure) { pressures = bocp::sphere_pressures(state, spheres); }
      }
      for (int source = 0; source < active; ++source) {
        if (rank != 0 && rank != source) { continue; }
        const auto frame = frames[batch + source];
        const auto step  = reader.steps()[frame];
        if (options.whole_system) {
          to_writer(values, MPI_DOUBLE, source, rank);
          if (output.system) {
            const char* phase = reader.phases()[frame] == 1 ? "production" : "equilibration";
            output.system->write(bocp::sample_row(phase, step, samples[frame].phase_step, samples[frame].time, values));
          }
        }
        collect_counts(counts.fp, totals.fp, source, rank);
        collect_counts(counts.fc, totals.fc, source, rank);
        collect_counts(counts.cab, totals.cab, source, rank);
        collect_counts(counts.mab, totals.mab, source, rank);
        if (!spheres.empty() && reader.phases()[frame] == 1) {
          for (auto* field : {&pressures.pressure, &pressures.kinetic, &pressures.ion_ion, &pressures.ion_background}) {
            to_writer(*field, MPI_DOUBLE, source, rank);
          }
        }
        if (output.dataset) {
          output.dataset->write(step, reader.phases()[frame], counts, pressures, options.whole_system ? &samples[frame] : nullptr, values);
        }
      }
    }
    if (rank == 0) {
      output.write_summary(grids, totals, frames.size());
      output.close();
    }
  }
}    // namespace

int main(int argc, char** argv) {
  return bocp::mpi_main(argc, argv, "bocp-analyze", [](const int argc, char** argv, const int rank, const int ranks) {
    if (const auto options = parse_options(argc, argv, rank)) { analyze(*options, rank, ranks); }
    return 0;
  });
}
