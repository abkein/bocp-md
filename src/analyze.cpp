#include "build_options.hpp"
#include "cli.hpp"
#include "core.hpp"
#include "mpi.hpp"
#include "output.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "sample.hpp"
#include "trajectory.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
  constexpr auto help = R"(Usage:
  bocp-analyze RUN.bp [--whole-system] [profiles] [--pressure-spheres S] [options]

  --fp-dr WIDTH           Neighbors of the ion nearest the center
  --fc-dr WIDTH|pressure  Center density, optionally matched to --pressure-spheres
  --fc-bins S             Use S equally spaced density shells up to the wall
  --radial-dr WIDTH       Set both f_p and f_c widths; explicit settings override
  --g-dr WIDTH            Bulk pair distribution with the specified shell width
  --g-mode border|core    Per-bin wall correction (default) or fixed core references
  --g-smax LENGTH         Largest separation (default R in border mode; required for core)
  --g-core-radius LENGTH  Core boundary in core mode (default R)
  --whole-system          Write whole-system observables at dump steps to <prefix>-whole-system.csv
  --include-equilibration Include saved equilibration frames in whole-system and radial outputs
  --pressure-spheres S    Production pressures for S concentric spheres
  --output-prefix PREFIX  Prefix for generated output paths (default trajectory stem)
  --pressure-output PATH  Pressure CSV (overrides <prefix>-pressure.csv)
  --first-step STEP       Inclusive lower bound on the global simulation step
  --last-step STEP        Inclusive upper bound on the global simulation step
  --overwrite             Permit replacement of existing analysis outputs

  Enabled profiles write <prefix>-{fp,fc,g}.csv with integer counts
  and <prefix>-analysis.json with normalized means and bin edges.
  Lengths are in ion-sphere radii.
)";

  struct Options {
    std::string input, fp_output, fc_output, g_output, summary_output, pressure_output, system_output;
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

  Options parse_options(const int argc, char** argv) {
    if (argc < 2) { throw std::invalid_argument(help); }
    Options options;
    options.input = argv[1];
    std::set<std::string> seen;
    std::optional<double> shared_dr;
    std::string prefix;
    bool match_pressure = false;
    for (int i = 2; i < argc; ++i) {
      const std::string flag(argv[i]);
      if (!seen.insert(flag).second) { throw std::invalid_argument("Repeated option: " + flag); }
      if (flag == "--radial-output" || flag == "--radial-counts") {
        throw std::invalid_argument(flag + " was replaced. Profiles now write <stem>-fp.csv, <stem>-fc.csv and <stem>-analysis.json automatically.");
      }
      if (flag == "--overwrite") {
        options.overwrite = true;
        continue;
      }
      if (flag == "--include-equilibration") {
        options.equilibration = true;
        continue;
      }
      if (flag == "--whole-system") {
        options.whole_system = true;
        continue;
      }
      if (++i == argc) { throw std::invalid_argument("Missing value for " + flag); }
      const std::string value(argv[i]);
      if (value.empty()) { throw std::invalid_argument("Empty value for " + flag); }
      if (flag == "--radial-dr") {
        shared_dr = length(value, flag);
      } else if (flag == "--fp-dr") {
        options.fp_dr = length(value, flag);
      } else if (flag == "--fc-dr") {
        match_pressure = value == "pressure";
        if (!match_pressure) { options.fc_dr = length(value, flag); }
      } else if (flag == "--fc-bins") {
        options.fc_bins = shell_count(value, flag);
      } else if (flag == "--g-dr") {
        options.g_dr = length(value, flag);
      } else if (flag == "--g-smax") {
        options.smax = length(value, flag);
      } else if (flag == "--g-core-radius") {
        options.core_radius = length(value, flag);
      } else if (flag == "--g-mode") {
        if (value == "core") {
          options.mode = bocp::ReferenceMode::core;
        } else if (value != "border") {
          throw std::invalid_argument("--g-mode must be border or core");
        }
      } else if (flag == "--pressure-spheres") {
        options.spheres = shell_count(value, flag);
      } else if (flag == "--first-step") {
        options.first = bocp::number<std::uint64_t>(value, flag);
      } else if (flag == "--last-step") {
        options.last = bocp::number<std::uint64_t>(value, flag);
      } else if (flag == "--output-prefix") {
        prefix = value;
      } else if (flag == "--pressure-output") {
        options.pressure_output = value;
      } else {
        throw std::invalid_argument("Unknown analysis option: " + flag);
      }
    }
    if ((options.fc_bins != 0U) && seen.contains("--fc-dr")) { throw std::invalid_argument("Choose one of --fc-bins and --fc-dr"); }
    if (match_pressure) {
      if (options.spheres == 0U) {
        throw std::invalid_argument("--fc-dr pressure requires --pressure-spheres S (use --fc-bins S for density alone)");
      }
      options.fc_bins = options.spheres;
    }
    if (!options.fp_dr) { options.fp_dr = shared_dr; }
    if (!options.fc_dr && (options.fc_bins == 0U)) { options.fc_dr = shared_dr; }
    if (!options.g_dr && (options.core_radius || options.smax || seen.contains("--g-mode"))) {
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
    if ((options.spheres == 0U) && !options.pressure_output.empty()) { throw std::invalid_argument("--pressure-output requires --pressure-spheres"); }
    if (prefix.empty()) {
      const auto path = std::filesystem::path(options.input).lexically_normal();
      auto base       = path.has_filename() ? path : path.parent_path();
      prefix          = base.replace_extension().string();
    }
    if (options.fp_dr) { options.fp_output = prefix + "-fp.csv"; }
    if (options.fc_dr || options.fc_bins != 0U) { options.fc_output = prefix + "-fc.csv"; }
    if (options.g_dr) { options.g_output = prefix + "-g.csv"; }
    if (options.profiles()) { options.summary_output = prefix + "-analysis.json"; }
    if (options.whole_system) { options.system_output = prefix + "-whole-system.csv"; }
    if (options.spheres != 0U && options.pressure_output.empty()) { options.pressure_output = prefix + "-pressure.csv"; }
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

  // Determine the common CSV width from positions alone, retaining bounded memory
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
    for (const auto* path :
         {&options.fp_output, &options.fc_output, &options.g_output, &options.summary_output, &options.pressure_output, &options.system_output}) {
      if (path->empty()) { continue; }
      for (const auto& existing : paths) { bocp::require_distinct_paths(*path, existing); }
      bocp::Output::check_path(*path, options.overwrite, "choose a different --output-prefix or use --overwrite to replace existing outputs");
      paths.push_back(*path);
    }
  }

  struct Outputs {
    std::optional<bocp::Output> fp, fc, g, summary, pressure, system;

    void open(const Options& options, const bocp::ProfileGrids& grids) {
      const auto open_profile = [&](auto& file, const std::string& path, const std::size_t bins, const std::string_view prefix) {
        if (bins == 0) { return; }
        file.emplace(path, options.overwrite);
        std::ostringstream header;
        header << prefix;
        for (std::size_t i = 1; i <= bins; ++i) { header << ',' << i; }
        file->write(header.str() + '\n');
      };
      open_profile(fp, options.fp_output, grids.fp.bins(), "step");
      open_profile(fc, options.fc_output, grids.fc.bins(), "step");
      open_profile(g, options.g_output, grids.g.bins(), "step,quantity");
      if (options.profiles()) { summary.emplace(options.summary_output, options.overwrite); }
      if (options.whole_system) {
        system.emplace(options.system_output, options.overwrite);
        system->write(std::string(bocp::sample_columns) + '\n');
      }
      if (options.spheres != 0U) {
        pressure.emplace(options.pressure_output, options.overwrite);
        std::ostringstream header;
        header << "step";
        for (std::size_t s = 0; s < options.spheres; ++s) { header << ",p" << s; }
        pressure->write(header.str() + '\n');
      }
    }

    void write_summary(const bocp::ProfileGrids& grids, const bocp::ProfileCounts& totals, const std::size_t frames) {
      if (!summary) { return; }
      nlohmann::json result = {{"frames", frames}, {"radius", grids.radius}};
      if (fp) { result["f_p"] = profile_summary(grids.fp, totals.fp, frames); }
      if (fc) { result["f_c"] = profile_summary(grids.fc, totals.fc, frames); }
      if (g) {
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
      for (auto* file : {&fp, &fc, &g, &summary, &pressure, &system}) {
        if (*file) { (*file)->close(); }
      }
    }
  };

  // Each batch contains one frame per active rank. The writer receives them
  // in step order and pools the same integers that go into the raw CSVs.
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

  void collect_counts(bocp::Counts& counts, bocp::Counts& totals, std::optional<bocp::Output>& file, const std::string_view quantity,
                      const std::uint64_t step, const int source, const int rank) {
    if (counts.empty()) { return; }
    to_writer(counts, MPI_UINT64_T, source, rank);
    if (!file) { return; }
    std::ostringstream row;
    row << step;
    if (!quantity.empty()) { row << ',' << quantity; }
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (counts[i] > std::numeric_limits<std::uint64_t>::max() - totals[i]) { throw std::overflow_error("Pooled radial count overflow"); }
      totals[i] += counts[i];
      row << ',' << counts[i];
    }
    file->write(row.str() + '\n');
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
    std::vector<double> pressures(spheres.size());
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
        collect_counts(counts.fp, totals.fp, output.fp, "", step, source, rank);
        collect_counts(counts.fc, totals.fc, output.fc, "", step, source, rank);
        collect_counts(counts.cab, totals.cab, output.g, "cab", step, source, rank);
        collect_counts(counts.mab, totals.mab, output.g, "mab", step, source, rank);
        if ((options.spheres != 0U) && reader.phases()[frame] == 1) {
          to_writer(pressures, MPI_DOUBLE, source, rank);
          if (output.pressure) {
            std::ostringstream row;
            row << std::setprecision(17) << step;
            for (const auto p : pressures) { row << ',' << p; }
            output.pressure->write(row.str() + '\n');
          }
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
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) { return 1; }
  int rank = 0, ranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (provided < MPI_THREAD_FUNNELED) { throw std::runtime_error("MPI_THREAD_FUNNELED is required"); }
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
      if (rank == 0) { std::cout << help; }
    } else {
      analyze(parse_options(argc, argv), rank, ranks);
    }
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "bocp-analyze rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
