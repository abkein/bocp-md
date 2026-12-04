#include "cli.hpp"
#include "core.hpp"
#include "mpi.hpp"
#include "output.hpp"
#include "pressure.hpp"
#include "radial.hpp"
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
#include <memory>
#include <mpi.h>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
  constexpr auto help = R"(Usage:
  bocp-analyze RUN.bp [--radial-dr WIDTH] [--pressure-spheres S] [options]

  --radial-dr WIDTH       Mean f_p and f_c with shell width in ion-sphere radii
  --radial-output PATH    Profile CSV (default <trajectory stem>-radial.csv)
  --radial-counts PATH    Also save integer shell counts for each selected frame
  --include-equilibration Include saved equilibration frames in radial profiles
  --pressure-spheres S    Production pressures for S concentric spheres
  --pressure-output PATH  Pressure CSV (default <trajectory stem>-pressure.csv)
  --first-step STEP       Inclusive lower bound on the global simulation step
  --last-step STEP        Inclusive upper bound on the global simulation step
  --overwrite             Permit replacement of existing analysis outputs
)";

  struct Options {
    std::string input, radial_output, counts_output, pressure_output;
    std::optional<double> width;
    std::size_t spheres{};
    std::uint64_t first{}, last = std::numeric_limits<std::uint64_t>::max();
    bool equilibration{}, overwrite{};
  };

  Options parse_options(const int argc, char** argv) {
    if (argc < 2) { throw std::invalid_argument(help); }
    Options options;
    options.input = argv[1];
    std::set<std::string> seen;
    for (int i = 2; i < argc; ++i) {
      const std::string flag(argv[i]);
      if (!seen.insert(flag).second) { throw std::invalid_argument("Repeated option: " + flag); }
      if (flag == "--overwrite") {
        options.overwrite = true;
        continue;
      }
      if (flag == "--include-equilibration") {
        options.equilibration = true;
        continue;
      }
      if (++i == argc) { throw std::invalid_argument("Missing value for " + flag); }
      const std::string value(argv[i]);
      if (value.empty()) { throw std::invalid_argument("Empty value for " + flag); }
      if (flag == "--radial-dr") {
        options.width = bocp::number<double>(value, flag);
      } else if (flag == "--pressure-spheres") {
        options.spheres = bocp::number<std::size_t>(value, flag);
        if ((options.spheres == 0U) || options.spheres > INT_MAX) { throw std::invalid_argument("--pressure-spheres must be between 1 and INT_MAX"); }
      } else if (flag == "--first-step") {
        options.first = bocp::number<std::uint64_t>(value, flag);
      } else if (flag == "--last-step") {
        options.last = bocp::number<std::uint64_t>(value, flag);
      } else if (flag == "--radial-output") {
        options.radial_output = value;
      } else if (flag == "--radial-counts") {
        options.counts_output = value;
      } else if (flag == "--pressure-output") {
        options.pressure_output = value;
      } else {
        throw std::invalid_argument("Unknown analysis option: " + flag);
      }
    }
    if ((options.spheres == 0U) && !options.width) { throw std::invalid_argument("Request --radial-dr or --pressure-spheres"); }
    if (options.first > options.last) { throw std::invalid_argument("Reversed global step bounds"); }
    if (!options.width && (options.equilibration || !options.radial_output.empty() || !options.counts_output.empty())) {
      throw std::invalid_argument("Radial options require --radial-dr");
    }
    if ((options.spheres == 0U) && !options.pressure_output.empty()) { throw std::invalid_argument("--pressure-output requires --pressure-spheres"); }
    const auto path = std::filesystem::path(options.input).lexically_normal();
    auto base       = path.has_filename() ? path : path.parent_path();
    const auto stem = base.replace_extension().string();
    if ((options.spheres != 0U) && options.pressure_output.empty()) { options.pressure_output = stem + "-pressure.csv"; }
    if (options.width && options.radial_output.empty()) { options.radial_output = stem + "-radial.csv"; }
    return options;
  }

  struct Outputs {
    std::unique_ptr<bocp::Output> mean, counts, pressure;

    void open(const Options& options) {
      std::vector<std::string> paths{options.input};
      for (const auto& path : {options.radial_output, options.counts_output, options.pressure_output}) {
        if (path.empty()) { continue; }
        for (const auto& existing : paths) { bocp::require_distinct_paths(path, existing); }
        bocp::Output::check_path(path, options.overwrite);
        paths.push_back(path);
      }
      if (options.width) {
        mean = std::make_unique<bocp::Output>(options.radial_output, options.overwrite);
        mean->write("r_lo,r_hi,f_p,f_c\n");
      }
      if (!options.counts_output.empty()) {
        counts = std::make_unique<bocp::Output>(options.counts_output, options.overwrite);
        counts->write("step,r_lo,r_hi,n_p,n_c\n");
      }
      if (options.spheres != 0U) {
        pressure = std::make_unique<bocp::Output>(options.pressure_output, options.overwrite);
        std::ostringstream header;
        header << "step";
        for (std::size_t s = 0; s < options.spheres; ++s) { header << ",p" << s; }
        pressure->write(header.str() + '\n');
      }
    }

    void write_counts(const std::uint64_t step, const bocp::RadialGrid& grid, const bocp::ShellCounts& histogram) const {
      std::ostringstream rows;
      rows << std::setprecision(17);
      const auto end = grid.extent(histogram);
      for (std::size_t i = 0; i < end; ++i) {
        rows << step << ',' << grid.edge(i) << ',' << grid.edge(i + 1) << ',' << histogram.pair[i] << ',' << histogram.center[i] << '\n';
      }
      counts->write(rows.str());
    }
    void write_mean(const std::size_t frames, const bocp::RadialGrid& grid, const bocp::ShellCounts& totals) const {
      std::ostringstream rows;
      rows << std::setprecision(17);
      const auto end = grid.extent(totals);
      for (std::size_t i = 0; i < end; ++i) {
        const double a = grid.edge(i), b = grid.edge(i + 1);
        const double denominator = static_cast<double>(frames) * (b - a) * (b * b + b * a + a * a);
        rows << a << ',' << b << ',' << static_cast<double>(totals.pair[i]) / denominator << ','
             << static_cast<double>(totals.center[i]) / denominator << '\n';
      }
      mean->write(rows.str());
    }
    void write_pressures(const std::uint64_t step, const std::vector<double>& values) const {
      std::ostringstream row;
      row << std::setprecision(17) << step;
      for (const auto value : values) { row << ',' << value; }
      pressure->write(row.str() + '\n');
    }
    void close() {
      for (const auto* file : {&mean, &counts, &pressure}) {
        if (*file) { (*file)->close(); }
      }
    }
  };

  // Each batch contains one frame per active rank. Only per-frame outputs travel
  // to the writer. Mean-only analysis reduces its histograms once at the end.
  template <class T>
  void to_writer(std::vector<T>& values, const MPI_Datatype type, const int source, const int rank) {
    if (source == 0) { return; }
    const int count = static_cast<int>(values.size());
    if (rank == source) {
      bocp::mpi_check(MPI_Send(values.data(), count, type, 0, 0, MPI_COMM_WORLD), "MPI_Send(frame result)");
    } else if (rank == 0) {
      bocp::mpi_check(MPI_Recv(values.data(), count, type, source, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE), "MPI_Recv(frame result)");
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
    const auto n = reader.particles();
    std::optional<bocp::RadialGrid> grid;
    if (options.width) {
      grid.emplace(reader.radius(), *options.width);
      if (frames.size() > std::numeric_limits<std::uint64_t>::max() / n) { throw std::overflow_error("Radial count overflow"); }
    }
    const std::size_t bins = grid ? grid->size() : 0;
    bocp::ShellCounts totals(bins), histogram(bins);
    const auto spheres = bocp::make_pressure_spheres(reader.radius(), options.spheres);
    std::vector<double> pressures(spheres.size());
    bocp::State state((options.spheres != 0U) ? n : 0);
    if (options.spheres == 0U) { state.position = bocp::Vectors(n); }
    Outputs output;
    if (rank == 0) { output.open(options); }
    for (std::size_t batch = 0; batch < frames.size(); batch += ranks) {
      const int active = static_cast<int>(std::min<std::size_t>(frames.size() - batch, ranks));
      if (rank < active) {
        const auto frame    = frames[batch + rank];
        const bool pressure = (options.spheres != 0U) && reader.phases()[frame] == 1;
        reader.read(frame, state.position, pressure ? &state.velocity : nullptr, pressure ? &state.force : nullptr);
        if (grid) {
          histogram = grid->histogram(state.position);
          for (std::size_t i = 0; i < bins; ++i) {
            totals.pair[i]   += histogram.pair[i];
            totals.center[i] += histogram.center[i];
          }
        }
        if (pressure) { pressures = bocp::sphere_pressures(state, spheres); }
      }
      if (!options.counts_output.empty() || (options.spheres != 0U)) {
        for (int source = 0; source < active; ++source) {
          if (rank != 0 && rank != source) { continue; }
          const auto frame = frames[batch + source];
          const auto step  = reader.steps()[frame];
          if (!options.counts_output.empty()) {
            to_writer(histogram.pair, MPI_UINT64_T, source, rank);
            to_writer(histogram.center, MPI_UINT64_T, source, rank);
            if (rank == 0) { output.write_counts(step, *grid, histogram); }
          }
          if ((options.spheres != 0U) && reader.phases()[frame] == 1) {
            to_writer(pressures, MPI_DOUBLE, source, rank);
            if (rank == 0) { output.write_pressures(step, pressures); }
          }
        }
      }
    }
    if (grid) {
      for (auto* values : {&totals.pair, &totals.center}) {
        bocp::mpi_check(MPI_Reduce(rank == 0 ? MPI_IN_PLACE : values->data(), rank == 0 ? values->data() : nullptr, static_cast<int>(bins),
                                   MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD),
                        "MPI_Reduce(shell counts)");
      }
      if (rank == 0) { output.write_mean(frames.size(), *grid, totals); }
    }
    if (rank == 0) { output.close(); }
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
