#include "analysis_writer.hpp"
#include "build_options.hpp"
#include "core.hpp"
#include "ik.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "schema.hpp"
#include "trajectory_reader.hpp"

#include <adios2/common/ADIOSBaseTypes.h>
#include <adios2/common/ADIOSTypes.h>
#include <adios2/cxx/ADIOS.h>
#include <adios2/cxx/Engine.h>
#include <adios2/cxx/IO.h>
#include <adios2/cxx/Variable.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mpi.h>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace bocp {
  namespace {
    constexpr std::uint32_t analysis_schema = 2;

    template <class T>
    struct Series {
      adios2::Variable<T> variable;
      std::size_t columns;
      std::vector<T> buffer;

      void write(adios2::Engine& engine, const std::size_t start, const std::size_t rows) {
        if (buffer.size() != rows * std::max<std::size_t>(1, columns)) { throw std::runtime_error("Incomplete analysis block"); }
        if (rows == 0) { return; }
        if (columns == 0) {
          variable.SetSelection({{start}, {rows}});
        } else {
          variable.SetSelection({{start, 0}, {rows, columns}});
        }
        engine.Put(variable, buffer.data(), adios2::Mode::Sync);
        buffer.clear();
      }
    };
  }    // namespace

  struct AnalysisWriter::File {
    adios2::ADIOS adios{MPI_COMM_WORLD};
    adios2::IO io = adios.DeclareIO("analysis");
    adios2::Engine engine;
    std::map<std::string, std::variant<Series<std::uint8_t>, Series<std::uint64_t>, Series<double>>> series;
    std::size_t frames, row_bytes{};
    bool root;
    std::vector<double> unavailable;

    File(const std::size_t size, const int rank) : frames(size), root(rank == 0) { io.SetEngine("BP5"); }

    template <class T>
    void define(const std::string& name, const std::size_t columns = 0) {
      adios2::Dims shape{frames};
      if (columns != 0) { shape.push_back(columns); }
      series.emplace(name, Series<T>{io.DefineVariable<T>(name, shape), columns, {}});
      row_bytes += sizeof(T) * std::max<std::size_t>(1, columns);
    }

    template <class T>
    void append(const std::string& name, const T value) {
      std::get<Series<T>>(series.at(name)).buffer.push_back(value);
    }

    template <class T>
    void append(const std::string& name, const std::vector<T>& values) {
      auto& buffer = std::get<Series<T>>(series.at(name)).buffer;
      buffer.insert(buffer.end(), values.begin(), values.end());
    }

    template <class T>
    void vector(const std::string& name, const std::vector<T>& values) {
      if (!root) { return; }
      const auto n  = values.size();
      auto variable = io.DefineVariable<T>(name, {n}, {0}, {n}, adios2::ConstantDims);
      engine.Put(variable, values.data(), adios2::Mode::Sync);
    }
  };

  AnalysisWriter::~AnalysisWriter() = default;

  AnalysisWriter::AnalysisWriter(const std::string& path, const int rank, const Attributes& attributes, const ProfileGrids& grids,
                                 const std::span<const PressureSphere> spheres, const IKGrid& ik, const bool whole_system, const std::size_t frames) :
      file_(std::make_unique<File>(frames, rank)) {
    auto& file = *file_;
    auto& io   = file.io;
    io.DefineAttribute("analysis_schema", analysis_schema);
    io.DefineAttribute("frames", static_cast<std::uint64_t>(frames));
    for (const auto& [key, value] : attributes) {
      std::visit(
          [&](const auto& scalar) {
            io.DefineAttribute(key, scalar);
          },
          value);
    }
    file.engine = io.Open(path, adios2::Mode::Write);
    file.engine.BeginStep();
    file.define<std::uint64_t>("step");
    file.define<std::uint8_t>("phase");
    if (whole_system) {
      file.define<std::uint64_t>("whole_system/phase_step");
      file.define<double>("whole_system/time");
      for (const auto* name : observable_names) { file.define<double>(std::string("whole_system/") + name); }
    }
    if (!spheres.empty()) {
      std::vector<double> radii;
      for (const auto& sphere : spheres) { radii.push_back(grids.radius * sphere.radius_fraction); }
      file.vector("spheres/radii", radii);
      file.unavailable.assign(spheres.size(), std::numeric_limits<double>::quiet_NaN());
      for (const auto& [name, field] : sphere_fields) { file.define<double>(std::string("spheres/") + name, spheres.size()); }
    }
    const auto profile = [&](const std::string& name, const RadialGrid& grid) {
      io.DefineAttribute(name + "/dr", grid.dr);
      file.vector(name + "/bin_edges", grid.edges);
    };
    if (ik.radial.bins() != 0U) {
      profile("ik", ik.radial);
      const bool accelerated = ik.algorithm == IKAlgorithm::accelerated;
      io.DefineAttribute("ik/algorithm", std::string(accelerated ? "accelerated" : "direct"));
      if (accelerated) { io.DefineAttribute("ik/chebyshev_terms", static_cast<std::uint32_t>(ik_terms)); }
      file.vector("ik/shell_volumes", ik.volumes);
      for (const auto& [name, field] : ik_fields) { file.define<double>(std::string("ik/") + name, ik.radial.bins()); }
    }
    if (grids.fp.bins() != 0U) {
      profile("f_p", grids.fp);
      file.define<std::uint64_t>("f_p/counts", grids.fp.bins());
    }
    if (grids.fc.bins() != 0U) {
      profile("f_c", grids.fc);
      file.define<std::uint64_t>("f_c/counts", grids.fc.bins());
    }
    if (grids.g.bins() != 0U) {
      profile("g", grids.g);
      const bool core = grids.mode == ReferenceMode::core;
      io.DefineAttribute("g/mode", std::string(core ? "core" : "border"));
      io.DefineAttribute("g/s_max", grids.g.edges.back());
      if (core) { io.DefineAttribute("g/core_radius", grids.core_radius); }
      file.define<std::uint64_t>("g/cab", grids.g.bins());
      file.define<std::uint64_t>("g/mab", grids.g.bins());
    }
  }

  std::size_t AnalysisWriter::block_size() const noexcept(true) {
    constexpr std::size_t buffer_bytes = 8UZ * 1024 * 1024;
    return std::max<std::size_t>(1, buffer_bytes / file_->row_bytes);
  }

  void AnalysisWriter::append(const std::uint64_t step, const std::uint8_t phase, const ProfileCounts& counts, const SpherePressures& spheres,
                              const IKPressures& ik, const FrameSample* sample, const Observables::Values& values) {
    auto& file = *file_;
    file.append("step", step);
    file.append("phase", phase);
    if (!counts.fp.empty()) { file.append("f_p/counts", counts.fp); }
    if (!counts.fc.empty()) { file.append("f_c/counts", counts.fc); }
    if (!counts.cab.empty()) {
      file.append("g/cab", counts.cab);
      file.append("g/mab", counts.mab);
    }
    if (!ik.pressure_rr.empty()) {
      for (const auto& [name, field] : ik_fields) { file.append(std::string("ik/") + name, ik.*field); }
    }
    if (!spheres.pressure.empty()) {
      for (const auto& [name, field] : sphere_fields) { file.append(std::string("spheres/") + name, phase == 1 ? spheres.*field : file.unavailable); }
    }
    if (sample != nullptr) {
      file.append("whole_system/phase_step", sample->phase_step);
      file.append("whole_system/time", sample->time);
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!finite_binary64(values[i])) { throw std::runtime_error("Nonfinite whole-system observable"); }
        file.append(std::string("whole_system/") + observable_names[i], values[i]);
      }
    }
  }

  void AnalysisWriter::write_block(const std::size_t start, const std::size_t rows, const bool last) {
    auto& file = *file_;
    for (auto& [name, series] : file.series) {
      std::visit(
          [&](auto& field) {
            field.write(file.engine, start, rows);
          },
          series);
    }
    // Keep a single global frame dimension across all batches. EndStep drains the last batch.
    if (!last) { file.engine.PerformDataWrite(); }
  }

  void AnalysisWriter::finish(const ProfileGrids& grids, const ProfileCounts& totals) {
    auto& file = *file_;
    if (file.root) {
      if (!totals.fp.empty()) { file.vector("f_p/values", normalized_profile(grids.fp, totals.fp, file.frames)); }
      if (!totals.fc.empty()) { file.vector("f_c/values", normalized_profile(grids.fc, totals.fc, file.frames)); }
      if (!totals.cab.empty()) {
        file.vector("g/cab_total", totals.cab);
        file.vector("g/mab_total", totals.mab);
        file.vector("g/values", normalized_profile(grids.g, totals.cab, file.frames, totals.mab));
      }
    }
    file.engine.EndStep();
    file.engine.Close();
  }
}    // namespace bocp
