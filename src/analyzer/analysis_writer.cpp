#include "analysis_writer.hpp"
#include "build_options.hpp"
#include "core.hpp"
#include "ik.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "schema.hpp"
#include "trajectory_reader.hpp"

#include <H5Apublic.h>
#include <H5Dpublic.h>
#include <H5Fpublic.h>
#include <H5Gpublic.h>
#include <H5Ipublic.h>
#include <H5Ppublic.h>
#include <H5Spublic.h>
#include <H5Tpublic.h>
#include <H5public.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace bocp {
  namespace {
    constexpr std::uint32_t analysis_schema = 1;

    void check(const herr_t status, const char* operation) {
      if (status < 0) { throw std::runtime_error(std::string("HDF5: ") + operation); }
    }

    // Each HDF5 identifier owns exactly one reference. Explicitly check
    // dataset and file closes on the success path, including delayed I/O errors.
    class Handle {
     public:
      Handle(const hid_t id, herr_t (*close)(hid_t)) : id_(id), close_(close) {
        if (id_ < 0) { throw std::runtime_error("HDF5: cannot create or open object"); }
      }
      Handle(const Handle&)            = delete;
      Handle& operator=(const Handle&) = delete;
      Handle(Handle&& other) noexcept(true) : id_(std::exchange(other.id_, -1)), close_(other.close_) {}
      Handle& operator=(Handle&&) = delete;
      ~Handle() {
        if (id_ >= 0) { close_(id_); }
      }
      [[nodiscard]] hid_t get() const noexcept(true) { return id_; }
      void close() { check(close_(std::exchange(id_, -1)), "close"); }

     private:
      hid_t id_;
      herr_t (*close_)(hid_t);
    };

    template <class T>
    hid_t type() {
      if constexpr (std::is_same_v<T, std::uint8_t>) {
        return H5T_NATIVE_UINT8;
      } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        return H5T_NATIVE_UINT32;
      } else if constexpr (std::is_same_v<T, std::uint64_t>) {
        return H5T_NATIVE_UINT64;
      } else {
        static_assert(std::is_same_v<T, double>);
        return H5T_NATIVE_DOUBLE;
      }
    }

    void attribute(const hid_t location, const std::string& name, const Attribute& value) {
      const Handle space(H5Screate(H5S_SCALAR), H5Sclose);
      const auto write = [&](const hid_t datatype, const void* ptr) {
        const Handle attr(H5Acreate2(location, name.c_str(), datatype, space.get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
        check(H5Awrite(attr.get(), datatype, ptr), "write attribute");
      };
      std::visit(
          [&]<class T>(const T& v) {
            if constexpr (std::is_same_v<T, std::string>) {
              const Handle str(H5Tcopy(H5T_C_S1), H5Tclose);
              check(H5Tset_size(str.get(), H5T_VARIABLE), "string size");
              check(H5Tset_cset(str.get(), H5T_CSET_UTF8), "string encoding");
              const char* text = v.c_str();
              write(str.get(), static_cast<const void*>(&text));
            } else {
              write(type<T>(), &v);
            }
          },
          value);
    }

    Handle group(const hid_t location, const char* name) {
      return {H5Gcreate2(location, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose};
    }

    template <class T>
    void vector_dataset(const hid_t location, const char* name, const std::vector<T>& values) {
      const hsize_t length = values.size();
      const Handle space(H5Screate_simple(1, &length, nullptr), H5Sclose);
      Handle dataset(H5Dcreate2(location, name, type<T>(), space.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
      check(H5Dwrite(dataset.get(), type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), "write vector");
      dataset.close();
    }

    struct Series {
      Handle space, memory, dataset;
      std::array<hsize_t, 2> count;
      hid_t datatype;
      Series(const hid_t file, const std::string& name, const hid_t dtype, const hsize_t frames, const hsize_t columns) :
          space(H5Screate_simple(columns == 0 ? 1 : 2, std::array<hsize_t, 2>{frames, columns}.data(), nullptr), H5Sclose),
          memory(H5Screate_simple(1, std::array<hsize_t, 1>{columns == 0 ? 1 : columns}.data(), nullptr), H5Sclose),
          dataset(H5Dcreate2(file, name.c_str(), dtype, space.get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose), count{1, columns},
          datatype(dtype) {}
      void write(const hsize_t row, const void* data) const {
        const std::array<hsize_t, 2> offset{row, 0};
        check(H5Sselect_hyperslab(space.get(), H5S_SELECT_SET, offset.data(), nullptr, count.data(), nullptr), "select frame");
        check(H5Dwrite(dataset.get(), datatype, memory.get(), space.get(), H5P_DEFAULT, data), "write frame");
      }
    };
  }    // namespace

  struct AnalysisWriter::File {
    Handle handle;
    std::map<std::string, Series> series;
    std::size_t frames, row{};
    std::vector<double> unavailable;

    File(const std::string& path, const bool overwrite, const std::size_t size) :
        handle(H5Fcreate(path.c_str(), overwrite ? H5F_ACC_TRUNC : H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT), H5Fclose), frames(size) {}
    void define(const std::string& path, const hid_t datatype, const std::size_t columns = 0) {
      series.try_emplace(path, handle.get(), path, datatype, frames, columns);
    }
    void write(const std::string& path, const void* data) const { series.at(path).write(row, data); }
  };

  AnalysisWriter::~AnalysisWriter() = default;

  AnalysisWriter::AnalysisWriter(const std::string& path, const bool overwrite, const Attributes& attributes, const ProfileGrids& grids,
                                 const std::span<const PressureSphere> spheres, const IKGrid& ik, const bool whole_system, const std::size_t frames) :
      file_(std::make_unique<File>(path, overwrite, frames)) {
    auto& file = *file_;
    attribute(file.handle.get(), "analysis_schema", analysis_schema);
    attribute(file.handle.get(), "frames", static_cast<std::uint64_t>(frames));
    for (const auto& [key, value] : attributes) { attribute(file.handle.get(), key, value); }
    file.define("step", H5T_NATIVE_UINT64);
    file.define("phase", H5T_NATIVE_UINT8);
    if (whole_system) {
      const auto system = group(file.handle.get(), "whole_system");
      file.define("whole_system/phase_step", H5T_NATIVE_UINT64);
      file.define("whole_system/time", H5T_NATIVE_DOUBLE);
      for (const auto* name : observable_names) { file.define(std::string("whole_system/") + name, H5T_NATIVE_DOUBLE); }
    }
    if (!spheres.empty()) {
      const auto pressure = group(file.handle.get(), "spheres");
      std::vector<double> radii;
      for (const auto& sphere : spheres) { radii.push_back(grids.radius * sphere.radius_fraction); }
      vector_dataset(pressure.get(), "radii", radii);
      file.unavailable.assign(spheres.size(), std::numeric_limits<double>::quiet_NaN());
      for (const auto& [name, field] : sphere_fields) { file.define(std::string("spheres/") + name, H5T_NATIVE_DOUBLE, spheres.size()); }
    }
    const auto profile = [&](const char* name, const RadialGrid& grid) {
      auto g = group(file.handle.get(), name);
      attribute(g.get(), "dr", grid.dr);
      vector_dataset(g.get(), "bin_edges", grid.edges);
      return g;
    };
    if (ik.radial.bins() != 0U) {
      const auto g           = profile("ik", ik.radial);
      const bool accelerated = ik.algorithm == IKAlgorithm::accelerated;
      attribute(g.get(), "algorithm", std::string(accelerated ? "accelerated" : "direct"));
      if (accelerated) { attribute(g.get(), "chebyshev_terms", static_cast<std::uint32_t>(ik_terms)); }
      vector_dataset(g.get(), "shell_volumes", ik.volumes);
      for (const auto& [name, field] : ik_fields) { file.define(std::string("ik/") + name, H5T_NATIVE_DOUBLE, ik.radial.bins()); }
    }
    if (grids.fp.bins() != 0U) {
      profile("f_p", grids.fp);
      file.define("f_p/counts", H5T_NATIVE_UINT64, grids.fp.bins());
    }
    if (grids.fc.bins() != 0U) {
      profile("f_c", grids.fc);
      file.define("f_c/counts", H5T_NATIVE_UINT64, grids.fc.bins());
    }
    if (grids.g.bins() != 0U) {
      const auto g    = profile("g", grids.g);
      const bool core = grids.mode == ReferenceMode::core;
      attribute(g.get(), "mode", std::string(core ? "core" : "border"));
      attribute(g.get(), "s_max", grids.g.edges.back());
      if (core) { attribute(g.get(), "core_radius", grids.core_radius); }
      file.define("g/cab", H5T_NATIVE_UINT64, grids.g.bins());
      file.define("g/mab", H5T_NATIVE_UINT64, grids.g.bins());
    }
  }

  void AnalysisWriter::write(const std::uint64_t step, const std::uint8_t phase, const ProfileCounts& counts, const SpherePressures& spheres,
                             const IKPressures& ik, const FrameSample* sample, const Observables::Values& values) {
    auto& file = *file_;
    file.write("step", &step);
    file.write("phase", &phase);
    if (!counts.fp.empty()) { file.write("f_p/counts", counts.fp.data()); }
    if (!counts.fc.empty()) { file.write("f_c/counts", counts.fc.data()); }
    if (!counts.cab.empty()) {
      file.write("g/cab", counts.cab.data());
      file.write("g/mab", counts.mab.data());
    }
    if (!ik.pressure_rr.empty()) {
      for (const auto& [name, field] : ik_fields) { file.write(std::string("ik/") + name, (ik.*field).data()); }
    }
    if (!spheres.pressure.empty()) {
      for (const auto& [name, field] : sphere_fields) {
        file.write(std::string("spheres/") + name, phase == 1 ? (spheres.*field).data() : file.unavailable.data());
      }
    }
    if (sample != nullptr) {
      file.write("whole_system/phase_step", &sample->phase_step);
      file.write("whole_system/time", &sample->time);
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!finite_binary64(values[i])) { throw std::runtime_error("Nonfinite whole-system observable"); }
        file.write(std::string("whole_system/") + observable_names[i], &values[i]);
      }
    }
    ++file.row;
  }

  void AnalysisWriter::finish(const ProfileGrids& grids, const ProfileCounts& totals) {
    auto& file = *file_;
    if (file.row != file.frames) { throw std::runtime_error("Incomplete analysis"); }
    if (!totals.fp.empty()) { vector_dataset(file.handle.get(), "f_p/values", normalized_profile(grids.fp, totals.fp, file.frames)); }
    if (!totals.fc.empty()) { vector_dataset(file.handle.get(), "f_c/values", normalized_profile(grids.fc, totals.fc, file.frames)); }
    if (!totals.cab.empty()) {
      vector_dataset(file.handle.get(), "g/cab_total", totals.cab);
      vector_dataset(file.handle.get(), "g/mab_total", totals.mab);
      vector_dataset(file.handle.get(), "g/values", normalized_profile(grids.g, totals.cab, file.frames, totals.mab));
    }
    for (auto& [key, series] : file.series) { series.dataset.close(); }
    file.handle.close();
  }
}    // namespace bocp
