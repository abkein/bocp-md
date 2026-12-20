#include "analysis_writer.hpp"
#include "build_options.hpp"

#include <array>
#include <hdf5.h>
#include <limits>
#include <map>
#include <stdexcept>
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
      ~Handle() {
        if (id_ >= 0) { close_(id_); }
      }
      operator hid_t() const noexcept(true) { return id_; }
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
        const Handle attr(H5Acreate2(location, name.c_str(), datatype, space, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
        check(H5Awrite(attr, datatype, ptr), "write attribute");
      };
      std::visit(
          [&]<class T>(const T& v) {
            if constexpr (std::is_same_v<T, std::string>) {
              const Handle str(H5Tcopy(H5T_C_S1), H5Tclose);
              check(H5Tset_size(str, H5T_VARIABLE), "string size");
              check(H5Tset_cset(str, H5T_CSET_UTF8), "string encoding");
              const char* text = v.c_str();
              write(str, &text);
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
      Handle dataset(H5Dcreate2(location, name, type<T>(), space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
      check(H5Dwrite(dataset, type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), "write vector");
      dataset.close();
    }

    struct Series {
      Handle space, memory, dataset;
      std::array<hsize_t, 2> count;
      hid_t datatype;
      Series(const hid_t file, const std::string& name, const hid_t dtype, const hsize_t frames, const hsize_t columns) :
          space(H5Screate_simple(columns == 0 ? 1 : 2, std::array<hsize_t, 2>{frames, columns}.data(), nullptr), H5Sclose),
          memory(H5Screate_simple(1, std::array<hsize_t, 1>{columns == 0 ? 1 : columns}.data(), nullptr), H5Sclose),
          dataset(H5Dcreate2(file, name.c_str(), dtype, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose), count{1, columns}, datatype(dtype) {
      }
      void write(const hsize_t row, const void* data) const {
        const hsize_t offset[]{row, 0};
        check(H5Sselect_hyperslab(space, H5S_SELECT_SET, offset, nullptr, count.data(), nullptr), "select frame");
        check(H5Dwrite(dataset, datatype, memory, space, H5P_DEFAULT, data), "write frame");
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
      series.try_emplace(path, handle, path, datatype, frames, columns);
    }
    void write(const std::string& path, const void* data) const { series.at(path).write(row, data); }
  };

  AnalysisWriter::~AnalysisWriter() = default;

  AnalysisWriter::AnalysisWriter(const std::string& path, const bool overwrite, const Attributes& attributes, const ProfileGrids& grids,
                                 const std::span<const PressureSphere> spheres, const bool whole_system, const std::size_t frames) :
      file_(std::make_unique<File>(path, overwrite, frames)) {
    auto& file = *file_;
    attribute(file.handle, "analysis_schema", analysis_schema);
    attribute(file.handle, "frames", static_cast<std::uint64_t>(frames));
    for (const auto& [key, value] : attributes) { attribute(file.handle, key, value); }
    file.define("step", H5T_NATIVE_UINT64);
    file.define("phase", H5T_NATIVE_UINT8);
    if (whole_system) {
      const auto system = group(file.handle, "whole_system");
      file.define("whole_system/phase_step", H5T_NATIVE_UINT64);
      file.define("whole_system/time", H5T_NATIVE_DOUBLE);
      for (const auto* name : observable_names) { file.define(std::string("whole_system/") + name, H5T_NATIVE_DOUBLE); }
    }
    if (!spheres.empty()) {
      const auto pressure = group(file.handle, "spheres");
      std::vector<double> radii;
      for (const auto& sphere : spheres) { radii.push_back(grids.radius * sphere.radius_fraction); }
      vector_dataset(pressure, "radii", radii);
      file.unavailable.assign(spheres.size(), std::numeric_limits<double>::quiet_NaN());
      for (const auto& [name, field] : sphere_fields) { file.define(std::string("spheres/") + name, H5T_NATIVE_DOUBLE, spheres.size()); }
    }
    const auto profile = [&](const char* name, const RadialGrid& grid) {
      auto g = group(file.handle, name);
      attribute(g, "dr", grid.dr);
      vector_dataset(g, "bin_edges", grid.edges);
      return g;
    };
    if (grids.fp.bins()) {
      profile("f_p", grids.fp);
      file.define("f_p/counts", H5T_NATIVE_UINT64, grids.fp.bins());
    }
    if (grids.fc.bins()) {
      profile("f_c", grids.fc);
      file.define("f_c/counts", H5T_NATIVE_UINT64, grids.fc.bins());
    }
    if (grids.g.bins()) {
      const auto g    = profile("g", grids.g);
      const bool core = grids.mode == ReferenceMode::core;
      attribute(g, "mode", std::string(core ? "core" : "border"));
      attribute(g, "s_max", grids.g.edges.back());
      if (core) { attribute(g, "core_radius", grids.core_radius); }
      file.define("g/cab", H5T_NATIVE_UINT64, grids.g.bins());
      file.define("g/mab", H5T_NATIVE_UINT64, grids.g.bins());
    }
  }

  void AnalysisWriter::write(const std::uint64_t step, const std::uint8_t phase, const ProfileCounts& counts, const SpherePressures& spheres,
                             const FrameSample* sample, const Observables::Values& values) {
    auto& file = *file_;
    file.write("step", &step);
    file.write("phase", &phase);
    if (!counts.fp.empty()) { file.write("f_p/counts", counts.fp.data()); }
    if (!counts.fc.empty()) { file.write("f_c/counts", counts.fc.data()); }
    if (!counts.cab.empty()) {
      file.write("g/cab", counts.cab.data());
      file.write("g/mab", counts.mab.data());
    }
    if (!spheres.pressure.empty()) {
      for (const auto& [name, field] : sphere_fields) {
        file.write(std::string("spheres/") + name, phase == 1 ? (spheres.*field).data() : file.unavailable.data());
      }
    }
    if (sample) {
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
    if (!totals.fp.empty()) { vector_dataset(file.handle, "f_p/values", normalized_profile(grids.fp, totals.fp, file.frames)); }
    if (!totals.fc.empty()) { vector_dataset(file.handle, "f_c/values", normalized_profile(grids.fc, totals.fc, file.frames)); }
    if (!totals.cab.empty()) {
      vector_dataset(file.handle, "g/cab_total", totals.cab);
      vector_dataset(file.handle, "g/mab_total", totals.mab);
      vector_dataset(file.handle, "g/values", normalized_profile(grids.g, totals.cab, file.frames, totals.mab));
    }
    for (auto& [key, series] : file.series) { series.dataset.close(); }
    file.handle.close();
  }
}    // namespace bocp
