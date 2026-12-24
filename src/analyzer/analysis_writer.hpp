#pragma once

#include "core.hpp"
#include "ik.hpp"
#include "pressure.hpp"
#include "radial.hpp"
#include "schema.hpp"
#include "trajectory_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace bocp {
  class AnalysisWriter {
   public:
    AnalysisWriter(const std::string& path, const int rank, const Attributes& attributes, const ProfileGrids& grids,
                   const std::span<const PressureSphere> spheres, const IKGrid& ik, const bool whole_system, const std::size_t frames);
    ~AnalysisWriter();
    AnalysisWriter(const AnalysisWriter&)            = delete;
    AnalysisWriter(AnalysisWriter&&)                 = delete;
    AnalysisWriter& operator=(const AnalysisWriter&) = delete;
    AnalysisWriter& operator=(AnalysisWriter&&)      = delete;
    [[nodiscard]] std::size_t block_size() const noexcept(true);
    void append(const std::uint64_t step, const std::uint8_t phase, const ProfileCounts& counts, const SpherePressures& spheres,
                const IKPressures& ik, const FrameSample* sample, const Observables::Values& values);
    void write_block(const std::size_t start, const std::size_t rows, const bool last);
    void finish(const ProfileGrids& grids, const ProfileCounts& totals);

   private:
    struct File;
    std::unique_ptr<File> file_;
  };
}    // namespace bocp
