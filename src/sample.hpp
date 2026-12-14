#pragma once

#include "build_options.hpp"
#include "core.hpp"

#include <array>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace bocp {
  inline constexpr std::array<const char*, 8> observable_names{
      "temperature",           "kinetic_per_ion", "pair_per_ion", "background_per_ion", "background_self_per_ion",
      "electrostatic_per_ion", "total_per_ion",   "pressure"};
  inline std::string sample_columns() {
    std::string columns = "phase,step,phase_step,time";
    for (const auto* name : observable_names) {
      columns += ',';
      columns += name;
    }
    return columns;
  }

  inline std::string sample_row(const std::string_view phase, const std::uint64_t step, const std::uint64_t phase_step, const double time,
                                const Observables::Values& values, const std::optional<double> elapsed = std::nullopt) {
    std::ostringstream row;
    row << std::setprecision(17) << phase << ',' << step << ',' << phase_step << ',' << time;
    for (const double value : values) {
      if (!finite_or_unchecked(value)) { throw std::runtime_error("Nonfinite observable"); }
      row << ',' << value;
    }
    if (elapsed) { row << ',' << *elapsed; }
    row << '\n';
    return row.str();
  }
}    // namespace bocp
