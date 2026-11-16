#pragma once

#include <cmath>

namespace bocp {
  // Use the compiler's actual mode, including flags supplied outside CMake.
  #ifdef __FAST_MATH__
  inline constexpr bool fast_math = true;
  #else
  inline constexpr bool fast_math = false;
  #endif
  #ifdef BOCP_CHECK_MPI_HOT
  inline constexpr bool check_mpi_hot = true;
  #else
  inline constexpr bool check_mpi_hot = false;
  #endif

  inline bool finite_or_unchecked(const double value) noexcept(true) {
    if constexpr (fast_math) {
      return true;
    } else {
      return std::isfinite(value);
    }
  }
}    // namespace bocp
