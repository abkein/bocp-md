#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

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

  // Input validation also applies in fast-math builds, where the compiler
  // assumes that floating-point expressions are finite.
  inline bool finite_binary64(const double value) noexcept(true) {
    constexpr std::uint64_t exponent = 0x7ff0000000000000ULL;
    return (std::bit_cast<std::uint64_t>(value) & exponent) != exponent;
  }

  inline bool finite_or_unchecked(const double value) noexcept(true) {
    if constexpr (fast_math) {
      return true;
    } else {
      return std::isfinite(value);
    }
  }
}    // namespace bocp
