#pragma once

#include "build_options.hpp"
#include "core.hpp"

#include <cstddef>
#include <mpi.h>
#include <utility>
#include <vector>

namespace bocp {

  void mpi_check(const int result, const char* operation);
  // The MPI call is evaluated before this wrapper, even when checking is off.
  inline void mpi_check_hot(const int result, const char* operation) noexcept(!check_mpi_hot) {    // NOLINT(bugprone-exception-escape)
    if constexpr (check_mpi_hot) { mpi_check(result, operation); }                                 // cppcheck-suppress throwInNoexceptFunction
  }
  std::pair<std::size_t, std::size_t> tile_coordinates(std::size_t index, std::size_t blocks) noexcept(true);

  class ForceCalculator {
   public:
    static constexpr std::size_t tile_size = 256;
    ForceCalculator(std::size_t n, MPI_Comm communicator, int threads);
    // Updates all forces, including the background. Returns TOTAL pair energy
    // if requested, and zero otherwise. All ranks must call with the same flag.
    double evaluate(State& state, bool energy);
    [[nodiscard]] double last_seconds() const { return last_seconds_; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept(true);

   private:
    template <bool Energy>
    double compute(State& state);
    std::size_t n_;
    MPI_Comm communicator_;
    int rank_{}, ranks_{}, threads_{};
    std::vector<Vectors> scratch_;
    std::vector<double> energies_;
    double last_seconds_{};
  };

}    // namespace bocp
