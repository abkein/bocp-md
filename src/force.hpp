#pragma once

#include "build_options.hpp"
#include "core.hpp"
#include "pressure.hpp"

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
    ForceCalculator(const std::size_t n, MPI_Comm communicator, const int threads, const std::size_t pressure_count = 0);
    // Updates all forces, including the background. Returns TOTAL pair energy
    // if requested, and zero otherwise. Pressure accumulation additionally
    // requires pressure=true. All ranks must use the same flags.
    double evaluate(State& state, const bool energy, const bool pressure = true);
    [[nodiscard]] double last_seconds() const { return last_seconds_; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept(true);
    [[nodiscard]] const std::vector<PressureSphere>& pressure_spheres() const noexcept(true) { return pressure_spheres_; }
    // Cached at the most recent energy=true, pressure=true evaluation.
    [[nodiscard]] const std::vector<double>& pressure_pair_energies() const noexcept(true) { return pressure_pairs_; }

   private:
    template <bool Energy, bool Pressure>
    double compute(State& state);
    std::size_t n_;
    MPI_Comm communicator_;
    int rank_{}, ranks_{}, threads_{};
    std::vector<Vectors> scratch_;
    std::vector<double> energies_;
    std::vector<PressureSphere> pressure_spheres_;
    std::vector<std::size_t> innermost_;
    std::vector<std::vector<Sum>> pressure_bins_;
    std::vector<double> pressure_pairs_;
    double last_seconds_{};
  };

}    // namespace bocp
