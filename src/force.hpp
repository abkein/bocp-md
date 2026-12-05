#pragma once

#include "core.hpp"

#include <cstddef>
#include <mpi.h>
#include <utility>
#include <vector>

namespace bocp {

  std::pair<std::size_t, std::size_t> tile_coordinates(std::size_t index, std::size_t blocks) noexcept(true);

  class ForceCalculator {
   public:
    static constexpr std::size_t tile_size = BOCP_FORCE_TILE_SIZE;
    ForceCalculator(const std::size_t n, MPI_Comm communicator, const int threads);
    // Updates all forces, including the background. Returns TOTAL pair energy
    // if requested, and zero otherwise. All ranks must use the same energy flag.
    double evaluate(State& state, const bool energy);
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
