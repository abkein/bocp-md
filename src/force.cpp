#include "force.hpp"
#include "build_options.hpp"
#include "core.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <mpi.h>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bocp {

  void mpi_check(const int result, const char* operation) {
    if (result == MPI_SUCCESS) { return; }
    std::array<char, MPI_MAX_ERROR_STRING> message{};
    // char message[MPI_MAX_ERROR_STRING];
    int length = 0;
    MPI_Error_string(result, message.data(), &length);
    throw std::runtime_error(std::string(operation) + ": " + std::string(message.data(), length));
  }

  std::pair<std::size_t, std::size_t> tile_coordinates(const std::size_t index, const std::size_t blocks) noexcept(true) {
    const auto prefix = [blocks](std::size_t row) {
      return row * (2 * blocks - row + 1) / 2;
    };
    std::size_t low = 0, high = blocks;
    while (low + 1 < high) {
      const auto middle = low + (high - low) / 2;
      if (prefix(middle) <= index) {
        low = middle;
      } else {
        high = middle;
      }
    }
    return {low, low + index - prefix(low)};
  }

  ForceCalculator::ForceCalculator(const std::size_t n, MPI_Comm communicator, const int threads) :
      n_(n), communicator_(communicator), threads_(threads) {
    if (n == 0 || n > static_cast<std::size_t>(INT_MAX / 3) || threads < 1) { throw std::invalid_argument("Unsupported particle or thread count"); }
    mpi_check(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
    mpi_check(MPI_Comm_size(communicator_, &ranks_), "MPI_Comm_size");
    scratch_.reserve(threads);
    for (int t = 0; t < threads; ++t) { scratch_.emplace_back(n); }
    energies_.resize(threads);
  }

  std::size_t ForceCalculator::scratch_bytes() const noexcept(true) {
    return 3 * n_ * sizeof(double) * static_cast<std::size_t>(threads_);
  }

  template <bool Energy>
  double ForceCalculator::compute(State& state) {
    const double start = MPI_Wtime();
    // Name the data used by OpenMP regions explicitly instead of implicitly
    // accessing the calculator through this.
    const auto n      = n_;
    const int threads = threads_, rank = rank_, ranks = ranks_;
    auto& scratch          = scratch_;
    auto& energies         = energies_;
    const auto blocks      = (n + tile_size - 1) / tile_size;
    const auto tiles       = blocks * (blocks + 1) / 2;
    const auto local_tiles = std::cmp_greater(tiles, rank) ? (tiles - 1 - rank) / ranks + 1 : 0;
    const auto* px         = state.position.x();
    const auto* py         = state.position.y();
    const auto* pz         = state.position.z();
    int invalid            = 0;
    std::ranges::fill(energies.begin(), energies.end(), 0.0);
    // Clear even unused buffers if an OpenMP runtime supplies fewer threads.
    #pragma omp parallel for default(none) shared(scratch) firstprivate(threads) num_threads(threads) schedule(static)
    for (int t = 0; t < threads; ++t) { std::fill(scratch[t].data().begin(), scratch[t].data().end(), 0.0); }

    #pragma omp parallel default(none) shared(scratch, energies) firstprivate(n, rank, ranks, blocks, local_tiles, px, py, pz) num_threads(threads) \
        reduction(| : invalid)
    {
      const int thread = omp_get_thread_num();
      auto* fx         = scratch[thread].x();
      auto* fy         = scratch[thread].y();
      auto* fz         = scratch[thread].z();
      Sum energy;    //NOLINT(misc-const-correctness)

      #pragma omp for schedule(static)
      for (std::size_t local = 0; local < local_tiles; ++local) {
        const auto [row, column] = tile_coordinates(rank + local * ranks, blocks);
        const auto i_end         = std::min<std::size_t>((row + 1) * tile_size, n);
        const auto j_end         = std::min<std::size_t>((column + 1) * tile_size, n);
        for (auto i = row * tile_size; i < i_end; ++i) {
          const auto j_start = row == column ? i + 1 : column * tile_size;
          double sx = 0.0, sy = 0.0, sz = 0.0, e = 0.0;
          int bad_pair = 0;

          // Each j belongs to a different buffer element. SIMD reductions
          // affect only this short row; energy rows are summed with compensation.
          #pragma omp simd reduction(+ : sx, sy, sz, e) reduction(| : bad_pair)
          for (auto j = j_start; j < j_end; ++j) {
            const double dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j];
            const double r2  = dx * dx + dy * dy + dz * dz;
            bad_pair        |= static_cast<int>(!(r2 > 0.0)) | static_cast<int>(!finite_or_unchecked(r2));
            // This selection keeps the loop vectorizable even without
            // masked SIMD instructions. An invalid pair aborts the whole
            // evaluation below; the substitute is never a softened force.
            const double safe_r2  = r2 > 0.0 ? r2 : 1.0;
            const double inverse  = 1.0 / std::sqrt(safe_r2);
            const double inverse3 = inverse * inverse * inverse;
            const double x = dx * inverse3, y = dy * inverse3, z = dz * inverse3;
            sx    += x;
            sy    += y;
            sz    += z;
            fx[j] -= x;
            fy[j] -= y;
            fz[j] -= z;
            if constexpr (Energy) { e += inverse; }
          }
          fx[i] += sx;
          fy[i] += sy;
          fz[i] += sz;
          if constexpr (Energy) { energy.add(e); }
          invalid |= bad_pair;
        }
      }
      if constexpr (Energy) { energies[thread] = energy.value(); }
    }
    auto& force = state.force.data();

    #pragma omp parallel for default(none) shared(scratch, force) firstprivate(n, threads) num_threads(threads) schedule(static) \
        reduction(| : invalid)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(3 * n); ++k) {    // NOLINT(modernize-use-integer-sign-comparison)
      double sum = 0.0;
      for (int t = 0; t < threads; ++t) { sum += scratch[t].data()[k]; }    // cppcheck-suppress useStlAlgorithm
      force[k] = sum;
      if (!finite_or_unchecked(sum)) { invalid = 1; }
    }
    int any_invalid = 0;
    mpi_check_hot(MPI_Allreduce(&invalid, &any_invalid, 1, MPI_INT, MPI_MAX, communicator_), "MPI_Allreduce(force validity)");
    if (any_invalid) { throw std::runtime_error("Coincident particles or nonfinite Coulomb force; reduce timestep"); }
    mpi_check_hot(MPI_Allreduce(MPI_IN_PLACE, force.data(), static_cast<int>(force.size()), MPI_DOUBLE, MPI_SUM, communicator_),
                  "MPI_Allreduce(forces)");

    #pragma omp parallel for default(none) shared(force, state) firstprivate(n) num_threads(threads) schedule(static) reduction(| : invalid)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(3 * n); ++k) {    // NOLINT(modernize-use-integer-sign-comparison)
      force[k] -= state.position.data()[k];
      if (!finite_or_unchecked(force[k])) { invalid = 1; }
    }
    if (invalid) { throw std::runtime_error("Nonfinite total force"); }
    double pair_energy = 0.0;    //NOLINT(misc-const-correctness)
    if constexpr (Energy) {
      Sum local_energy;
      for (double const e : energies) { local_energy.add(e); }
      const double local = local_energy.value();
      // Rank contributions are small metadata; gather them to all ranks so
      // that their final sum also uses compensated accumulation.
      std::vector<double> rank_energies(ranks);
      mpi_check_hot(MPI_Allgather(&local, 1, MPI_DOUBLE, rank_energies.data(), 1, MPI_DOUBLE, communicator_), "MPI_Allgather(energies)");
      Sum total;
      for (double const e : rank_energies) { total.add(e); }
      pair_energy = total.value();
      if (!finite_or_unchecked(pair_energy)) { throw std::runtime_error("Nonfinite pair energy"); }
    }
    last_seconds_ = MPI_Wtime() - start;
    return pair_energy;
  }

  double ForceCalculator::evaluate(State& state, const bool energy) {
    if (state.position.size() != n_ || state.velocity.size() != n_ || state.force.size() != n_) {
      throw std::invalid_argument("Force calculator and particle state sizes differ");
    }
    return energy ? compute<true>(state) : compute<false>(state);
  }

}    // namespace bocp
