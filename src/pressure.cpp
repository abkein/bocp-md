#include "pressure.hpp"
#include "build_options.hpp"
#include "core.hpp"
#include "radial.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <vector>

namespace bocp {
  std::vector<PressureSphere> make_pressure_spheres(const double radius, const std::size_t count) {
    if (!(radius > 0) || count > static_cast<std::size_t>(INT_MAX)) {
      throw std::invalid_argument("Pressure spheres require positive radius and at most INT_MAX spheres");
    }
    if (count == 0) { return {}; }
    const auto grid = density_grid(radius, count);
    std::vector<PressureSphere> spheres;
    spheres.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const double fraction = static_cast<double>(count - i) / static_cast<double>(count);
      const double r        = grid.edges[count - i];
      spheres.push_back({.radius_fraction = fraction, .radius_squared = r * r, .volume = (4.0 * std::numbers::pi / 3.0) * r * r * r});
    }
    return spheres;
  }

  std::size_t innermost_pressure_sphere(const Vec3& position, const std::span<const PressureSphere> spheres) noexcept(true) {
    const auto last  = spheres.size() - 1;
    const auto shell = enclosing_shell(dot(position, position), spheres.size(), [&](const std::size_t bin) noexcept(true) {
      return spheres[last - bin].radius_squared;
    });
    return last - shell;
  }

  std::vector<double> sphere_pressures(const State& state, const std::span<const PressureSphere> spheres) {
    std::vector<double> pressures(spheres.size());
    if (spheres.empty()) { return pressures; }

    struct Member {
      std::size_t ion, sphere;
    };
    std::vector<Member> interior;
    std::vector<Sum> bins(spheres.size());
    Sum full;
    for (std::size_t i = 0; i < state.position.size(); ++i) {
      const auto p = state.position.get(i), v = state.velocity.get(i);
      const double v2 = dot(v, v);
      full.add(v2 + dot(p, state.force.get(i)));
      const auto inner = innermost_pressure_sphere(p, spheres);
      if (inner > 0) {
        interior.push_back({.ion = i, .sphere = inner});
        bins[inner].add(v2 - dot(p, p));
      }
    }
    pressures[0] = full.value() / (3.0 * spheres[0].volume);
    if (interior.size() > 1) {
      // Bucket from the outer interior shell towards the center. For a < b,
      // the outer ion a then determines the shared sphere for the entire row.
      const auto count = interior.size();
      std::vector<std::size_t> next(spheres.size());
      for (const auto& member : interior) { ++next[member.sphere]; }
      std::exclusive_scan(next.begin(), next.end(), next.begin(), std::size_t{0});
      Vectors packed(count);
      std::vector<std::size_t> shell(count);
      for (const auto& member : interior) {
        const auto dest = next[member.sphere]++;
        packed.set(dest, state.position.get(member.ion));
        shell[dest] = member.sphere;
      }
      const auto* px    = packed.x();
      const auto* py    = packed.y();
      const auto* pz    = packed.z();
      const int threads = std::min(omp_get_max_threads(), static_cast<int>(count));
      std::vector<std::vector<Sum>> pair_bins(threads, std::vector<Sum>(spheres.size()));
      int invalid = 0;
      #pragma omp parallel for default(none) shared(pair_bins, shell) firstprivate(px, py, pz, count) num_threads(threads) schedule(static, 1) \
          reduction(| : invalid)
      for (std::size_t a = 0; a < count; ++a) {
        auto& bin      = pair_bins[omp_get_thread_num()][shell[a]];
        const double x = px[a], y = py[a], z = pz[a];
        constexpr std::size_t block_size = 128;
        for (auto begin = a + 1; begin < count; begin += block_size) {
          const auto end      = std::min(count, begin + block_size);
          double block_energy = 0.0;
          int bad_pair        = 0;
          #pragma omp simd reduction(+ : block_energy) reduction(| : bad_pair)
          for (auto b = begin; b < end; ++b) {
            const double dx = x - px[b], dy = y - py[b], dz = z - pz[b];
            const double r2       = dx * dx + dy * dy + dz * dz;
            bad_pair             |= static_cast<int>(!(r2 > 0.0));
            const double safe_r2  = r2 > 0.0 ? r2 : 1.0;
            block_energy         += 1.0 / std::sqrt(safe_r2);
          }
          bin.add(block_energy);
          invalid |= bad_pair;
        }
      }
      if (invalid != 0) { throw std::runtime_error("Coincident ions in trajectory"); }
      for (const auto& local : pair_bins) {
        for (std::size_t s = 1; s < spheres.size(); ++s) { bins[s].add(local[s].value()); }
      }
    }
    Sum enclosed;
    for (std::size_t s = spheres.size(); s-- > 1;) {
      enclosed.add(bins[s].value());
      pressures[s] = enclosed.value() / (3.0 * spheres[s].volume);
    }
    if (!std::ranges::all_of(pressures, finite_binary64)) { throw std::runtime_error("Nonfinite sphere pressure"); }
    return pressures;
  }
}    // namespace bocp
