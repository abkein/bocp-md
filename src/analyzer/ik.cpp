#include "ik.hpp"
#include "build_options.hpp"
#include "core.hpp"
#include "radial.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace bocp {
  IKGrid::IKGrid(const double radius, const std::size_t shells, const IKAlgorithm method) : algorithm(method), volumes(shells) {
    if (shells == 0) { return; }
    radial = density_grid(radius, shells);
    for (std::size_t k = 0; k < shells; ++k) {
      const double a = radial.edges[k], c = radial.edges[k + 1];
      volumes[k] = (4 * std::numbers::pi / 3) * (c - a) * (c * c + c * a + a * a);
    }
  }

  namespace {
    struct Components {
      Sum rr, tt;
      void add(const double radial, const double tangential) noexcept(true) {
        rr.add(radial);
        tt.add(tangential);
      }
    };

    double chord(const double r, const double b) noexcept(true) {
      return std::sqrt(std::max(0., (r - b) * (r + b)));
    }

    // On a monotone half of the segment, s is distance along the line from
    // closest approach. Integrate b^2/(b^2+s^2) over [a,a+length] without
    // subtracting nearly equal arctangents. The other projection is its complement.
    void integrate(Components& out, const double b, const double a, const double length, const double weight) noexcept(true) {
      if (length <= 0) { return; }
      const double tangents = b == 0 ? 0 : b * std::atan2(b * length, b * b + a * (a + length));
      out.add(weight * std::max(0., length - tangents), 0.5 * weight * tangents);
    }

    Vec3 cross(const Vec3& a, const Vec3& b) noexcept(true) {
      return {.x = a.y * b.z - a.z * b.y, .y = a.z * b.x - a.x * b.z, .z = a.x * b.y - a.y * b.x};
    }

    // A row covers one interval of impact distances b. A branch contributes
    // w T_m(x(b)) on a contiguous range of complete shells. Store just the
    // changes at the two ends of the range, then recover moments by prefix sum.
    using Coefficients = std::array<double, ik_terms>;
    struct Change {
      Coefficients moments{};
      std::int64_t count{};
    };
    struct Partial {
      std::vector<Components> pair;
      std::vector<std::vector<Change>> changes;

      Partial(const std::size_t shells, const std::size_t stride) : pair(shells) {
        for (std::size_t lower = 2 * stride; lower < shells; lower += stride) { changes.emplace_back(shells - lower); }
      }

      void accumulate(const std::size_t group, const std::size_t first, const std::size_t last, const double x, const double weight) noexcept(true) {
        auto& start = changes[group][first];
        auto& stop  = changes[group][last];
        ++start.count;
        --stop.count;
        double current = weight, next = x * weight;
        for (std::size_t m = 0; m < ik_terms; ++m) {
          start.moments[m] += current;
          stop.moments[m]  -= current;
          const double tmp  = 2 * x * next - current;
          current           = next;
          next              = tmp;
        }
      }
    };

    // The branch runs outwards from s=a. The innermost and outermost pieces
    // can be partial. Always integrate these directly, as well as any full
    // shells within one group width of the square-root singularity at r=b.
    void branch(Partial& local, const RadialGrid& grid, const std::size_t stride, const std::size_t impact, const double b, const double weight,
                const double a, const double length, const std::size_t innermost, const std::size_t last) noexcept(true) {
      auto first       = innermost;
      const auto group = impact / stride;
      const auto lower = (group + 2) * stride;
      const auto stop  = b == 0 ? last : std::min(last, std::max(first + 1, lower));
      double covered   = 0;
      for (; first < stop; ++first) {
        const double cut = std::clamp(chord(grid.edges[first + 1], b) - a, covered, length);
        integrate(local.pair[first], b, a + covered, cut - covered, weight);
        covered = cut;
      }
      if (first < last) {
        const double left = grid.edges[group * stride], right = grid.edges[(group + 1) * stride];
        const double x = 2 * (b - left) / (right - left) - 1;
        local.accumulate(group, first - lower, last - lower, x, weight);
        covered = std::clamp(chord(grid.edges[last], b) - a, covered, length);
      }
      integrate(local.pair[last], b, a + covered, length - covered, weight);
    }

    struct Transform {
      Coefficients nodes{};
      std::array<Coefficients, ik_terms> matrix{};
      Transform() noexcept(true) {
        for (std::size_t j = 0; j < ik_terms; ++j) {
          const double theta = (static_cast<double>(j) + 0.5) * std::numbers::pi / ik_terms;
          nodes[j]           = std::cos(theta);
          for (std::size_t m = 0; m < ik_terms; ++m) { matrix[j][m] = (m == 0 ? 1. : 2.) / ik_terms * std::cos(static_cast<double>(m) * theta); }
        }
      }
    };

    // Evaluate the analytic full-shell integral at Chebyshev nodes. Applying
    // the transposed cosine transform to the summed moments lets all pairs
    // in the group share these evaluations. Empty intervals contribute zero.
    void expand(std::vector<Partial>& partials, const RadialGrid& grid, const std::size_t stride, const int threads) {
      const Transform transform;
      const auto groups = partials.front().changes.size();
      #pragma omp parallel for default(none) shared(partials, grid, transform) firstprivate(groups, stride) num_threads(threads) schedule(static, 1)
      for (std::size_t h = 0; h < groups; ++h) {
        auto& bins        = partials[omp_get_thread_num()].pair;
        const double left = grid.edges[h * stride], right = grid.edges[(h + 1) * stride];
        const auto lower = (h + 2) * stride;
        std::array<Sum, ik_terms> active{};
        std::int64_t count = 0;
        for (std::size_t k = lower; k < grid.bins(); ++k) {
          for (const auto& part : partials) {
            const auto& delta  = part.changes[h][k - lower];
            count             += delta.count;
            for (std::size_t m = 0; m < ik_terms; ++m) { active[m].add(delta.moments[m]); }
          }
          if (count == 0) {
            active = {};
            continue;
          }
          for (std::size_t j = 0; j < ik_terms; ++j) {
            double weight = 0;
            for (std::size_t m = 0; m < ik_terms; ++m) { weight += transform.matrix[j][m] * active[m].value(); }
            const double b = left + (right - left) * (1 + transform.nodes[j]) / 2;
            const double a = chord(grid.edges[k], b);
            integrate(bins[k], b, a, chord(grid.edges[k + 1], b) - a, weight);
          }
        }
      }
    }
  }    // namespace

  IKPressures ik_pressures(const Vectors& positions, const Vectors& velocities, const IKGrid& grid) {
    const auto& radial = grid.radial;
    const auto shells = radial.bins(), n = positions.size();
    IKPressures result(shells);
    if (shells == 0 || n == 0) { return result; }
    if (velocities.size() != n) { throw std::invalid_argument("IK velocity count mismatch"); }
    const double radius = radial.edges.back();
    std::vector<std::size_t> shell(n);
    std::vector<Components> kinetic(shells);
    for (std::size_t i = 0; i < n; ++i) {
      const auto p = positions.get(i), v = velocities.get(i);
      const double r2 = dot(p, p), v2 = dot(v, v);
      if (!(r2 <= radius * radius * (1 + 128 * std::numeric_limits<double>::epsilon()))) {
        throw std::runtime_error("IK ion outside reflecting sphere");
      }
      shell[i] = enclosing_shell(r2, shells, [&](const std::size_t k) noexcept(true) {
        const double r = radial.edges[k + 1];
        return r * r;
      });
      // No distinguished radial direction exists at the origin.
      const double pv  = dot(p, v);
      const double vr2 = r2 == 0 ? v2 / 3 : std::min(v2, pv * pv / r2);
      kinetic[shell[i]].add(vr2, (v2 - vr2) / 2);
    }

    // A stride of S puts the first interpolated shell beyond the wall, so the
    // direct path allocates no moment rows. Cap the number of impact groups
    // on fine grids by grouping adjacent shells in the accelerated path.
    constexpr std::size_t max_groups = 512;
    const bool accelerated           = grid.algorithm == IKAlgorithm::accelerated && n > 1;
    const auto stride                = accelerated ? (shells + max_groups - 1) / max_groups : shells;
    const int threads                = std::min(omp_get_max_threads(), static_cast<int>(n));
    std::vector<Partial> partials;
    partials.reserve(threads);
    for (int t = 0; t < threads; ++t) { partials.emplace_back(shells, stride); }
    int invalid = 0;
    #pragma omp parallel for default(none) shared(positions, partials, radial, shell) firstprivate(n, shells, stride) num_threads(threads) \
        schedule(static, 1) reduction(| : invalid)
    for (std::size_t i = 0; i < n; ++i) {
      auto& local  = partials[omp_get_thread_num()];
      const auto p = positions.get(i);
      for (std::size_t j = 0; j < i; ++j) {
        const auto y = positions.get(j), d = p - y;
        const double l2 = dot(d, d), weight = l2 > 0 ? 1 / l2 : 0;
        if (!(l2 > 0) || !finite_binary64(weight)) {
          invalid = 1;
          continue;
        }
        const double length = std::sqrt(l2), b = norm(cross(y, d)) / length;
        const double start = dot(y, d) / length, end = start + length;
        const auto impact = std::min(shells - 1, static_cast<std::size_t>(b / radial.dr));
        if (start >= 0) {
          branch(local, radial, stride, impact, b, weight, start, length, shell[j], shell[i]);
        } else if (end <= 0) {
          branch(local, radial, stride, impact, b, weight, -end, length, shell[i], shell[j]);
        } else {
          // Both ends can lie outside an entire shell that the line visits twice.
          branch(local, radial, stride, impact, b, weight, 0, -start, impact, shell[j]);
          branch(local, radial, stride, impact, b, weight, 0, end, impact, shell[i]);
        }
      }
    }
    if (invalid != 0) { throw std::runtime_error("Coincident ions or invalid pair in IK analysis"); }
    if (accelerated) { expand(partials, radial, stride, threads); }
    for (std::size_t k = 0; k < shells; ++k) {
      Components pair;
      for (const auto& part : partials) { pair.add(part.pair[k].rr.value(), part.pair[k].tt.value()); }
      const double volume   = grid.volumes[k];
      result.kinetic_rr[k]  = kinetic[k].rr.value() / volume;
      result.kinetic_tt[k]  = kinetic[k].tt.value() / volume;
      result.pair_rr[k]     = pair.rr.value() / volume;
      result.pair_tt[k]     = pair.tt.value() / volume;
      result.pressure_rr[k] = result.kinetic_rr[k] + result.pair_rr[k];
      result.pressure_tt[k] = result.kinetic_tt[k] + result.pair_tt[k];
      if (!finite_binary64(result.pressure_rr[k]) || !finite_binary64(result.pressure_tt[k])) { throw std::runtime_error("Nonfinite IK pressure"); }
    }
    return result;
  }
}    // namespace bocp
