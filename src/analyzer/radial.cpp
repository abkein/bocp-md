#include "radial.hpp"
#include "build_options.hpp"
#include "core.hpp"
#include "neighbor_cells.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace bocp {
  RadialGrid width_grid(const double limit, const double dr) {
    if (!(dr > 0) || !(limit > 0) || limit / dr > INT_MAX) { throw std::invalid_argument("Invalid radial width or too many bins"); }
    RadialGrid grid{.dr = dr, .edges = {0.0}};
    const auto bins = static_cast<std::size_t>(std::ceil(limit / dr));
    grid.edges.reserve(bins + 1);
    for (std::size_t i = 1; i < bins; ++i) {
      const double edge = static_cast<double>(i) * dr;
      if (edge < limit) { grid.edges.push_back(edge); }
    }
    grid.edges.push_back(limit);
    return grid;
  }

  RadialGrid density_grid(const double radius, const std::size_t bins) {
    RadialGrid grid{.dr = radius / static_cast<double>(bins), .edges = std::vector<double>(bins + 1)};
    for (std::size_t i = 1; i < bins; ++i) { grid.edges[i] = radius * (static_cast<double>(i) / static_cast<double>(bins)); }
    grid.edges.back() = radius;
    return grid;
  }

  void extend_pair_grid(RadialGrid& grid, const double farthest) {
    const double radius = grid.edges.back();
    const double target = std::min(farthest, 2 * radius);
    for (std::size_t i = 1; grid.edges.back() < target; ++i) {
      if (grid.bins() == INT_MAX) { throw std::invalid_argument("Too many pair profile bins"); }
      grid.edges.push_back(std::min(radius + static_cast<double>(i) * grid.dr, 2 * radius));
    }
  }

  namespace {
    std::size_t nearest(const Vectors& positions) noexcept(true) {
      std::size_t reference = 0;
      double minimum        = std::numeric_limits<double>::max();
      for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto p         = positions.get(i);
        const double squared = dot(p, p);
        if (squared < minimum) {
          minimum   = squared;
          reference = i;
        }
      }
      return reference;
    }

    std::size_t right_closed_bin(const RadialGrid& grid, const double distance) noexcept(true) {
      return std::lower_bound(grid.edges.begin() + 1, grid.edges.end(), std::min(distance, grid.edges.back())) - (grid.edges.begin() + 1);
    }

    bool shell_fits(const double center_distance, const double outer_edge, const double radius) noexcept(true) {
      // Subtract the larger length so a tiny positive shell at the wall (or
      // an off-center reference for a shell of radius R) cannot round away.
      return std::min(center_distance, outer_edge) <= radius - std::max(center_distance, outer_edge);
    }

    void count_bulk(const Vectors& positions, const std::vector<double>& radii, const ProfileGrids& grids, ProfileCounts& counts) {
      const auto& edges   = grids.g.edges;
      const double cutoff = edges.back();
      const auto bins     = grids.g.bins();
      NeighborCells cells(positions.size(), grids.radius, cutoff);
      std::vector<std::size_t> eligible(positions.size());
      for (std::size_t i = 0; i < positions.size(); ++i) {
        cells.insert(i, positions.get(i));
        if (grids.mode == ReferenceMode::core) {
          eligible[i] = shell_fits(radii[i], cutoff, grids.core_radius) ? bins : 0;
        } else {
          const auto end = std::partition_point(edges.begin() + 1, edges.end(), [&](const double b) {
            return shell_fits(radii[i], b, grids.radius);
          });
          eligible[i]    = end - (edges.begin() + 1);
        }
        // Tally the last eligible shell, then sum back towards the origin.
        if (eligible[i] > 0) { ++counts.mab[eligible[i] - 1]; }
      }
      for (std::size_t i = bins - 1; i > 0; --i) { counts.mab[i - 1] += counts.mab[i]; }

      const int threads = std::min(omp_get_max_threads(), static_cast<int>(positions.size()));
      std::vector<Counts> partial(threads, Counts(bins));
      #pragma omp parallel for default(none) shared(positions, eligible, partial, cells, edges, grids) num_threads(threads) schedule(static)
      for (std::size_t i = 0; i < positions.size(); ++i) {
        if (eligible[i] == 0) { continue; }
        auto& local               = partial[omp_get_thread_num()];
        const auto origin         = positions.get(i);
        const double max_distance = edges[eligible[i]];
        cells.for_each_candidate(origin, [&](const std::size_t j) noexcept(true) {
          if (j == i) { return; }
          const double distance = norm(positions.get(j) - origin);
          if (distance >= max_distance) { return; }
          // Uniform left-closed bins, with a possibly shortened final shell.
          auto bin = std::min(static_cast<std::size_t>(distance / grids.g.dr), eligible[i] - 1);
          if (bin > 0 && distance < edges[bin]) {
            --bin;
          } else if (distance >= edges[bin + 1]) {
            ++bin;
          }
          ++local[bin];
        });
      }
      for (const auto& local : partial) {
        for (std::size_t b = 0; b < bins; ++b) { counts.cab[b] += local[b]; }
      }
    }
  }    // namespace

  double farthest_pair_distance(const Vectors& positions) noexcept(true) {
    const auto origin       = positions.get(nearest(positions));
    double farthest_squared = 0;
    for (std::size_t i = 0; i < positions.size(); ++i) {
      const auto delta = positions.get(i) - origin;
      farthest_squared = std::max(farthest_squared, dot(delta, delta));
    }
    return std::sqrt(farthest_squared);
  }

  ProfileCounts::ProfileCounts(const ProfileGrids& grids) : fp(grids.fp.bins()), fc(grids.fc.bins()), cab(grids.g.bins()), mab(grids.g.bins()) {}

  ProfileCounts count_profiles(const Vectors& positions, const ProfileGrids& grids) {
    ProfileCounts counts(grids);
    std::vector<double> radii(counts.mab.empty() ? 0 : positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
      const auto p    = positions.get(i);
      const double r2 = dot(p, p);
      const double r  = std::sqrt(r2);
      if (!(r <= grids.radius * (1.0 + 64 * std::numeric_limits<double>::epsilon()))) {
        throw std::runtime_error("Trajectory ion outside the reflecting sphere");
      }
      if (!radii.empty()) { radii[i] = std::min(r, grids.radius); }
      if (!counts.fc.empty()) {
        const auto shell = enclosing_shell(r2, grids.fc.bins(), [&](const std::size_t bin) noexcept(true) {
          const auto edge = grids.fc.edges[bin + 1];
          return edge * edge;
        });
        ++counts.fc[shell];
      }
    }
    if (!counts.fp.empty()) {
      const auto reference = nearest(positions);
      const auto origin    = positions.get(reference);
      for (std::size_t i = 0; i < positions.size(); ++i) {
        if (i != reference) { ++counts.fp[right_closed_bin(grids.fp, norm(positions.get(i) - origin))]; }
      }
    }
    if (!counts.cab.empty()) { count_bulk(positions, radii, grids, counts); }
    return counts;
  }

  std::vector<double> normalized_profile(const RadialGrid& grid, const Counts& counts, const std::size_t frames, const Counts& references) {
    std::vector<double> values;
    values.reserve(counts.size());
    for (std::size_t i = 0; i < counts.size(); ++i) {
      const auto samples = references.empty() ? frames : references[i];
      if (samples == 0) {
        values.push_back(std::numeric_limits<double>::quiet_NaN());
        continue;
      }
      const long double a = grid.edges[i], b = grid.edges[i + 1];
      const long double denominator = static_cast<long double>(samples) * (b - a) * (b * b + b * a + a * a);
      const auto value              = static_cast<double>(static_cast<long double>(counts[i]) / denominator);
      if (!finite_binary64(value)) { throw std::overflow_error("Normalized radial value exceeds float64 range"); }
      values.push_back(value);
    }
    return values;
  }

}    // namespace bocp
