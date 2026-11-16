#include "build_options.hpp"
#include "core.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bocp {
  double bcc_lattice_spacing() noexcept(true) {
    // Two sites per conventional cubic cell at density 3/(4*pi).
    return std::cbrt(8.0 * std::numbers::pi / 3.0);
  }

  namespace {
    // A cell is at least min_distance wide, so only its 26 neighbours can
    // contain a conflicting ion. The density-based lower bound on cell width
    // limits storage to O(N), even for a very small exclusion distance.
    class PlacementGrid {
     public:
      PlacementGrid(const Vectors& positions, const double radius, const double distance) :
          positions(&positions), radius(radius), distance_squared(distance * distance),
          width(std::max(distance, radius / std::cbrt(static_cast<double>(positions.size())))),
          side(static_cast<std::size_t>(std::ceil(2.0 * radius / width))), heads(side * side * side, -1), next(positions.size(), -1) {}

      [[nodiscard]] bool accepts(const Vec3& point) const noexcept(true) {
        const auto cell  = coordinates(point);
        const auto lower = [](const std::size_t i) noexcept(true) {
          return i == 0 ? 0 : i - 1;
        };
        for (auto x = lower(cell[0]); x <= std::min(cell[0] + 1, side - 1); ++x) {
          for (auto y = lower(cell[1]); y <= std::min(cell[1] + 1, side - 1); ++y) {
            for (auto z = lower(cell[2]); z <= std::min(cell[2] + 1, side - 1); ++z) {
              for (auto index = heads[flatten(x, y, z)]; index >= 0; index = next[index]) {
                const auto delta = point - positions->get(index);
                if (dot(delta, delta) < distance_squared) { return false; }
              }
            }
          }
        }
        return true;
      }

      void insert(const std::size_t index) noexcept(true) {
        const auto cell = coordinates(positions->get(index));
        auto& head      = heads[flatten(cell[0], cell[1], cell[2])];
        next[index]     = head;
        head            = static_cast<std::int32_t>(index);
      }

     private:
      [[nodiscard]] std::array<std::size_t, 3> coordinates(const Vec3& p) const noexcept(true) {
        const auto coordinate = [this](const double x) noexcept(true) {
          return std::min(static_cast<std::size_t>(std::max(0.0, (x + radius) / width)), side - 1);
        };
        return {coordinate(p.x), coordinate(p.y), coordinate(p.z)};
      }
      [[nodiscard]] std::size_t flatten(const std::size_t x, const std::size_t y, const std::size_t z) const noexcept(true) {
        return (x * side + y) * side + z;
      }
      const Vectors* positions;
      double radius, distance_squared, width;
      std::size_t side;
      std::vector<std::int32_t> heads, next;
    };

    Vec3 uniform_point(std::mt19937_64& engine, std::uniform_real_distribution<double>& uniform, const double radius) {
      const double r          = radius * std::cbrt(uniform(engine));
      const double cosine     = 2.0 * uniform(engine) - 1.0;
      const double angle      = 2.0 * std::numbers::pi * uniform(engine);
      const double transverse = r * std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
      return {.x = transverse * std::cos(angle), .y = transverse * std::sin(angle), .z = r * cosine};
    }

    void uniform_positions(Vectors& positions, const double radius, std::mt19937_64& engine, const InitializationOptions& options) {
      std::uniform_real_distribution<double> uniform(0.0, 1.0);
      if (options.min_distance == 0.0) {
        for (std::size_t i = 0; i < positions.size(); ++i) { positions.set(i, uniform_point(engine, uniform, radius)); }
        return;
      }
      PlacementGrid grid(positions, radius, options.min_distance);
      for (std::size_t i = 0; i < positions.size(); ++i) {
        bool placed = false;
        for (std::size_t attempt = 0; attempt < options.max_tries; ++attempt) {
          const auto point = uniform_point(engine, uniform, radius);
          if (!grid.accepts(point)) { continue; }
          positions.set(i, point);
          grid.insert(i);
          placed = true;
          break;
        }
        if (!placed) {
          throw std::runtime_error("Unable to place ion " + std::to_string(i + 1) + " of " + std::to_string(positions.size()) + " after MAXTRY="
                                   + std::to_string(options.max_tries) + " attempts; minimum distance=" + std::to_string(options.min_distance));
        }
      }
    }

    InitializationReport bcc_positions(State& state, const double requested_radius, const Vec3& offset) {
      constexpr std::size_t max_iterations = 10000;
      const double spacing                 = bcc_lattice_spacing();
      double radius                        = requested_radius;
      std::size_t count                    = state.position.size();
      std::vector<Vec3> sites;
      sites.reserve(count);
      for (std::size_t iteration = 1; iteration <= max_iterations; ++iteration) {
        sites.clear();
        const auto limit            = static_cast<int>(std::ceil(radius / spacing)) + 2;
        const double radius_squared = radius * radius;
        for (int x = -limit; x <= limit; ++x) {
          for (int y = -limit; y <= limit; ++y) {
            for (int z = -limit; z <= limit; ++z) {
              // Body centres at integer coordinates put the central ion at
              // offset*a; the second sublattice supplies the cell corners.
              for (const double basis : {0.0, 0.5}) {
                const Vec3 point{.x = spacing * (x + basis + offset.x), .y = spacing * (y + basis + offset.y), .z = spacing * (z + basis + offset.z)};
                if (dot(point, point) <= radius_squared) {
                  sites.push_back(point);
                  if (sites.size() > static_cast<std::size_t>(INT_MAX / 3)) {
                    throw std::runtime_error("BCC site count exceeds the MPI particle limit");
                  }
                }
              }
            }
          }
        }
        if (sites.empty()) { throw std::runtime_error("BCC spherical cut contains no ions; increase --particles or change the displacement"); }
        const double next_radius = std::cbrt(static_cast<double>(sites.size()));
        if (sites.size() == count && radius == next_radius) {
          state = State(count);
          for (std::size_t i = 0; i < count; ++i) { state.position.set(i, sites[i]); }
          return {.bcc_iterations = iteration};
        }
        count  = sites.size();
        radius = next_radius;
      }
      throw std::runtime_error("BCC initialization did not converge after " + std::to_string(max_iterations) + " spherical cuts");
    }
  }    // namespace

  InitializationReport initialize(State& state, const double radius, const double temperature, const std::uint64_t seed,
                                  const InitializationOptions& options) {
    if (state.position.size() == 0 || state.position.size() > static_cast<std::size_t>(INT_MAX / 3) || !(radius > 0.0) || !(temperature > 0.0)
        || !finite_or_unchecked(radius) || !finite_or_unchecked(temperature)) {
      throw std::invalid_argument("Initialization requires a supported particle count and positive finite radius and temperature");
    }
    if (!(options.min_distance >= 0.0) || !finite_or_unchecked(options.min_distance) || options.max_tries == 0) {
      throw std::invalid_argument("Initialization requires nonnegative finite minimum distance and positive MAXTRY");
    }
    for (const double d : {options.bcc_offset.x, options.bcc_offset.y, options.bcc_offset.z}) {
      if (!finite_or_unchecked(d) || d < 0.0 || d >= 1.0) { throw std::invalid_argument("BCC offsets must be in [0,1) cell units"); }
    }
    std::mt19937_64 engine(seed);
    InitializationReport report;
    if (options.method == Initialization::bcc) {
      report = bcc_positions(state, radius, options.bcc_offset);
    } else {
      uniform_positions(state.position, radius, engine, options);
    }
    std::normal_distribution<double> normal(0.0, std::sqrt(temperature));
    for (std::size_t i = 0; i < state.position.size(); ++i) {
      state.velocity.set(i, {.x = normal(engine), .y = normal(engine), .z = normal(engine)});
    }
    return report;
  }
}    // namespace bocp
