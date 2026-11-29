#include "pressure.hpp"
#include "build_options.hpp"
#include "core.hpp"

#include <climits>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace bocp {
  std::vector<PressureSphere> make_pressure_spheres(const std::size_t particles, const std::size_t count) {
    if (particles == 0 || count > static_cast<std::size_t>(INT_MAX)) {
      throw std::invalid_argument("Pressure spheres require positive particle count and at most INT_MAX spheres");
    }
    std::vector<PressureSphere> spheres;
    spheres.reserve(count);
    const double radius = std::cbrt(static_cast<double>(particles));
    for (std::size_t i = 0; i < count; ++i) {
      const double fraction = static_cast<double>(count - i) / static_cast<double>(count);
      const double r        = radius * fraction;
      spheres.push_back({.radius_fraction = fraction, .radius_squared = r * r, .volume = (4.0 * std::numbers::pi / 3.0) * r * r * r});
    }
    return spheres;
  }

  std::size_t innermost_pressure_sphere(const Vec3& position, const std::span<const PressureSphere> spheres) noexcept(true) {
    const double r2   = dot(position, position);
    std::size_t inner = 0, end = spheres.size();
    while (inner + 1 < end) {
      const auto middle = inner + (end - inner) / 2;
      if (r2 <= spheres[middle].radius_squared) {
        inner = middle;
      } else {
        end = middle;
      }
    }
    return inner;
  }

  std::vector<double> sphere_pressures(const State& state, const std::span<const PressureSphere> spheres,
                                       const std::span<const double> pair_energies) {
    if (spheres.size() != pair_energies.size()) { throw std::invalid_argument("Pressure sphere/energy sizes differ"); }
    std::vector<double> pressures(spheres.size());
    if (spheres.empty()) { return pressures; }
    std::vector<Sum> kinetic_bins(spheres.size()), radial_bins(spheres.size());
    for (std::size_t i = 0; i < state.position.size(); ++i) {
      const auto p = state.position.get(i), v = state.velocity.get(i);
      const auto inner = innermost_pressure_sphere(p, spheres);
      kinetic_bins[inner].add(dot(v, v));
      radial_bins[inner].add(dot(p, p));
    }
    Sum kinetic, radial;
    for (std::size_t s = spheres.size(); s-- > 0;) {
      kinetic.add(kinetic_bins[s].value());
      radial.add(radial_bins[s].value());
      // ocp-framework's internal-pair/background virial, with the requested
      // local kinetic moment instead of its global-temperature ideal term.
      pressures[s] = (kinetic.value() + pair_energies[s] - radial.value()) / (3.0 * spheres[s].volume);
      if (!finite_or_unchecked(pressures[s])) { throw std::runtime_error("Nonfinite sphere pressure"); }
    }
    return pressures;
  }
}    // namespace bocp
