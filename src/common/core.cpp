#include "core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace bocp {
  Vec3 Vec3::operator+(const Vec3& b) const noexcept(true) {
    return {.x = x + b.x, .y = y + b.y, .z = z + b.z};
  }
  Vec3 Vec3::operator-(const Vec3& b) const noexcept(true) {
    return {.x = x - b.x, .y = y - b.y, .z = z - b.z};
  }
  Vec3 Vec3::operator*(const double a) const noexcept(true) {
    return {.x = a * x, .y = a * y, .z = a * z};
  }
  double dot(const Vec3& a, const Vec3& b) noexcept(true) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
  }
  double norm(const Vec3& a) noexcept(true) {
    return std::sqrt(dot(a, a));
  }

  Vectors::Vectors(const std::size_t n) : data_(3 * n) {}
  Vec3 Vectors::get(const std::size_t i) const noexcept(true) {
    return {.x = x()[i], .y = y()[i], .z = z()[i]};
  }
  void Vectors::set(const std::size_t i, const Vec3& v) noexcept(true) {
    x()[i] = v.x;
    y()[i] = v.y;
    z()[i] = v.z;
  }

  void Sum::add(const double val) {
    const double next  = sum + val;
    correction        += std::abs(sum) >= std::abs(val) ? (sum - next) + val : (val - next) + sum;
    sum                = next;
  }

  Observables observe(const State& state, const std::optional<double> pair_energy, const double wall_virial) noexcept(true) {
    Sum kinetic, radius_squared, force_virial;
    const auto n = static_cast<double>(state.position.size());
    for (std::size_t i = 0; i < state.position.size(); ++i) {
      const auto p = state.position.get(i), v = state.velocity.get(i);
      kinetic.add(0.5 * dot(v, v));
      radius_squared.add(dot(p, p));
      if (!pair_energy) { force_virial.add(dot(p, state.force.get(i))); }
    }
    const double r = std::cbrt(n), r2 = r * r;
    Observables o{};
    o.kinetic     = kinetic.value() / n;
    o.temperature = 2.0 * o.kinetic / 3.0;
    // The pair force virial is U_pair for 1/r. The background force is -r.
    o.pair            = pair_energy.value_or(force_virial.value() + radius_squared.value()) / n;
    o.background      = radius_squared.value() / (2.0 * n) - 1.5 * r2;
    o.background_self = 0.6 * r2;
    o.electrostatic   = o.pair + o.background + o.background_self;
    o.total           = o.electrostatic + o.kinetic;
    // R^3 = N in Coulomb units, so 3V = 4 pi N.
    const double internal = pair_energy ? 2.0 * kinetic.value() + *pair_energy - radius_squared.value()
                                        : 3.0 * n * o.temperature + force_virial.value();
    o.pressure            = (internal + wall_virial) / (4.0 * std::numbers::pi * n);
    return o;
  }

}    // namespace bocp
