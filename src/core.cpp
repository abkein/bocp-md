#include "core.hpp"
#include "build_options.hpp"
#include "random.hpp"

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

  namespace {
    bool finite(const Vec3& v) noexcept(true) {
      return finite_or_unchecked(v.x) && finite_or_unchecked(v.y) && finite_or_unchecked(v.z);
    }

    Vec3 normal_vector(const std::uint64_t seed, const std::uint64_t particle, const std::uint64_t stream) noexcept(true) {
      const auto u   = detail::uniforms(seed, particle, stream);
      const double a = std::sqrt(-2.0 * std::log(u[0]));
      const double b = 2.0 * std::numbers::pi * u[1];
      const double c = std::sqrt(-2.0 * std::log(u[2]));
      const double d = 2.0 * std::numbers::pi * u[3];
      return {.x = a * std::cos(b), .y = a * std::sin(b), .z = c * std::cos(d)};
    }
  }    // namespace

  bool reflected_drift(Vec3& p, Vec3& v, const double radius, const double dt, double* wall_impulse) noexcept(true) {
    if (wall_impulse != nullptr) { *wall_impulse = 0.0; }
    if (!finite(p) || !finite(v) || !(radius > 0.0) || !finite_or_unchecked(radius) || !(dt >= 0.0) || !finite_or_unchecked(dt)) { return false; }
    constexpr double tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    double r                   = norm(p);
    if (!finite_or_unchecked(r) || r > radius * (1.0 + tolerance)) { return false; }
    if (r > radius) { p = p * (radius / r); }    // only roundoff, not a wall offset
    const double speed = norm(v);
    if (!finite_or_unchecked(speed)) { return false; }
    if (speed == 0.0 || dt == 0.0) { return true; }
    const double length = speed * dt;
    if (!finite_or_unchecked(length)) { return false; }
    const Vec3 direction = v * (1.0 / speed);
    const double b       = dot(p, direction);
    const double c       = std::max(0.0, radius * radius - dot(p, p));
    const double root    = std::sqrt(b * b + c);
    // Rationalized positive root avoids cancellation for outward motion.
    const double hit = b > 0.0 ? c / (root + b) : root - b;
    if (length < hit) {
      p = p + v * dt;
    } else {
      Vec3 const contact = p + direction * hit;
      const Vec3 n       = contact * (1.0 / norm(contact));
      double mu          = std::clamp(dot(direction, n), 0.0, 1.0);
      Vec3 tangent       = direction - n * mu;
      // Remove the roundoff-sized normal component before normalizing. Using
      // sqrt(1-mu*mu) here would invent O(sqrt(epsilon)) transverse speed for
      // a nearly radial collision.
      tangent                      = tangent - n * dot(tangent, n);
      const double tangent_length  = norm(tangent);
      const double component_norm  = std::hypot(mu, tangent_length);
      mu                          /= component_norm;
      const double tangential      = tangent_length / component_norm;
      if (tangent_length > 0.0) {
        tangent = tangent * (1.0 / tangent_length);
      } else {
        const Vec3 axis = std::abs(n.x) < 0.8 ? Vec3{.x = 1, .y = 0, .z = 0} : Vec3{.x = 0, .y = 1, .z = 0};
        tangent         = axis - n * dot(axis, n);
        tangent         = tangent * (1.0 / norm(tangent));
      }
      double remaining   = std::max(0.0, length - hit);
      const double chord = 2.0 * radius * mu;
      double angle       = 0.0;
      double impulse{};
      if (mu == 0.0) {
        // At an exactly tangent surface start the billiard map is singular.
        // Use its grazing limit: motion along the great circle.
        impulse   = speed * (remaining / radius);
        angle     = std::remainder(remaining / radius, 2.0 * std::numbers::pi);
        remaining = 0.0;
      } else {
        if (remaining / chord > 0x1p52) { return false; }    // unresolved collision count
        const double residual = std::fmod(remaining, chord);
        // Derive the integer count from this same remainder. floor(x/chord)
        // can round up while fmod still returns almost one whole chord.
        const double flights = std::round((remaining - residual) / chord);
        // Every hit in a spherical billiard has the same normal speed. The
        // first contact is followed by one hit per complete chord.
        impulse   = (2.0 * mu * speed) * (1.0 + flights);
        angle     = std::remainder(flights * (2.0 * std::atan2(mu, tangential)), 2.0 * std::numbers::pi);
        remaining = residual;
      }
      if (wall_impulse != nullptr) { *wall_impulse = impulse; }
      const double cosine = std::cos(angle), sine = std::sin(angle);
      const Vec3 rotated_n = n * cosine + tangent * sine;
      const Vec3 rotated_t = tangent * cosine - n * sine;
      const Vec3 outgoing  = rotated_n * (-mu) + rotated_t * tangential;
      p                    = rotated_n * radius + outgoing * remaining;
      v                    = outgoing * speed;
    }
    r = norm(p);
    if (!finite(p) || !finite(v) || r > radius * (1.0 + tolerance)) { return false; }
    if (r > radius) { p = p * (radius / r); }
    return true;
  }

  void kick(State& state, const double dt) noexcept(true) {
    const auto n = static_cast<std::ptrdiff_t>(state.position.size());

    #pragma omp parallel for default(none) shared(state) firstprivate(n, dt) schedule(static)
    for (std::ptrdiff_t i = 0; i < n; ++i) { state.velocity.set(i, state.velocity.get(i) + state.force.get(i) * dt); }
  }

  double drift(State& state, const double radius, const double dt) {
    const auto n        = static_cast<std::ptrdiff_t>(state.position.size());
    int invalid         = 0;
    double wall_impulse = 0.0;

    #pragma omp parallel for default(none) shared(state) firstprivate(n, radius, dt) schedule(static) reduction(| : invalid) \
        reduction(+ : wall_impulse)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      auto p = state.position.get(i), v = state.velocity.get(i);
      double impulse{};
      if (!reflected_drift(p, v, radius, dt, &impulse)) { invalid = 1; }
      wall_impulse += impulse;
      state.position.set(i, p);
      state.velocity.set(i, v);
    }
    if (invalid != 0) { throw std::runtime_error("Invalid reflected drift; check initial state or reduce timestep"); }
    return wall_impulse;
  }

  void thermostat(State& state, const double temperature, const double friction, const double duration, const std::uint64_t seed,
                  const std::uint64_t stream) noexcept(true) {
    if (friction == 0.0 || duration == 0.0) { return; }
    const double decay = std::exp(-friction * duration);
    const double sigma = std::sqrt(temperature * (-std::expm1(-2.0 * friction * duration)));
    const auto n       = static_cast<std::ptrdiff_t>(state.position.size());

    #pragma omp parallel for default(none) shared(state) firstprivate(n, decay, sigma, seed, stream) schedule(static)
    for (std::ptrdiff_t i = 0; i < n; ++i) { state.velocity.set(i, state.velocity.get(i) * decay + normal_vector(seed, i, stream) * sigma); }
  }

  bool finite_state(const State& state) noexcept(true) {
    if constexpr (fast_math) { return true; }
    int invalid  = 0;
    const auto n = static_cast<std::ptrdiff_t>(state.position.size());

    #pragma omp parallel for default(none) shared(state) firstprivate(n) schedule(static) reduction(| : invalid)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      if (!finite(state.position.get(i)) || !finite(state.velocity.get(i)) || !finite(state.force.get(i))) { invalid = 1; }
    }
    return invalid == 0;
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
