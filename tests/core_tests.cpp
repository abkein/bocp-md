#include "core.hpp"
#include "dynamics.hpp"
#include "random.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <omp.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
  void require(const bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
  }
  void near(const double actual, const double expected, const double tolerance, const std::string& message) {
    require(std::abs(actual - expected) <= tolerance, message + ": " + std::to_string(actual) + " != " + std::to_string(expected));
  }
  void near(const bocp::Vec3& a, const bocp::Vec3& b, const double tolerance, const std::string& message) {
    if (!(bocp::norm(a - b) <= tolerance)) {
      std::ostringstream details;
      details << std::setprecision(17) << message << ": (" << a.x << ',' << a.y << ',' << a.z << ") != (" << b.x << ',' << b.y << ',' << b.z << ")";
      throw std::runtime_error(details.str());
    }
  }

  // Independent, sequential collision solver used only for non-grazing tests.
  double reference_drift(bocp::Vec3& p, bocp::Vec3& v, const double radius, double time) {
    double impulse = 0.0;
    for (int collision = 0; time > 0.0; ++collision) {
      require(collision < 1000, "Reference collision loop limit");
      const double a = bocp::dot(v, v), b = bocp::dot(p, v);
      const double c   = bocp::dot(p, p) - radius * radius;
      const double hit = std::max(0.0, (-b + std::sqrt(b * b - a * c)) / a);
      if (time < hit) {
        p = p + v * time;
        break;
      }
      p                    = p + v * hit;
      p                    = p * (radius / bocp::norm(p));
      const auto n         = p * (1.0 / radius);
      const auto incoming  = v;
      v                    = v - n * (2.0 * bocp::dot(v, n));
      impulse             += bocp::dot(incoming - v, n);
      time                -= hit;
    }
    return impulse;
  }

  void reflections() {
    bocp::Vec3 p{.x = 0, .y = 0, .z = 0}, v{.x = 1, .y = 0, .z = 0};
    double impulse{};
    require(bocp::reflected_drift(p, v, 1.0, 3.25, &impulse), "Radial drift failed");
    near(impulse, 4.0, 2e-15, "Two radial bounces transfer two impulses");
    near(p, {.x = -0.75, .y = 0, .z = 0}, 2e-15, "Multiple radial bounces position");
    near(v, {.x = 1, .y = 0, .z = 0}, 2e-15, "Multiple radial bounces velocity");
    for (const bocp::Vec3 velocity :
         {bocp::Vec3{.x = 0.2, .y = 0.3, .z = 0.4}, bocp::Vec3{.x = 1, .y = 1, .z = 1}, bocp::Vec3{.x = 1, .y = 1e-9, .z = 0}}) {
      p = {.x = 0, .y = 0, .z = 0};
      v = velocity;
      // A radial trajectory is a 1D interval billiard. Use an analytic fold
      // in long double: sequential collisions accumulate too much roundoff
      // for a stringent near-radial test across different FMA targets.
      const long double speed =
          std::sqrt(static_cast<long double>(v.x) * v.x + static_cast<long double>(v.y) * v.y + static_cast<long double>(v.z) * v.z);
      long double folded = std::remainder(speed * 13.25L, 4.0L);
      const double sign  = std::abs(folded) > 1.0L ? -1.0 : 1.0;
      if (folded > 1.0L) {
        folded = 2.0L - folded;
      } else if (folded < -1.0L) {
        folded = -2.0L - folded;
      }
      const auto ref_p = v * static_cast<double>(folded / speed);
      const auto ref_v = v * sign;
      require(bocp::reflected_drift(p, v, 1, 13.25), "Non-axis radial reflection failed");
      near(p, ref_p, 5e-14, "Non-axis radial reflection position");
      near(v, ref_v, 5e-14, "Non-axis radial reflection velocity");
      near(bocp::norm(v), bocp::norm(velocity), 2e-15, "Non-axis radial speed");
    }
    p = {.x = 1, .y = 0, .z = 0};
    v = {.x = 1, .y = 0, .z = 0};
    require(bocp::reflected_drift(p, v, 1.0, 0.25, &impulse), "Outward wall start failed");
    near(impulse, 2.0, 2e-15, "Outward wall start impulse");
    near(p, {.x = 0.75, .y = 0, .z = 0}, 2e-15, "Outward wall start position");
    near(v, {.x = -1, .y = 0, .z = 0}, 2e-15, "Outward wall start reflection");
    p = {.x = 1, .y = 0, .z = 0};
    v = {.x = -1, .y = 0, .z = 0};
    require(bocp::reflected_drift(p, v, 1.0, 0.25, &impulse), "Inward wall start failed");
    near(impulse, 0.0, 0.0, "Inward wall start impulse");
    near(p, {.x = 0.75, .y = 0, .z = 0}, 2e-15, "Inward wall start position");
    p = {.x = 1, .y = 0, .z = 0};
    v = {.x = 0, .y = 1, .z = 0};
    require(bocp::reflected_drift(p, v, 1.0, std::numbers::pi / 2, &impulse), "Tangent drift failed");
    near(impulse, std::numbers::pi / 2, 2e-15, "Grazing limit of normal impulse");
    near(p, {.x = 0, .y = 1, .z = 0}, 2e-15, "Tangent limiting position");
    near(v, {.x = -1, .y = 0, .z = 0}, 2e-15, "Tangent limiting velocity");
    p                          = {.x = 1, .y = 0, .z = 0};
    v                          = {.x = -1e-7, .y = 1, .z = 0};
    const double grazing_speed = bocp::norm(v);
    require(bocp::reflected_drift(p, v, 1.0, 1.0), "Near-grazing drift failed");
    require(bocp::norm(p) <= 1.0 + 2e-15, "Near-grazing containment");
    near(bocp::norm(v), grazing_speed, 3e-15, "Near-grazing speed");

    std::mt19937_64 random(17);    //NOLINT(bugprone-random-generator-seed)
    std::uniform_real_distribution<double> uniform(-1, 1);
    for (int test = 0; test < 300; ++test) {
      const bocp::Vec3 initial{.x = 0.4 * uniform(random), .y = 0.4 * uniform(random), .z = 0.4 * uniform(random)};
      const bocp::Vec3 velocity{.x = uniform(random), .y = uniform(random), .z = uniform(random)};
      const double dt = 0.05 + 20.0 * std::abs(uniform(random));
      p               = initial;
      v               = velocity;
      auto ref_p = p, ref_v = v;
      const double ref_impulse = reference_drift(ref_p, ref_v, 1.0, dt);
      require(bocp::reflected_drift(p, v, 1.0, dt, &impulse), "Random drift failed");
      near(impulse, ref_impulse, 2e-11, "Analytic versus sequential wall impulse");
      near(p, ref_p, 2e-11, "Analytic versus sequential reflection position");
      near(v, ref_v, 2e-11, "Analytic versus sequential reflection velocity");
      near(bocp::norm(v), bocp::norm(velocity), 3e-15, "Reflection speed preservation");
      require(bocp::norm(p) <= 1.0 + 2e-15, "Reflection containment");
      v = v * -1;
      require(bocp::reflected_drift(p, v, 1.0, dt), "Reverse drift failed");
      near(p, initial, 3e-11, "Reflection time reversal position");
      near(v, velocity * -1, 3e-11, "Reflection time reversal velocity");
    }
    p = {.x = 1.01, .y = 0, .z = 0};
    v = {.x = 1, .y = 0, .z = 0};
    require(!bocp::reflected_drift(p, v, 1, 1), "Outside state must fail");
  }

  double harmonic_error(const double dt, const int steps, const bool hits_wall) {
    bocp::State s(1);
    const bocp::Vec3 initial{.x = 0.2, .y = 0.1, .z = 0.0};
    const bocp::Vec3 velocity = hits_wall ? bocp::Vec3{.x = 1.8, .y = 0.2, .z = 0.0} : bocp::Vec3{.x = 0.0, .y = 0.2, .z = 0.0};
    s.position.set(0, initial);
    s.velocity.set(0, velocity);
    s.force.set(0, initial * -1);
    const double e0 = 0.5 * (bocp::dot(initial, initial) + bocp::dot(velocity, velocity));
    double maximum  = 0;
    for (int step = 0; step < steps; ++step) {
      bocp::kick(s, dt / 2);
      bocp::drift(s, 1, dt);
      s.force.set(0, s.position.get(0) * -1);
      bocp::kick(s, dt / 2);
      const double e = bocp::observe(s, 0).total + 0.9;
      maximum        = std::max(maximum, std::abs(e - e0));
    }
    if (hits_wall) { return maximum; }
    require(maximum < 1e-5, "Smooth NVE energy error must remain bounded");
    const double time = dt * steps;
    return bocp::norm(s.position.get(0) - (initial * std::cos(time) + velocity * std::sin(time)));
  }

  void integration() {
    const double coarse = harmonic_error(0.04, 100, false);
    const double fine   = harmonic_error(0.02, 200, false);
    require(coarse / fine > 3.8 && coarse / fine < 4.2, "Second-order smooth trajectory convergence");
    const double reflected_coarse = harmonic_error(0.01, 5000, true);
    const double reflected_fine   = harmonic_error(0.0025, 20000, true);
    require(reflected_coarse < 0.02 && reflected_fine < reflected_coarse, "Reflected NVE energy error must remain small and improve with timestep");
  }

  void noise_statistics() {
    // Published Random123 known-answer vectors, not generated by this code:
    // https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
    require(bocp::detail::philox({0, 0, 0, 0}, 0) == std::array<std::uint32_t, 4>{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8},
            "Philox zero known-answer vector");
    require(bocp::detail::philox({0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff}, UINT64_MAX)
                == std::array<std::uint32_t, 4>{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd},
            "Philox all-ones known-answer vector");
    constexpr std::size_t count  = 80000;
    constexpr double temperature = 0.4, friction = 1.7, duration = 0.3;
    bocp::State a(count), b(count);
    omp_set_num_threads(1);
    bocp::thermostat(a, temperature, friction, duration, 123, 0);
    omp_set_num_threads(2);
    bocp::thermostat(b, temperature, friction, duration, 123, 0);
    require(a.velocity.data() == b.velocity.data(), "Thermostat must not depend on thread count");
    const double variance = temperature * (-std::expm1(-2 * friction * duration));
    for (int component = 0; component < 3; ++component) {
      bocp::Sum mean, second;
      for (std::size_t i = 0; i < count; ++i) {
        const double v = a.velocity.data()[component * count + i];
        mean.add(v);
        second.add(v * v);
      }
      near(mean.value() / count, 0, 6 * std::sqrt(variance / count), "OU mean");
      near(second.value() / count, variance, 0.025 * variance, "OU transition variance");
    }
    for (std::uint64_t step = 1; step < 20; ++step) { bocp::thermostat(a, temperature, friction, duration, 123, step); }
    near(bocp::observe(a, 0).temperature, temperature, 0.01 * temperature, "OU stationary temperature");
    bocp::Sum covariance;
    bocp::thermostat(b, temperature, friction, 100, 123, 55);
    for (std::size_t i = 0; i < count; ++i) { covariance.add(a.velocity.x()[i] * b.velocity.x()[i]); }
    near(covariance.value() / count, 0, 0.02 * temperature, "Different noise streams");
  }

  void initialization() {
    bocp::State s(50000);
    // This statistical test uses independent uniform samples, with no exclusion.
    bocp::initialize(s, 2, 0.5, 5, {.min_distance = 0.0});
    bocp::Sum r2;
    for (std::size_t i = 0; i < s.position.size(); ++i) {
      const double r = bocp::norm(s.position.get(i));
      require(r < 2, "Initialized outside sphere");
      r2.add(r * r);
    }
    near(r2.value() / static_cast<double>(s.position.size()), 2.4, 0.025, "Uniform sphere radial moment");
    near(bocp::observe(s, 0).temperature, 0.5, 0.006, "Maxwell initialization temperature");
  }

  void thermostatted_oscillators() {
    // Independent harmonic oscillators have a known canonical distribution.
    // Exercise the complete Langevin/Verlet composition, rather than just noise.
    constexpr std::size_t count  = 12000;
    constexpr double temperature = 0.2, dt = 0.03;
    bocp::State s(count);
    for (std::size_t step = 0; step < 400; ++step) {
      bocp::thermostat(s, temperature, 1.5, dt / 2, 151L, 2 * step);
      bocp::kick(s, dt / 2);
      bocp::drift(s, 10, dt);
      for (std::size_t i = 0; i < count; ++i) { s.force.set(i, s.position.get(i) * -1); }
      bocp::kick(s, dt / 2);
      bocp::thermostat(s, temperature, 1.5, dt / 2, 151, 2 * step + 1);
    }
    bocp::Sum position_moment;
    for (std::size_t i = 0; i < count; ++i) { position_moment.add(bocp::dot(s.position.get(i), s.position.get(i))); }
    near(bocp::observe(s, 0).temperature, temperature, 0.025 * temperature, "Langevin/Verlet kinetic equilibrium");
    near(position_moment.value() / (3 * count), temperature, 0.025 * temperature, "Langevin/Verlet configurational equilibrium");
  }
}    // namespace

int main() {
  try {
    omp_set_dynamic(0);
    reflections();
    integration();
    noise_statistics();
    initialization();
    thermostatted_oscillators();
    std::cout << "Core physics tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
