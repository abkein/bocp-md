#include "build_options.hpp"
#include "core.hpp"
#include "dynamics.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
  void require(const bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
  }

  void uniform_initialization() {
    constexpr std::size_t count = 1024;
    const double radius         = std::cbrt(static_cast<double>(count));
    const bocp::InitializationOptions options{.min_distance = 0.75, .max_tries = 10000};
    bocp::State a(count), b(count);
    bocp::initialize(a, radius, 0.5, 47, options);
    bocp::initialize(b, radius, 0.5, 47, options);
    require(a.position.data() == b.position.data() && a.velocity.data() == b.velocity.data(), "Uniform initialization seed reproducibility");
    for (std::size_t i = 0; i < count; ++i) {
      require(bocp::norm(a.position.get(i)) <= radius, "Uniform initialization containment");
      // Brute-force oracle is independent of the linked-cell placement check.
      for (std::size_t j = 0; j < i; ++j) {
        require(bocp::norm(a.position.get(i) - a.position.get(j)) >= options.min_distance, "Minimum-distance violation");
      }
    }
    bocp::State impossible(2);
    bool failed = false;
    try {
      bocp::initialize(impossible, 1, 1, 1, {.min_distance = 3.0, .max_tries = 7});
    } catch (const std::runtime_error& error) {
      const std::string message(error.what());
      failed = message.contains("ion 2 of 2") && message.contains("MAXTRY=7");
    }
    require(failed, "Impossible placement must stop at MAXTRY with an ion-specific error");
    require(bocp::finite_or_unchecked(std::numeric_limits<double>::infinity()) == bocp::fast_math,
            "Finiteness checks must follow the actual compiler fast-math mode");
    // Exercise the O(N) placement grid at the lower end of the production scale.
    bocp::State large(300000);
    bocp::initialize(large, std::cbrt(300000.0), 1, 17);
    std::cout << "Uniform minimum-distance and MAXTRY tests passed\n";
  }

  std::size_t independent_bcc_count(const double radius, const bocp::Vec3& offset) {
    const double a    = bocp::bcc_lattice_spacing();
    const int limit   = 2 * (static_cast<int>(std::ceil(radius / a)) + 2);
    std::size_t count = 0;
    // In doubled coordinates, BCC sites have three even or three odd indices.
    for (int x = -limit; x <= limit; ++x) {
      for (int y = -limit; y <= limit; ++y) {
        if ((x - y) % 2 != 0) { continue; }
        for (int z = -limit; z <= limit; ++z) {
          if ((x - z) % 2 != 0) { continue; }
          const bocp::Vec3 point{.x = a * (0.5 * x + offset.x), .y = a * (0.5 * y + offset.y), .z = a * (0.5 * z + offset.z)};
          if (bocp::dot(point, point) <= radius * radius) { ++count; }
        }
      }
    }
    return count;
  }

  void check_bcc_convergence(const std::size_t requested, const bocp::Vec3& offset) {
    const bocp::InitializationOptions options{.method = bocp::Initialization::bcc, .bcc_offset = offset};
    bocp::State state(requested);
    const auto report   = bocp::initialize(state, std::cbrt(static_cast<double>(requested)), 0.2, 5, options);
    const auto actual   = state.position.size();
    const double radius = std::cbrt(static_cast<double>(actual));
    require(report.bcc_iterations > 0 && report.bcc_iterations <= 10000, "BCC failed to converge within its iteration bound");
    require(actual == independent_bcc_count(radius, offset), "BCC count/radius is not a fixed point");
    const double a     = bocp::bcc_lattice_spacing();
    bool central_found = false;
    for (std::size_t i = 0; i < actual; ++i) {
      const auto p = state.position.get(i);
      require(bocp::norm(p) <= radius * (1.0 + 1e-14), "BCC site lies outside the final wall");
      const auto q = (p * (1.0 / a) - offset) * 2.0;
      require(std::abs(q.x - std::round(q.x)) < 1e-11 && std::abs(q.y - std::round(q.y)) < 1e-11 && std::abs(q.z - std::round(q.z)) < 1e-11,
              "BCC spacing or displacement was changed");
      require((std::llround(q.x) - std::llround(q.y)) % 2 == 0 && (std::llround(q.x) - std::llround(q.z)) % 2 == 0, "BCC sublattice parity");
      if (bocp::norm(p - offset * a) < 1e-13) { central_found = true; }
    }
    if (bocp::norm(offset * a) <= radius) { require(central_found, "Displaced body-center ion is missing"); }
    bocp::State repeated(actual);
    const auto repeat_report = bocp::initialize(repeated, radius, 0.2, 5, options);
    require(repeat_report.bcc_iterations == 1, "A converged BCC cut must be stable in one iteration");
    require(repeated.position.data() == state.position.data(), "BCC fixed point changed on reinitialization");
    if (requested == 1000 && offset.x == 0 && offset.y == 0 && offset.z == 0) {
      require(report.bcc_iterations > 1 && actual != requested, "BCC convergence test must exercise re-cutting");
    }
    std::cout << "BCC requested=" << requested << " offset=" << offset.x << ',' << offset.y << ',' << offset.z << " actual=" << actual
              << " iterations=" << report.bcc_iterations << '\n';
  }

  void bcc_convergence() {
    check_bcc_convergence(1, {});
    for (const std::size_t requested : {32U, 128U, 512U, 1000U, 2500U, 5000U}) {
      for (const bocp::Vec3 offset : {bocp::Vec3{}, bocp::Vec3{.x = 0.125, .y = 0.25, .z = 0.375}, bocp::Vec3{.x = 0.99, .y = 0.99, .z = 0.99},
                                      bocp::Vec3{.x = 0.5, .y = 0.25, .z = 0}}) {
        check_bcc_convergence(requested, offset);
      }
    }
    check_bcc_convergence(300000, {.x = 0.2345, .y = 0.4567, .z = 0.6789});
    std::cout << "BCC convergence tests passed\n";
  }
}    // namespace

int main(const int argc, char** argv) {
  try {
    require(argc == 2, "Expected uniform or bcc test selector");
    if (std::string(argv[1]) == "bcc") {
      bcc_convergence();
    } else if (std::string(argv[1]) == "uniform") {
      uniform_initialization();
    } else {
      throw std::runtime_error("Unknown test selector");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
