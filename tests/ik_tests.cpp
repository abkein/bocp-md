#include "core.hpp"
#include "ik.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <numbers>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>

namespace {
  using bocp::IKAlgorithm;
  using bocp::IKGrid;
  using bocp::Vectors;

  void close(const double actual, const double expected, const char* message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 2e-10 * std::max(1., std::abs(expected))) {
      throw std::runtime_error(std::string(message) + " got " + std::to_string(actual) + " expected " + std::to_string(expected));
    }
  }

  void geometry(const IKAlgorithm method) {
    const IKGrid grid(2, 2, method);
    const auto& volume = grid.volumes;
    close(volume[0], 4 * std::numbers::pi / 3, "Full solid angle");
    close(volume[1], 28 * std::numbers::pi / 3, "Outer shell volume");
    Vectors x(2), v(2);
    v.set(0, {.x = 2, .y = 3});
    v.set(1, {.z = 1});
    x.set(0, {.x = -2});
    x.set(1, {.x = 2});
    const auto diameter = bocp::ik_pressures(x, v, grid);
    for (std::size_t k = 0; k < 2; ++k) {
      close(diameter.pair_rr[k] * volume[k], 0.125, "Diameter through an empty shell");
      close(diameter.pair_tt[k], 0, "Diameter tangent");
    }
    close(diameter.kinetic_rr[1] * volume[1], 4, "Radial kinetic");
    close(diameter.kinetic_tt[1] * volume[1], 5, "Mean of both transverse directions");

    // A tangent touches the inner ball but has zero length in it. The
    // tangent projection integrated across [-1,1] at b=1 is pi/2.
    x.set(0, {.x = -1, .y = 1});
    x.set(1, {.x = 1, .y = 1});
    const auto tangent = bocp::ik_pressures(x, v, grid);
    close(tangent.pressure_rr[0] + tangent.pressure_tt[0], 0, "Tangent in inner bin");
    close(tangent.pair_rr[1] * volume[1], (2 - std::numbers::pi / 2) / 4, "Analytic chord rr");
    close(tangent.pair_tt[1] * volume[1], std::numbers::pi / 16, "Analytic chord tt");
    for (const double b : {0.5, 1. - 1.e-10}) {
      x.set(0, {.x = -1, .y = b});
      x.set(1, {.x = 1, .y = b});
      const auto chord = bocp::ik_pressures(x, v, grid);
      const double q = std::sqrt((1 - b) * (1 + b)), angle = std::atan(q / b);
      close(chord.pair_rr[0] * volume[0], (q - b * angle) / 2, "Double crossing rr");
      close(chord.pair_tt[0] * volume[0], b * angle / 4, "Double crossing tt");
    }
    x.set(0, {});
    x.set(1, {.x = 1});
    const auto center = bocp::ik_pressures(x, v, grid);
    close(center.kinetic_rr[0] * volume[0], 13. / 3, "Center convention");
    close(center.kinetic_tt[0] * volume[0], 13. / 3 + 0.5, "Inclusive edge");
    close(center.pressure_tt[1] + center.pressure_rr[1], 0, "No leakage from edge");
    x.set(1, {});
    try {
      bocp::ik_pressures(x, v, grid);
    } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Coincident ions accepted");
  }

  void compare() {
    constexpr std::size_t n = 43;
    Vectors x(n), v(n);
    std::mt19937_64 rng(77);    //NOLINT(bugprone-random-generator-seed) Reproducible reference geometry.
    std::uniform_real_distribution<double> random(-1, 1);
    for (std::size_t i = 0; i < n; ++i) {
      x.set(i, {.x = random(rng), .y = random(rng), .z = random(rng)});
      v.set(i, {.x = random(rng), .y = random(rng), .z = random(rng)});
    }
    for (const std::size_t size : {1U, 7U, 73U, 517U}) {
      const IKGrid grid(2, size, IKAlgorithm::direct);
      omp_set_num_threads(1);
      const auto direct = bocp::ik_pressures(x, v, grid);
      omp_set_num_threads(3);
      const auto fast = bocp::ik_pressures(x, v, IKGrid(2, size, IKAlgorithm::accelerated));
      for (const auto& [name, field] : bocp::ik_fields) {
        for (std::size_t k = 0; k < size; ++k) { close((fast.*field)[k], (direct.*field)[k], name); }
      }
      // Independently clip each unsplit segment to a ball. A primitive
      // difference gives the two integrated tangents, and the trace gives rr.
      double radial = 0, tangent = 0, kinetic = 0;
      for (std::size_t k = 0; k < size; ++k) {
        const double r        = grid.radial.edges[k + 1];
        double expected_trace = 0, expected_tt = 0, expected_kinetic = 0;
        for (std::size_t i = 0; i < n; ++i) {
          const auto p = x.get(i);
          if (bocp::norm(p) <= r) { expected_kinetic += bocp::dot(v.get(i), v.get(i)); }
          for (std::size_t j = 0; j < i; ++j) {
            const auto d        = x.get(j) - p;
            const double length = bocp::norm(d);
            const double start  = bocp::dot(d, p) / length;
            const double b2     = std::max(0., bocp::dot(p, p) - start * start);
            if (b2 >= r * r) { continue; }
            const double q = std::sqrt(r * r - b2), lo = std::max(start, -q), hi = std::min(start + length, q);
            if (hi <= lo) { continue; }
            expected_trace += (hi - lo) / (length * length);
            const double b  = std::sqrt(b2);
            if (b > 0) { expected_tt += b * (std::atan(hi / b) - std::atan(lo / b)) / (2 * length * length); }
          }
        }
        radial  += grid.volumes[k] * direct.pair_rr[k];
        tangent += grid.volumes[k] * direct.pair_tt[k];
        kinetic += grid.volumes[k] * (direct.kinetic_rr[k] + 2 * direct.kinetic_tt[k]);
        close(radial + 2 * tangent, expected_trace, "Cumulative pair trace");
        close(tangent, expected_tt, "Cumulative pair tangent");
        close(kinetic, expected_kinetic, "Cumulative kinetic trace");
      }
    }
  }
}    // namespace

int main() {
  try {
    omp_set_dynamic(0);
    geometry(IKAlgorithm::direct);
    geometry(IKAlgorithm::accelerated);
    compare();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
