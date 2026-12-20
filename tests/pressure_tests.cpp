#include "core.hpp"
#include "dynamics.hpp"
#include "force.hpp"
#include "pressure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <mpi.h>
#include <numbers>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  void require(const bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
  }
  void close(const double actual, const double expected, const std::string& message) {
    require(std::abs(actual - expected) <= 3e-11 * std::max(1.0, std::abs(expected)), message);
  }

  double reference_pressure(const bocp::State& state, const double radius, const bool restricted = false) {
    std::vector<std::size_t> inside;
    for (std::size_t i = 0; i < state.position.size(); ++i) {
      if (bocp::dot(state.position.get(i), state.position.get(i)) <= radius * radius) { inside.push_back(i); }
    }
    // Independent force virial: no energy sums or production binning helpers.
    long double virial = 0, kinetic = 0;
    for (const auto i : inside) {
      const auto p = state.position.get(i), v = state.velocity.get(i);
      long double fx = -p.x, fy = -p.y, fz = -p.z;
      for (std::size_t j = 0; j < state.position.size(); ++j) {
        if (!restricted && bocp::dot(state.position.get(j), state.position.get(j)) > radius * radius) { continue; }
        if (i == j) { continue; }
        const auto q         = state.position.get(j);
        const long double dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
        const long double distance  = std::sqrt(dx * dx + dy * dy + dz * dz);
        const long double inverse3  = 1.0L / (distance * distance * distance);
        fx                         += dx * inverse3;
        fy                         += dy * inverse3;
        fz                         += dz * inverse3;
      }
      virial  += p.x * fx + p.y * fy + p.z * fz;
      kinetic += static_cast<long double>(v.x) * v.x + static_cast<long double>(v.y) * v.y + static_cast<long double>(v.z) * v.z;
    }
    return static_cast<double>((kinetic + virial) / (4.0L * std::numbers::pi_v<long double> * radius * radius * radius));
  }

  void compare(const std::size_t n) {
    bocp::State state(n);
    const double radius = std::cbrt(static_cast<double>(n));
    bocp::initialize(state, radius, 0.7, 19);
    for (const int threads : {1, 3}) {
      omp_set_num_threads(threads);
      bocp::ForceCalculator force(n, MPI_COMM_WORLD, threads);
      const double energy = force.evaluate(state, true);
      for (const std::size_t count : {1U, 2U, 3U, 7U}) {
        const auto spheres = bocp::make_pressure_spheres(radius, count);
        const auto results = bocp::sphere_pressures(state, spheres);
        const auto& p      = results.pressure;
        close(p[0], results.pressure_restricted[0], "Outer pressures differ");
        close(results.ion_ion[0], results.ion_ion_restricted[0], "Outer pair virials differ");
        for (std::size_t s = 0; s < count; ++s) {
          const double fraction = static_cast<double>(count - s) / static_cast<double>(count);
          close(spheres[s].radius_fraction, fraction, "Sphere radius sequence");
          close(results.pressure_restricted[s], reference_pressure(state, radius * fraction, true), "Restricted force virial");
          close(results.ion_ion_restricted[s] + results.ion_background[s] + results.kinetic[s],
                3 * spheres[s].volume * results.pressure_restricted[s], "Restricted virial parts");
          close(p[s], reference_pressure(state, radius * fraction), "Sphere energy pressure differs from force virial");
        }
        const auto o = bocp::observe(state, energy);
        close(o.pressure, p[0], "Without wall impulses the main pressure must match the outer sphere");
        const double density = 3.0 / (4.0 * std::numbers::pi);
        close(p[0], density * (2.0 * o.kinetic + o.pair - 2.0 * o.background - 5.0 * o.background_self) / 3.0,
              "Whole-system pressure does not match the main energy diagnostics");
      }
    }
  }

  void boundaries_and_exclusion() {
    bocp::State state(8);    // R = 2 exactly.
    const std::array<bocp::Vec3, 8> positions{
        {{.x = 0.5}, {.x = -0.5}, {.x = 1.5}, {.x = 2.0}, {.y = 1.0}, {.z = -1.5}, {.y = 0.1}, {.x = -0.1, .y = -0.1}}};
    for (std::size_t i = 0; i < positions.size(); ++i) {
      state.position.set(i, positions[i]);
      state.velocity.set(i, {.x = 0.1 * static_cast<double>(i + 1)});
    }
    const auto spheres = bocp::make_pressure_spheres(2.0, 32);
    bocp::ForceCalculator force(8, MPI_COMM_WORLD, 2);
    force.evaluate(state, true);
    const auto before = bocp::sphere_pressures(state, spheres);
    const auto& p     = before.pressure;
    for (std::size_t s = 0; s < p.size(); ++s) {
      close(before.pressure_restricted[s], reference_pressure(state, 2.0 * static_cast<double>(32 - s) / 32.0, true), "Restricted boundary pressure");
      close(p[s], reference_pressure(state, 2.0 * static_cast<double>(32 - s) / 32.0), "Boundary or empty-sphere pressure");
    }
    require(p.back() == 0, "An empty sphere must have zero local pressure");
    // An exterior ion changes neither internal pair sums nor the local kinetic term.
    state.position.set(2, {.y = -1.8});
    state.velocity.set(2, {.x = 1000});
    force.evaluate(state, true);
    const auto after    = bocp::sphere_pressures(state, spheres);
    const auto& changed = after.pressure;
    require(before.ion_ion_restricted[16] != after.ion_ion_restricted[16], "Exterior force missing in restricted virial");
    require(before.pressure_restricted.back() == 0, "Empty restricted sphere");
    for (std::size_t s = 16; s < p.size(); ++s) { close(changed[s], p[s], "Exterior ion leaked into inner-sphere pressure"); }
    require(changed[0] != p[0], "Exterior-ion test must change the whole-system pressure");
    state.position.set(1, state.position.get(0));
    bool caught = false;
    try {
      bocp::sphere_pressures(state, spheres);
    } catch (const std::runtime_error&) { caught = true; }
    require(caught, "Coincident interior ions must be rejected during pressure accumulation");
  }
}    // namespace

int main(int argc, char** argv) {
  int provided = 0, rank = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  omp_set_dynamic(0);
  try {
    require(provided >= MPI_THREAD_FUNNELED, "MPI thread support");
    for (const std::size_t n : {1U, 17U, 257U, 521U}) { compare(n); }
    boundaries_and_exclusion();
    if (rank == 0) { std::cout << "Pressure virial, selection, and MPI tests passed\n"; }
    MPI_Finalize();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
