#include "../src/build_options.hpp"
#include "../src/core.hpp"
#include "../src/force.hpp"
#include "../src/mpi.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <mpi.h>
#include <omp.h>
#include <stdexcept>
#include <string>

namespace {
  void require(const bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
  }
  double reference(bocp::State& state) {
    const auto n = state.position.size();
    // Directed i/j evaluation is independent of the triangular tiled kernel.
    long double energy = 0;
    for (std::size_t i = 0; i < n; ++i) {
      long double fx = 0, fy = 0, fz = 0;
      const auto p = state.position.get(i);
      for (std::size_t j = 0; j < n; ++j) {
        if (i == j) { continue; }
        const auto q         = state.position.get(j);
        const long double dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
        const long double r  = std::sqrt(dx * dx + dy * dy + dz * dz);
        const auto r3        = r * r * r;
        fx                  += dx / r3;
        fy                  += dy / r3;
        fz                  += dz / r3;
        energy              += 0.5L / r;
      }
      state.force.set(i, {.x = static_cast<double>(fx) - p.x, .y = static_cast<double>(fy) - p.y, .z = static_cast<double>(fz) - p.z});
    }
    return static_cast<double>(energy);
  }

  void compare_forces(const std::size_t n) {
    bocp::State s(n), ref(n);
    bocp::initialize(s, std::cbrt(static_cast<double>(n)), 0.2, 91);
    ref.position          = s.position;
    const double expected = reference(ref);
    for (int const threads : {1, 2, 3}) {
      bocp::ForceCalculator force(n, MPI_COMM_WORLD, threads);
      const double e = force.evaluate(s, true);
      require(std::abs(e - expected) < 3e-13 * std::max(1.0, expected), "Pair energy mismatch");
      bocp::Vec3 net{};
      for (std::size_t i = 0; i < n; ++i) {
        const auto f = s.force.get(i), r = ref.force.get(i);
        require(bocp::norm(f - r) < 2e-11 * std::max(1.0, bocp::norm(r)), "Force mismatch");
        net = net + f + s.position.get(i);
      }
      require(bocp::norm(net) < 2e-10 * static_cast<double>(n), "Internal forces do not cancel");
      const auto old = s.force.data();
      require(force.evaluate(s, false) == 0, "Force-only return value");
      for (std::size_t k = 0; k < old.size(); ++k) {
        require(std::abs(old[k] - s.force.data()[k]) < 1e-12 * std::max(1.0, std::abs(old[k])), "Energy sampling changed forces");
      }
    }
  }

  void gradient() {
    bocp::State s(7);
    bocp::initialize(s, std::cbrt(7.0), 1, 6);
    bocp::ForceCalculator force(7, MPI_COMM_WORLD, 2);
    force.evaluate(s, true);
    const auto expected = s.force.data();
    for (std::size_t k = 0; k < s.position.data().size(); ++k) {
      const double initial = s.position.data()[k], h = 1e-6;
      s.position.data()[k]    = initial + h;
      const double plus       = bocp::observe(s, force.evaluate(s, true)).electrostatic * 7;
      s.position.data()[k]    = initial - h;
      const double minus      = bocp::observe(s, force.evaluate(s, true)).electrostatic * 7;
      s.position.data()[k]    = initial;
      const double derivative = (plus - minus) / (2 * h);
      require(std::abs(derivative + expected[k]) < 2e-7, "Force-energy gradient mismatch");
    }
  }

  void nve() {
    bocp::State state(2);
    state.position.set(0, {.x = -0.5, .y = 0, .z = 0});
    state.position.set(1, {.x = 0.5, .y = 0, .z = 0});
    state.velocity.set(0, {.x = 0, .y = 0.15, .z = 0});
    state.velocity.set(1, {.x = 0, .y = -0.15, .z = 0});
    bocp::ForceCalculator forces(2, MPI_COMM_WORLD, 2);
    double energy        = forces.evaluate(state, true);
    const double initial = bocp::observe(state, energy).total;
    double maximum       = 0;
    for (int step = 0; step < 600; ++step) {
      bocp::kick(state, 0.001);
      bocp::drift(state, std::cbrt(2.0), 0.002);
      energy = forces.evaluate(state, true);
      bocp::kick(state, 0.001);
      maximum = std::max(maximum, std::abs(bocp::observe(state, energy).total - initial));
    }
    require(maximum < 2e-6, "Coulomb NVE energy error");
  }

  void invalid_pair() {
    bocp::State s(2);
    bocp::ForceCalculator force(2, MPI_COMM_WORLD, 2);
    bool caught = false;
    try {
      force.evaluate(s, true);
    } catch (const std::runtime_error&) { caught = true; }
    require(caught, "Coincident pair was not rejected on every rank");
  }

  void mpi_check_modes() {
    bool caught = false;
    try {
      bocp::mpi_check_hot(MPI_ERR_OTHER, "synthetic hot MPI failure");
    } catch (const std::runtime_error&) { caught = true; }
    require(caught == bocp::check_mpi_hot, "Hot MPI checking does not match the CMake option");
    caught = false;
    try {
      bocp::mpi_check(MPI_ERR_OTHER, "synthetic startup MPI failure");
    } catch (const std::runtime_error&) { caught = true; }
    require(caught, "Startup MPI checking must remain enabled");
  }
}    // namespace

int main(int argc, char** argv) {
  int supplied = 0, rank = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &supplied);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  omp_set_dynamic(0);
  omp_set_num_threads(2);
  try {
    require(supplied >= MPI_THREAD_FUNNELED, "MPI thread support");
    for (auto n : {1U, 2U, 17U, 257U, 777U}) { compare_forces(n); }
    gradient();
    nve();
    invalid_pair();
    mpi_check_modes();
    if (rank == 0) { std::cout << "MPI force and dynamics tests passed\n"; }
    MPI_Finalize();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << rank << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
