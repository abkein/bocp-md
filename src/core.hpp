#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bocp {

  struct Vec3 {
    double x{}, y{}, z{};
    Vec3 operator+(const Vec3& b) const noexcept(true);
    Vec3 operator-(const Vec3& b) const noexcept(true);
    Vec3 operator*(double a) const noexcept(true);
  };
  double dot(const Vec3& a, const Vec3& b) noexcept(true);
  double norm(const Vec3& a) noexcept(true);

  // Contiguous x[], y[], z[] storage, also used directly in MPI collectives.
  class Vectors {
   public:
    explicit Vectors(std::size_t n = 0) noexcept(true);
    [[nodiscard]] std::size_t size() const noexcept(true) { return data_.size() / 3; }
    double* x() noexcept(true) { return data_.data(); }
    double* y() noexcept(true) { return data_.data() + size(); }
    double* z() noexcept(true) { return data_.data() + 2 * size(); }
    [[nodiscard]] const double* x() const noexcept(true) { return data_.data(); }
    [[nodiscard]] const double* y() const noexcept(true) { return data_.data() + size(); }
    [[nodiscard]] const double* z() const noexcept(true) { return data_.data() + 2 * size(); }
    [[nodiscard]] Vec3 get(std::size_t i) const noexcept(true);
    void set(const std::size_t i, const Vec3& v) noexcept(true);
    std::vector<double>& data() noexcept(true) { return data_; }
    [[nodiscard]] const std::vector<double>& data() const noexcept(true) { return data_; }

   private:
    std::vector<double> data_;
  };

  struct State {
    explicit State(const std::size_t n) noexcept(true) : position(n), velocity(n), force(n) {}
    Vectors position, velocity, force;
  };

  class Sum {
   public:
    void add(const double value);
    [[nodiscard]] double value() const noexcept(true) { return sum + correction; }

   private:
    double sum{}, correction{};
  };

  void initialize(State& state, double radius, double temperature, std::uint64_t seed) noexcept(true);
  // Exact free-flight billiard map for a sphere. Returns false for invalid state.
  bool reflected_drift(Vec3& position, Vec3& velocity, double radius, double dt) noexcept(true);
  void kick(State& state, double dt) noexcept(true);
  void drift(State& state, double radius, double dt);
  void thermostat(State& state, double temperature, double friction, double duration, std::uint64_t seed, std::uint64_t stream) noexcept(true);
  bool finite_state(const State& state);

  struct Observables {
    double temperature, kinetic, pair, background, background_self;
    double electrostatic, total;
  };
  Observables observe(const State& state, double pair_energy) noexcept(true);

}    // namespace bocp
