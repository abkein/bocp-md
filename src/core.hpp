#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bocp {

  struct Vec3 {
    double x{}, y{}, z{};
    Vec3 operator+(const Vec3& b) const;
    Vec3 operator-(const Vec3& b) const;
    Vec3 operator*(const double a) const;
  };
  double dot(const Vec3& a, const Vec3& b);
  double norm(const Vec3& a);

  // Contiguous x[], y[], z[] storage, also used directly in MPI collectives.
  class Vectors {
   public:
    explicit Vectors(const std::size_t n = 0);
    [[nodiscard]] std::size_t size() const { return data_.size() / 3; }
    double* x() { return data_.data(); }
    double* y() { return data_.data() + size(); }
    double* z() { return data_.data() + 2 * size(); }
    [[nodiscard]] const double* x() const { return data_.data(); }
    [[nodiscard]] const double* y() const { return data_.data() + size(); }
    [[nodiscard]] const double* z() const { return data_.data() + 2 * size(); }
    [[nodiscard]] Vec3 get(std::size_t i) const;
    void set(const std::size_t i, const Vec3& v);
    std::vector<double>& data() { return data_; }
    [[nodiscard]] const std::vector<double>& data() const { return data_; }

   private:
    std::vector<double> data_;
  };

  struct State {
    explicit State(const std::size_t n) : position(n), velocity(n), force(n) {}
    Vectors position, velocity, force;
  };

  class Sum {
   public:
    void add(const double value);
    [[nodiscard]] double value() const { return sum_ + correction_; }

   private:
    double sum_{}, correction_{};
  };

  void initialize(State& state, const double radius, const double temperature, const std::uint64_t seed);
  // Exact free-flight billiard map for a sphere. Returns false for invalid state.
  bool reflected_drift(Vec3& position, Vec3& velocity, const double radius, const double dt);
  void kick(State& state, const double dt);
  void drift(State& state, const double radius, const double dt);
  void thermostat(State& state, double temperature, double friction, double duration, std::uint64_t seed, std::uint64_t stream);
  bool finite_state(const State& state);

  struct Observables {
    double temperature, kinetic, pair, background, background_self;
    double electrostatic, total;
  };
  Observables observe(const State& state, double pair_energy);

}    // namespace bocp
