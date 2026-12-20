#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace bocp {

  struct Vec3 {
    double x{}, y{}, z{};
    Vec3 operator+(const Vec3& b) const noexcept(true);
    Vec3 operator-(const Vec3& b) const noexcept(true);
    Vec3 operator*(const double a) const noexcept(true);
  };
  double dot(const Vec3& a, const Vec3& b) noexcept(true);
  double norm(const Vec3& a) noexcept(true);

  // Contiguous x[], y[], z[] storage, also used directly in MPI collectives.
  class Vectors {
   public:
    explicit Vectors(const std::size_t n = 0);
    [[nodiscard]] std::size_t size() const noexcept(true) { return data_.size() / 3; }
    double* x() noexcept(true) { return data_.data(); }
    double* y() noexcept(true) { return data_.data() + size(); }
    double* z() noexcept(true) { return data_.data() + 2 * size(); }
    [[nodiscard]] const double* x() const noexcept(true) { return data_.data(); }
    [[nodiscard]] const double* y() const noexcept(true) { return data_.data() + size(); }
    [[nodiscard]] const double* z() const noexcept(true) { return data_.data() + 2 * size(); }
    [[nodiscard]] Vec3 get(const std::size_t i) const noexcept(true);
    void set(const std::size_t i, const Vec3& v) noexcept(true);
    std::vector<double>& data() noexcept(true) { return data_; }
    [[nodiscard]] const std::vector<double>& data() const noexcept(true) { return data_; }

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
    [[nodiscard]] double value() const noexcept(true) { return sum + correction; }

   private:
    double sum{}, correction{};
  };

  inline constexpr std::array<const char*, 8> observable_names{
      "temperature",           "kinetic_per_ion", "pair_per_ion", "background_per_ion", "background_self_per_ion",
      "electrostatic_per_ion", "total_per_ion",   "pressure"};

  struct Observables {
    double temperature, kinetic, pair, background, background_self;
    double electrostatic, total, pressure;
    using Values = std::array<double, 8>;
    [[nodiscard]] Values values() const noexcept(true) {
      return {temperature, kinetic, pair, background, background_self, electrostatic, total, pressure};
    }
  };
  // wall_virial is the signed wall-on-ion impulse virial per unit simulation time.
  // With no supplied pair energy, recover it from the saved conservative forces.
  Observables observe(const State& state, const std::optional<double> pair_energy, const double wall_virial = 0.0) noexcept(true);

}    // namespace bocp
