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

  enum class Initialization : std::uint8_t { uniform, bcc };
  struct InitializationOptions {
    Initialization method = Initialization::uniform;
    double min_distance   = 0.1;
    std::size_t max_tries = 10000;
    Vec3 bcc_offset{};    // Fractions of the conventional cubic cell side.
  };
  struct InitializationReport {
    std::size_t bcc_iterations{};
  };
  double bcc_lattice_spacing() noexcept(true);
  InitializationReport initialize(State& state, const double radius, const double temperature, const std::uint64_t seed,
                                  const InitializationOptions& options = {});
  // Exact free-flight billiard map. On success, wall_impulse receives the total
  // outward normal momentum delivered to the wall by this ion (unit mass).
  bool reflected_drift(Vec3& position, Vec3& velocity, const double radius, const double dt, double* wall_impulse = nullptr) noexcept(true);
  void kick(State& state, const double dt) noexcept(true);
  // The particle state is replicated, so each rank obtains the full impulse.
  double drift(State& state, const double radius, const double dt);
  void thermostat(State& state, const double temperature, const double friction, const double duration, const std::uint64_t seed,
                  const std::uint64_t stream) noexcept(true);
  bool finite_state(const State& state) noexcept(true);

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
