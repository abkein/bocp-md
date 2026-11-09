#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bocp {

struct Vec3 {
    double x{}, y{}, z{};
    Vec3 operator+(Vec3 b) const;
    Vec3 operator-(Vec3 b) const;
    Vec3 operator*(double a) const;
};
double dot(Vec3 a, Vec3 b);
double norm(Vec3 a);

// Contiguous x[], y[], z[] storage, also used directly in MPI collectives.
class Vectors {
  public:
    explicit Vectors(std::size_t n = 0);
    std::size_t size() const { return data_.size() / 3; }
    double *x() { return data_.data(); }
    double *y() { return data_.data() + size(); }
    double *z() { return data_.data() + 2 * size(); }
    const double *x() const { return data_.data(); }
    const double *y() const { return data_.data() + size(); }
    const double *z() const { return data_.data() + 2 * size(); }
    Vec3 get(std::size_t i) const;
    void set(std::size_t i, Vec3 v);
    std::vector<double> &data() { return data_; }
    const std::vector<double> &data() const { return data_; }

  private:
    std::vector<double> data_;
};

struct State {
    explicit State(std::size_t n) : position(n), velocity(n), force(n) {}
    Vectors position, velocity, force;
};

class Sum {
  public:
    void add(double value);
    double value() const { return sum_ + correction_; }

  private:
    double sum_{}, correction_{};
};

void initialize(State &state, double radius, double temperature, std::uint64_t seed);
// Exact free-flight billiard map for a sphere. Returns false for invalid state.
bool reflected_drift(Vec3 &position, Vec3 &velocity, double radius, double dt);
void kick(State &state, double dt);
void drift(State &state, double radius, double dt);
void thermostat(State &state, double temperature, double friction, double duration,
                std::uint64_t seed, std::uint64_t stream);
bool finite_state(const State &state);

struct Observables {
    double temperature, kinetic, pair, background, background_self;
    double electrostatic, total;
};
Observables observe(const State &state, double pair_energy);

} // namespace bocp
