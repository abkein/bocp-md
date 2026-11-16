#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace bocp {
  struct Config {
    std::size_t particles{};
    double gamma = 1.0, dt = 0.01, friction    = 0.09;
    std::uint64_t equil_steps{}, steps{}, seed = 1, sample_every = 100;
    int threads{}, benchmark_repeats = 3;
    bool benchmark{}, overwrite{}, help{};
    std::string output = "bocp.csv";
  };
  Config parse_config(int argc, char** argv);
  std::string usage() noexcept(true);
}    // namespace bocp
