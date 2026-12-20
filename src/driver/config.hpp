#pragma once

#include "core.hpp"
#include "dynamics.hpp"

#include <cstddef>
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace bocp {
  struct Config {
    std::size_t particles{};
    double gamma = 1.0, dt = 0.01, friction    = 0.09;
    std::uint64_t equil_steps{}, steps{}, seed = 1, sample_every = 100;
    int threads{}, benchmark_repeats = 3;
    bool benchmark{}, overwrite{}, help{};
    std::string output = "bocp.csv";
    std::string metadata_output, id;
    bool in_place{};
    std::uint64_t dump_every{};
    bool dump_equilibration{}, dump_async{};
    std::string dump_output;
    InitializationOptions initialization{};
  };
  Config parse_config(const int argc, char** argv, const int rank);
  nlohmann::json parameters(const Config& config);
}    // namespace bocp
