#pragma once

#include "core.hpp"
#include "schema.hpp"
#include <adios2/cxx/ADIOS.h>
#include <adios2/cxx/Engine.h>
#include <adios2/cxx/IO.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bocp {
  class TrajectoryWriter {
   public:
    TrajectoryWriter(const std::string& path, const Attributes& attributes, const bool overwrite, const bool async = false);
    void mark(const std::string& name, const double value) { pending_.emplace(name, value); }
    void write(const State& state, const std::uint64_t step, const std::uint64_t phase_step, const bool production, const double time,
               const double cumulative_impulse);
    void close();

   private:
    adios2::ADIOS adios_;
    adios2::IO io_;
    adios2::Engine engine_;
    std::size_t particles_;
    std::map<std::string, double> pending_;
  };

}    // namespace bocp
