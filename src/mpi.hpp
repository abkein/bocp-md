#pragma once
#include <array>
#include <mpi.h>
#include <stdexcept>
#include <string>

namespace bocp {
  inline void mpi_check(const int result, const char* operation) {
    if (result == MPI_SUCCESS) { return; }
    std::array<char, MPI_MAX_ERROR_STRING> message{};
    int length = 0;
    MPI_Error_string(result, message.data(), &length);
    throw std::runtime_error(std::string(operation) + ": " + std::string(message.data(), length));
  }

}    // namespace bocp
