#pragma once

#include <array>
#include <exception>
#include <iostream>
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

  template <class Run>
  int mpi_main(int argc, char** argv, const char* program, const Run& run) {
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) { return 1; }
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    try {
      if (provided < MPI_THREAD_FUNNELED) { throw std::runtime_error("MPI_THREAD_FUNNELED is required"); }
      const int result = run(argc, argv, rank, ranks);
      return MPI_Finalize() == MPI_SUCCESS ? result : 1;
    } catch (const std::exception& error) {
      std::cerr << program << " rank " << rank << ": " << error.what() << '\n';
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
  }
}    // namespace bocp
