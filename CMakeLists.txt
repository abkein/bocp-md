cmake_minimum_required(VERSION 3.20)
project(bocp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(nlohmann_json REQUIRED)
option(BOCP_NATIVE_ARCH "Optimize for the build CPU (requires compatible compute nodes)" OFF)
option(BOCP_FAST "Use -ffast-math" OFF)
option(BOCP_CHECK_MPI "Check MPI return codes in per-step force calculations" ON)

# Propagate mode flags to every translation unit, including the tests, so header
# constexpr values agree across the complete program.
add_library(bocp_build_options INTERFACE)
if(BOCP_CHECK_MPI)
  target_compile_definitions(bocp_build_options INTERFACE BOCP_CHECK_MPI_HOT=1)
endif()
if(BOCP_FAST)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "BOCP_FAST requires a GCC- or Clang-compatible compiler")
  endif()
  target_compile_options(bocp_build_options INTERFACE -ffast-math -fno-semantic-interposition)
endif()

add_library(bocp_core src/core.cpp src/config.cpp src/initialization.cpp src/pressure.cpp)
target_link_libraries(bocp_core PUBLIC OpenMP::OpenMP_CXX bocp_build_options)
add_library(bocp_force src/force.cpp)
target_link_libraries(bocp_force PUBLIC bocp_core MPI::MPI_CXX)
add_executable(bocp src/main.cpp)
target_link_libraries(bocp PRIVATE bocp_force nlohmann_json::nlohmann_json)
foreach(target bocp_core bocp_force bocp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-math-errno -fno-trapping-math)
    if(BOCP_NATIVE_ARCH)
      target_compile_options(${target} PRIVATE -march=native)
    endif()
  endif()
endforeach()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(core_tests tests/core_tests.cpp)
  target_link_libraries(core_tests PRIVATE bocp_core)
  add_test(NAME core_physics COMMAND core_tests)
  set_tests_properties(core_physics PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 90)
  add_executable(initialization_tests tests/initialization_tests.cpp)
  target_link_libraries(initialization_tests PRIVATE bocp_core)
  add_test(NAME uniform_initialization COMMAND initialization_tests uniform)
  add_test(NAME bcc_convergence COMMAND initialization_tests bcc)
  set_tests_properties(uniform_initialization bcc_convergence PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 90)
  add_executable(mpi_tests tests/mpi_tests.cpp)
  target_link_libraries(mpi_tests PRIVATE bocp_force)
  add_executable(pressure_tests tests/pressure_tests.cpp)
  target_link_libraries(pressure_tests PRIVATE bocp_force)
  foreach(ranks 1 2 3)
    add_test(NAME forces_mpi_${ranks} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
      ${ranks} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mpi_tests> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(forces_mpi_${ranks} PROPERTIES TIMEOUT 90 PROCESSORS ${ranks}
      ENVIRONMENT "OMP_NUM_THREADS=2;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")
    add_test(NAME pressure_mpi_${ranks} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
      ${ranks} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:pressure_tests> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(pressure_mpi_${ranks} PROPERTIES TIMEOUT 90 PROCESSORS ${ranks}
      ENVIRONMENT "OMP_NUM_THREADS=2;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")
  endforeach()
  add_test(NAME cli_and_parallel_runs COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_tests.py --binary $<TARGET_FILE:bocp>
    --mpiexec ${MPIEXEC_EXECUTABLE} --numproc-flag=${MPIEXEC_NUMPROC_FLAG}
    --work-dir ${CMAKE_CURRENT_BINARY_DIR}/test-runs)
  set_tests_properties(cli_and_parallel_runs PROPERTIES TIMEOUT 120 PROCESSORS 3
    ENVIRONMENT "OMP_NUM_THREADS=2;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")
endif()

include(GNUInstallDirs)
install(TARGETS bocp RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
