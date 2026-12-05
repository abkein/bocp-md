cmake_minimum_required(VERSION 3.20)
project(bocp VERSION 0.2.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(nlohmann_json REQUIRED)
find_package(adios2 CONFIG REQUIRED COMPONENTS CXX)
option(BOCP_FAST "Use -ffast-math" OFF)

# Propagate mode flags to every translation unit, including the tests, so header
# constexpr values agree across the complete program.
add_library(bocp_build_options INTERFACE)
if(BOCP_FAST)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "BOCP_FAST requires a GCC- or Clang-compatible compiler")
  endif()
  target_compile_options(bocp_build_options INTERFACE -ffast-math -fno-semantic-interposition)
endif()

add_library(bocp_core src/core.cpp src/config.cpp src/initialization.cpp)
target_link_libraries(bocp_core PUBLIC OpenMP::OpenMP_CXX bocp_build_options)
add_library(bocp_force src/force.cpp)
target_link_libraries(bocp_force PUBLIC bocp_core MPI::MPI_CXX)
add_library(bocp_trajectory src/trajectory.cpp)
target_link_libraries(bocp_trajectory PUBLIC bocp_core adios2::cxx)
add_library(bocp_profiles src/pressure.cpp src/radial.cpp)
target_link_libraries(bocp_profiles PUBLIC bocp_core)
add_executable(bocp-analyze src/analyze.cpp)
target_link_libraries(bocp-analyze PRIVATE bocp_trajectory bocp_profiles nlohmann_json::nlohmann_json MPI::MPI_CXX)
add_executable(bocp src/main.cpp)
target_link_libraries(bocp PRIVATE bocp_force bocp_trajectory nlohmann_json::nlohmann_json)
foreach(target bocp_core bocp_force bocp_trajectory bocp_profiles bocp-analyze bocp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-math-errno -fno-trapping-math)
  endif()
endforeach()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(core_tests tests/core_tests.cpp)
  target_link_libraries(core_tests PRIVATE bocp_core)
  add_test(NAME core_physics COMMAND core_tests)
  set_tests_properties(core_physics PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 90)
  add_executable(radial_tests tests/radial_tests.cpp)
  target_link_libraries(radial_tests PRIVATE bocp_profiles)
  add_test(NAME bulk_radial_counts COMMAND radial_tests)
  set_tests_properties(bulk_radial_counts PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=3" TIMEOUT 90)
  add_executable(initialization_tests tests/initialization_tests.cpp)
  target_link_libraries(initialization_tests PRIVATE bocp_core)
  add_test(NAME uniform_initialization COMMAND initialization_tests uniform)
  add_test(NAME bcc_convergence COMMAND initialization_tests bcc)
  set_tests_properties(uniform_initialization bcc_convergence PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 90)
  add_executable(mpi_tests tests/mpi_tests.cpp)
  target_link_libraries(mpi_tests PRIVATE bocp_force)
  add_executable(trajectory_tests tests/trajectory_tests.cpp)
  target_link_libraries(trajectory_tests PRIVATE bocp_trajectory bocp_force)
  add_executable(pressure_tests tests/pressure_tests.cpp)
  target_link_libraries(pressure_tests PRIVATE bocp_force bocp_profiles)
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
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_tests.py --binary $<TARGET_FILE:bocp> --analyzer $<TARGET_FILE:bocp-analyze>
    --trajectory-check $<TARGET_FILE:trajectory_tests>
    --mpiexec ${MPIEXEC_EXECUTABLE} --numproc-flag=${MPIEXEC_NUMPROC_FLAG}
    --work-dir ${CMAKE_CURRENT_BINARY_DIR}/test-runs)
  set_tests_properties(cli_and_parallel_runs PROPERTIES TIMEOUT 240 PROCESSORS 3
    ENVIRONMENT "OMP_NUM_THREADS=2;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")
endif()

include(GNUInstallDirs)
install(TARGETS bocp bocp-analyze RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
