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
option(BOCP_NATIVE_ARCH "Optimize for the build CPU (requires compatible compute nodes)" OFF)

add_library(bocp_core src/core.cpp src/config.cpp)
target_include_directories(bocp_core PUBLIC include)
target_link_libraries(bocp_core PUBLIC OpenMP::OpenMP_CXX)
add_library(bocp_force src/force.cpp)
target_link_libraries(bocp_force PUBLIC bocp_core MPI::MPI_CXX)
add_executable(bocp src/main.cpp)
target_link_libraries(bocp PRIVATE bocp_force)
foreach(target bocp_core bocp_force bocp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-math-errno)
    if(BOCP_NATIVE_ARCH)
      target_compile_options(${target} PRIVATE -march=native)
    endif()
  endif()
endforeach()
# Permit SIMD predication without relying on floating-point exception traps.
# NaN/Inf detection stays enabled; no fast-math or reassociation is requested.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(bocp_force PRIVATE -fno-trapping-math)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(core_tests tests/core_tests.cpp)
  target_link_libraries(core_tests PRIVATE bocp_core)
  add_test(NAME core_physics COMMAND core_tests)
  set_tests_properties(core_physics PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 90)
  add_executable(mpi_tests tests/mpi_tests.cpp)
  target_link_libraries(mpi_tests PRIVATE bocp_force)
  foreach(ranks 1 2 3)
    add_test(NAME forces_mpi_${ranks} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
      ${ranks} ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mpi_tests> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(forces_mpi_${ranks} PROPERTIES TIMEOUT 90 PROCESSORS ${ranks}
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
