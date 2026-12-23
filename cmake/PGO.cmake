set(BOCP_PGO_MODE off CACHE STRING "GCC profile-guided optimization stage")
set_property(CACHE BOCP_PGO_MODE PROPERTY STRINGS off generate use)
if(BOCP_PGO_MODE STREQUAL "off")
  # On Fisher, wider vectors won without feedback. GCC's own width won with PGO.
  # This preference only uses instructions already enabled by the target toolchain.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86)$")
    target_compile_options(bocp_force PRIVATE $<$<CONFIG:Release>:-mprefer-vector-width=256>)
    target_link_options(bocp PRIVATE $<$<CONFIG:Release>:-mprefer-vector-width=256>)
  endif()
  return()
endif()
if(NOT BOCP_PGO_MODE MATCHES "^(generate|use)$")
  message(FATAL_ERROR "BOCP_PGO_MODE must be off, generate or use")
endif()
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "BOCP PGO requires GCC")
endif()

set(profile_dir "${CMAKE_CURRENT_BINARY_DIR}/pgo-data")
if(BOCP_PGO_MODE STREQUAL "generate")
  set(profile_flags "-fprofile-generate=${profile_dir}" -fprofile-update=atomic)
  # Test executables can link the instrumented libraries as well.
  target_link_options(bocp_build_options INTERFACE "-fprofile-generate=${profile_dir}")
else()
  set(profile_flags "-fprofile-use=${profile_dir}" -Werror=missing-profile -Werror=coverage-mismatch)
endif()
foreach(target IN LISTS bocp_targets)
  target_compile_options(${target} PRIVATE ${profile_flags})
  target_link_options(${target} PRIVATE ${profile_flags})
endforeach()

if(BOCP_PGO_MODE STREQUAL "generate")
  # Sequential single-rank runs accumulate feedback in one directory. The two
  # OpenMP workers update shared counters atomically.
  set(train "${CMAKE_COMMAND}" -E env OMP_NUM_THREADS=2 OMP_DYNAMIC=false OMP_PROC_BIND=false
      "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS})
  set(driver ${train} $<TARGET_FILE:bocp> ${MPIEXEC_POSTFLAGS})
  set(analyzer ${train} $<TARGET_FILE:bocp-analyze> ${MPIEXEC_POSTFLAGS})
  set(training_dir "${CMAKE_CURRENT_BINARY_DIR}/pgo-training")
  file(MAKE_DIRECTORY "${training_dir}")
  add_custom_target(train-pgo
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${profile_dir}"
    COMMAND ${driver} --particles 4096 --gamma 9 --init uniform --seed 371091
      --benchmark --benchmark-repeats 3 --output force.csv --overwrite
    COMMAND ${driver} --particles 3072 --gamma 8 --init uniform --seed 371103 --dt .004
        --equil-steps 10 --steps 20 --sample-every 3 --dump-every 2 --output sparse.csv --overwrite
    COMMAND ${driver} --particles 2048 --gamma 21 --init uniform --seed 371137 --dt .002
      --equil-steps 20 --steps 40 --sample-every 1 --dump-every 1 --output dense.csv --overwrite
    COMMAND ${analyzer} sparse.bp --pressure-spheres 1 --output-prefix outer --overwrite
    COMMAND ${analyzer} sparse.bp --pressure-spheres 220 --output-prefix p220 --overwrite
    COMMAND ${analyzer} dense.bp --pressure-spheres 880 --output-prefix p880 --overwrite
    COMMAND ${analyzer} sparse.bp --whole-system --pressure-spheres 29 --fc-bins 29 --fp-dr .25
      --g-dr .25 --g-smax 2 --g-mode core --g-core-radius 8 --output-prefix mixed --overwrite
    COMMAND ${analyzer} dense.bp --ik-shells 4 --last-step 2 --output-prefix ik-direct --overwrite
    COMMAND ${analyzer} dense.bp --ik-shells 64 --ik-algorithm accelerated --last-step 2 --output-prefix ik-accelerated --overwrite
    WORKING_DIRECTORY "${training_dir}"
    DEPENDS bocp bocp-analyze VERBATIM USES_TERMINAL)
endif()
