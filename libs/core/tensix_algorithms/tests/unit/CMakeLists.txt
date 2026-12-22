# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

set(tests tensix_algorithms)

# HPX's vectorized algorithms with tensix_executor, see
# tensix_algorithms/datapar_algorithms.hpp
set(datapar_tests datapar_algorithms)
set(datapar_algorithms_PARAMETERS THREADS_PER_LOCALITY 4)

set(tensix_algorithms_PARAMETERS THREADS_PER_LOCALITY 4)

# The datapar loops with the host model of the tile pack: no Tensix core, so not
# run in ttsim below
set(host_tests
    datapar_fill_copy
    datapar_find
    datapar_for_each
    datapar_minmax
    datapar_reduce
    datapar_transform
    datapar_transform_reduce
)

# the test helpers of the module async_tensix
set(common_dir ${CMAKE_CURRENT_SOURCE_DIR}/../../../async_tensix/tests/common)

foreach(test ${tests} ${host_tests} ${datapar_tests})
  set(sources ${test}.cpp)

  source_group("Source Files" FILES ${sources})

  add_hpx_executable(
    ${test}_test INTERNAL_FLAGS
    SOURCES ${sources} ${${test}_FLAGS}
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Tests/Unit/Modules/Core/TensixAlgorithms"
  )

  add_hpx_unit_test("modules.tensix_algorithms" ${test} ${${test}_PARAMETERS})
endforeach()

# The datapar loops on the compute processors of the Tensix cores: with a thread
# that stands in for them, and with the real programs in ttsim. Without ttsim
# the programs are for a card (--on=card), also those that another build
# compiled for this one (HPX_TENSIX_PROGRAM_DIR), which must not have found
# ttsim either.
add_hpx_executable(
  compute_kernels_test INTERNAL_FLAGS
  SOURCES compute_kernels.cpp
  EXCLUDE_FROM_ALL
  HPX_PREFIX ${HPX_BUILD_PREFIX}
  FOLDER "Tests/Unit/Modules/Core/TensixAlgorithms"
)

add_hpx_unit_test(
  "modules.tensix_algorithms" compute_kernels THREADS_PER_LOCALITY 4
)

if(HPX_TENSIX_PROGRAM_DIR
   OR (HPX_TENSIX_CXX_COMPILER
       AND HPX_TENSIX_OBJCOPY
       AND tt_metal_llk_FOUND)
)
  set(simulator)
  if(HPX_TENSIX_TTSIM_LIBRARY)
    set(simulator SIMULATOR)
  endif()

  target_compile_definitions(
    compute_kernels_test PRIVATE COMPUTE_KERNELS_PROGRAMS
  )

  add_hpx_tensix_program(
    compute_kernels_program
    COMPUTE_HEADER compute_kernels.hpp
    COMPUTE_NAMESPACE tiles ${simulator}
    TARGET compute_kernels_test
  )
  add_hpx_tensix_program(
    compute_control_program
    COMPUTE_HEADER compute_kernels.hpp
    COMPUTE_NAMESPACE tiles
    COMPUTE_FLAGS -DCOMPUTE_KERNELS_CONTROL ${simulator}
    TARGET compute_kernels_test
  )
  add_hpx_tensix_program(
    compute_disturb_program
    COMPUTE_HEADER compute_disturb.hpp
    COMPUTE_NAMESPACE disturb ${simulator}
    TARGET compute_kernels_test
  )

  if(HPX_TENSIX_TTSIM_LIBRARY)
    foreach(test loops mixed restart control)
      set(args --test=${test})
      if(test STREQUAL "control")
        set(args --test=loops --control)
      endif()
      add_hpx_unit_test(
        "modules.tensix_algorithms" compute_kernels_${test}_ttsim
        EXECUTABLE compute_kernels
        PSEUDO_DEPS_NAME compute_kernels
        THREADS_PER_LOCALITY 4
        ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY} ${args}
      )
    endforeach()
  endif()
endif()

# HPX's vectorized algorithms with the real program of the compute processors,
# in ttsim (or for a card, see compute_kernels above)
if(HPX_WITH_DATAPAR
   AND (HPX_TENSIX_PROGRAM_DIR
        OR (HPX_TENSIX_CXX_COMPILER
            AND HPX_TENSIX_OBJCOPY
            AND tt_metal_llk_FOUND))
)
  set(simulator)
  if(HPX_TENSIX_TTSIM_LIBRARY)
    set(simulator SIMULATOR)
  endif()

  target_compile_definitions(
    datapar_algorithms_test PRIVATE DATAPAR_ALGORITHMS_PROGRAM
  )
  add_hpx_tensix_program(
    datapar_algorithms_program
    COMPUTE_HEADER datapar_algorithms.hpp
    COMPUTE_NAMESPACE app ${simulator}
    TARGET datapar_algorithms_test
  )

  if(HPX_TENSIX_TTSIM_LIBRARY)
    add_hpx_unit_test(
      "modules.tensix_algorithms" datapar_algorithms_ttsim
      EXECUTABLE datapar_algorithms
      PSEUDO_DEPS_NAME datapar_algorithms
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
    )
  endif()
endif()

# Must not compile, with the message of the static_assert that says why: with
# HPX whose executors can name a datapar backend only
if(HPX_WITH_DATAPAR
   AND EXISTS
       "${HPX_SOURCE_DIR}/libs/core/execution/include/hpx/execution/traits/policy_datapar_backend.hpp"
)
  add_hpx_unit_compile_test(
    "modules.tensix_algorithms" fail_par_not_simd_safe
    SOURCES fail_par_not_simd_safe.cpp
    FOLDER "Tests/Unit/Modules/Core/TensixAlgorithms/CompileOnly"
  )
  set_tests_properties(
    tests.unit.modules.tensix_algorithms.fail_par_not_simd_safe
    PROPERTIES PASS_REGULAR_EXPRESSION "functions that may take packs"
  )
endif()

# The same with the real program for the Tensix cores, in Tenstorrent's
# simulator
if(HPX_TENSIX_CXX_COMPILER
   AND HPX_TENSIX_OBJCOPY
   AND HPX_TENSIX_TTSIM_LIBRARY
)

  add_hpx_tensix_program(
    tensix_algorithms_test_program
    SOURCES ${common_dir}/test_program.cpp
    DEPENDS ${common_dir}/test_kernels.hpp
  )

  foreach(test ${tests})
    add_dependencies(${test}_test tensix_algorithms_test_program)

    add_hpx_unit_test(
      "modules.tensix_algorithms" ${test}_ttsim
      EXECUTABLE ${test}
      PSEUDO_DEPS_NAME ${test}
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim
           --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
           --program=${CMAKE_CURRENT_BINARY_DIR}/tensix_algorithms_test_program.bin
    )
  endforeach()
endif()
