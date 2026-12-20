# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http:#www.boost.org/LICENSE_1_0.txt)

set(tests tensix_algorithms tensix_core_pool tensix_executor)

# Needs no Tensix core, so it isn't run in ttsim below
set(host_tests tensix_core_lock)

set(tensix_algorithms_PARAMETERS THREADS_PER_LOCALITY 4)
set(tensix_core_pool_PARAMETERS THREADS_PER_LOCALITY 4)
set(tensix_executor_PARAMETERS THREADS_PER_LOCALITY 4)

foreach(test ${tests} ${host_tests})
  set(sources ${test}.cpp)

  source_group("Source Files" FILES ${sources})

  add_hpx_executable(
    ${test}_test INTERNAL_FLAGS
    SOURCES ${sources} ${${test}_FLAGS}
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Tests/Unit/Modules/Core/AsyncTensix"
  )

  add_hpx_unit_test("modules.async_tensix" ${test} ${${test}_PARAMETERS})
endforeach()

# The same with the real program for the Tensix cores, in Tenstorrent's
# simulator
if(HPX_TENSIX_CXX_COMPILER
   AND HPX_TENSIX_OBJCOPY
   AND HPX_TENSIX_TTSIM_LIBRARY
)

  add_hpx_tensix_program(
    tensix_test_program
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/../common/test_program.cpp
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../common/test_kernels.hpp
  )

  foreach(test ${tests})
    add_dependencies(${test}_test tensix_test_program)

    add_hpx_unit_test(
      "modules.async_tensix" ${test}_ttsim
      EXECUTABLE ${test}
      PSEUDO_DEPS_NAME ${test}
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
           --program=${CMAKE_CURRENT_BINARY_DIR}/tensix_test_program.bin
    )
  endforeach()
endif()

# Kernels compiled for both sides by add_hpx_tensix_program, with the program
# built into the test. It is compared with the file, and run in ttsim.
if(HPX_TENSIX_CXX_COMPILER AND HPX_TENSIX_OBJCOPY)

  add_hpx_executable(
    tensix_kernels_test INTERNAL_FLAGS
    SOURCES tensix_kernels.cpp
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Tests/Unit/Modules/Core/AsyncTensix"
  )

  add_hpx_tensix_program(
    test_call_kernels
    HEADER ../common/test_kernels.hpp
    CALL sum_below scale_both times<2> times<3>
    TARGET tensix_kernels_test
  )

  set(program ${CMAKE_CURRENT_BINARY_DIR}/test_call_kernels.bin)

  add_hpx_unit_test(
    "modules.async_tensix" tensix_kernels
    THREADS_PER_LOCALITY 4
    ARGS --program=${program}
  )

  if(HPX_TENSIX_TTSIM_LIBRARY)
    add_hpx_unit_test(
      "modules.async_tensix" tensix_kernels_ttsim
      EXECUTABLE tensix_kernels
      PSEUDO_DEPS_NAME tensix_kernels
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY} --program=${program}
    )
  endif()
endif()
