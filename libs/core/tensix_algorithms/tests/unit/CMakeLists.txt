# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

set(tests tensix_algorithms)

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

foreach(test ${tests} ${host_tests})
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
