# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http:#www.boost.org/LICENSE_1_0.txt)

if(HPX_WITH_EXAMPLES)
  add_hpx_pseudo_target(examples.modules.tensix_algorithms)
  add_hpx_pseudo_dependencies(
    examples.modules examples.modules.tensix_algorithms
  )
  if(HPX_WITH_TESTS AND HPX_WITH_TESTS_EXAMPLES)
    add_hpx_pseudo_target(tests.examples.modules.tensix_algorithms)
    add_hpx_pseudo_dependencies(
      tests.examples.modules tests.examples.modules.tensix_algorithms
    )
  endif()
else()
  return()
endif()

# The program for the Tensix cores needs Tenstorrent's compiler
if(NOT HPX_TENSIX_CXX_COMPILER OR NOT HPX_TENSIX_OBJCOPY)
  return()
endif()

add_hpx_tensix_program(
  1d_stencil_4_tensix_kernel
  SOURCES 1d_stencil_4_tensix_kernel.cpp
  DEPENDS 1d_stencil_4_tensix_operators.hpp
)

set(example_programs 1d_stencil_4_tensix)

foreach(example_program ${example_programs})
  set(sources ${example_program}.cpp)

  source_group("Source Files" FILES ${sources})

  # add example executable
  add_hpx_executable(
    ${example_program} INTERNAL_FLAGS
    SOURCES ${sources} ${${example_program}_FLAGS}
    FOLDER "Examples/Modules/Core/TensixAlgorithms"
  )

  add_dependencies(${example_program} ${example_program}_kernel)

  add_hpx_example_target_dependencies(
    "modules.tensix_algorithms" ${example_program}
  )

  # in Tenstorrent's simulator, as the card may be in use
  if(HPX_WITH_TESTS
     AND HPX_WITH_TESTS_EXAMPLES
     AND HPX_TENSIX_TTSIM_LIBRARY
  )

    foreach(cores 1 4)
      add_hpx_example_test(
        "modules.tensix_algorithms" ${example_program}_ttsim_${cores}
        EXECUTABLE ${example_program}
        PSEUDO_DEPS_NAME ${example_program}
        THREADS_PER_LOCALITY 4
        ARGS --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
             --program=${CMAKE_CURRENT_BINARY_DIR}/${example_program}_kernel.bin
             --cores=${cores}
             --np=3
             --nx=100
             --nt=50
             --k=0.3
             --verify
      )
    endforeach()
  endif()
endforeach()
