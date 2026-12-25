# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# The tensix area of hpx_tune (tensix_area.cpp), added to the tool with
# hpx_add_tuner_area, and the program that times its loops on the Tensix cores
# (tensix_launch_costs), which the area starts from the tool's directory. Only
# with the tool, and an HPX that lets modules add areas to it.
if(NOT HPX_WITH_TUNING_TOOL)
  return()
endif()
include(HPX_AddTunerArea OPTIONAL RESULT_VARIABLE tuner_area_found)
if(NOT tuner_area_found)
  return()
endif()

add_hpx_executable(
  tensix_launch_costs INTERNAL_FLAGS
  SOURCES tensix_launch_costs.cpp
  HEADERS tensix_launch_kernels.hpp
  HPX_PREFIX ${HPX_BUILD_PREFIX}
  FOLDER "Tools/Tuners"
)

# the program for the Tensix cores, as for the benchmarks: compiled here, or
# taken from a build on a host (HPX_TENSIX_PROGRAM_DIR); without it the program
# runs on threads only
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
    tensix_launch_costs PRIVATE TENSIX_LAUNCH_COSTS_PROGRAM
  )
  add_hpx_tensix_program(
    tensix_launch_costs_program
    COMPUTE_HEADER tensix_launch_kernels.hpp
    COMPUTE_NAMESPACE tensix_launch ${simulator}
    TARGET tensix_launch_costs
  )
endif()

hpx_add_tuner_area(
  tensix
  SOURCES tensix_area.cpp
  HEADERS tensix_area.hpp
)

# the smoke test: the tool on threads, and its check
if(HPX_WITH_TESTS AND HPX_WITH_TESTS_UNIT)
  add_hpx_executable(
    tensix_area_test INTERNAL_FLAGS
    SOURCES tensix_area_test.cpp
    EXCLUDE_FROM_ALL
    FOLDER "Tests/Unit/Modules/Core/TensixAlgorithms"
  )
  # the tool, defined after the modules, and the program the area starts
  add_dependencies(tensix_area_test hpx_tune tensix_launch_costs)
  target_compile_definitions(
    tensix_area_test
    PRIVATE "HPX_TUNE_EXECUTABLE=\"$<TARGET_FILE:hpx_tune>\""
            "TENSIX_AREA_TEST_DIRECTORY=\"${CMAKE_CURRENT_BINARY_DIR}\""
  )
  add_hpx_unit_test("modules.tensix_algorithms" tensix_area)
endif()
