# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

set(benchmarks tensix_executor_overhead)

# only to see that it runs; a measurement needs more
set(tensix_executor_overhead_PARAMETERS ARGS --iterations=1000)

foreach(benchmark ${benchmarks})
  set(sources ${benchmark}.cpp)

  source_group("Source Files" FILES ${sources})

  add_hpx_executable(
    ${benchmark}_test INTERNAL_FLAGS
    SOURCES ${sources} ${${benchmark}_FLAGS}
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Benchmarks/Modules/Core/TensixAlgorithms"
  )

  add_hpx_performance_test(
    "modules.tensix_algorithms" ${benchmark} ${${benchmark}_PARAMETERS}
  )
endforeach()

# HPX's benchmark of the datapar algorithms with tensix_executor; it includes
# HPX's driver from HPX's source tree
set(benchmark_datapar_algorithms_driver
    "${HPX_SOURCE_DIR}/libs/core/algorithms/tests/performance"
)
if(HPX_WITH_DATAPAR
   AND EXISTS
       "${benchmark_datapar_algorithms_driver}/benchmark_datapar_algorithms.hpp"
)
  add_hpx_executable(
    benchmark_datapar_algorithms_tensix_test INTERNAL_FLAGS
    SOURCES benchmark_datapar_algorithms_tensix.cpp
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Benchmarks/Modules/Core/TensixAlgorithms"
  )
  target_include_directories(
    benchmark_datapar_algorithms_tensix_test
    PRIVATE ${benchmark_datapar_algorithms_driver}
  )

  # only to see that it runs, with threads in place of the cores
  add_hpx_performance_test(
    "modules.tensix_algorithms" benchmark_datapar_algorithms_tensix
    ARGS --algorithms=group4,elements --max_exp=12 --min_runs=1 --min_time=0
         --cores=2
  )

  # the program for the Tensix cores: the kernels of the datapar algorithms test
  # (see there, and compute_kernels in ../unit, for a card)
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
      benchmark_datapar_algorithms_tensix_test
      PRIVATE BENCHMARK_DATAPAR_ALGORITHMS_TENSIX_PROGRAM
    )
    add_hpx_tensix_program(
      benchmark_datapar_algorithms_tensix_program
      COMPUTE_HEADER ../unit/datapar_algorithms.hpp
      COMPUTE_NAMESPACE app ${simulator}
      TARGET benchmark_datapar_algorithms_tensix_test
    )
  endif()
endif()
