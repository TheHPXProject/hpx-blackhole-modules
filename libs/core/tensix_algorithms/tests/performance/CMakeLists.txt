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
