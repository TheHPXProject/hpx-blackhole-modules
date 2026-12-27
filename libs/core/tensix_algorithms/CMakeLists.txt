# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

if(NOT HPX_WITH_TENSIX)
  return()
endif()

# The datapar loops in datapar/ are plain C++ for the Tensix programs (and, with
# the host model of the tile pack, for tests on the CPU): they include no header
# of HPX, and the global header of the module leaves them out. So does it leave
# out datapar_algorithms.hpp, which includes them.
set(tensix_algorithms_headers
    hpx/tensix_algorithms/algorithms.hpp
    hpx/tensix_algorithms/block_allocator.hpp
    hpx/tensix_algorithms/datapar/chunks.hpp
    hpx/tensix_algorithms/datapar/copy.hpp
    hpx/tensix_algorithms/datapar/count.hpp
    hpx/tensix_algorithms/datapar/detail/convert_step.hpp
    hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp
    hpx/tensix_algorithms/datapar/fill.hpp
    hpx/tensix_algorithms/datapar/find.hpp
    hpx/tensix_algorithms/datapar/for_each.hpp
    hpx/tensix_algorithms/datapar/minmax.hpp
    hpx/tensix_algorithms/datapar/mismatch.hpp
    hpx/tensix_algorithms/datapar/reduce.hpp
    hpx/tensix_algorithms/datapar/replace.hpp
    hpx/tensix_algorithms/datapar/result_types.hpp
    hpx/tensix_algorithms/datapar/transform.hpp
    hpx/tensix_algorithms/datapar/transform_reduce.hpp
    hpx/tensix_algorithms/datapar_algorithms.hpp
    hpx/tensix_algorithms/target_ptr.hpp
    hpx/tensix_algorithms/traits/access_target.hpp
    hpx/tensix_algorithms/transfer.hpp
    hpx/tensix_algorithms/value_proxy.hpp
)

include(HPX_AddModule)
add_hpx_module(
  core tensix_algorithms
  GLOBAL_HEADER_GEN ON
  EXCLUDE_FROM_GLOBAL_HEADER
    "hpx/tensix_algorithms/datapar/chunks.hpp"
    "hpx/tensix_algorithms/datapar/copy.hpp"
    "hpx/tensix_algorithms/datapar/count.hpp"
    "hpx/tensix_algorithms/datapar/fill.hpp"
    "hpx/tensix_algorithms/datapar/find.hpp"
    "hpx/tensix_algorithms/datapar/for_each.hpp"
    "hpx/tensix_algorithms/datapar/minmax.hpp"
    "hpx/tensix_algorithms/datapar/mismatch.hpp"
    "hpx/tensix_algorithms/datapar/reduce.hpp"
    "hpx/tensix_algorithms/datapar/replace.hpp"
    "hpx/tensix_algorithms/datapar/result_types.hpp"
    "hpx/tensix_algorithms/datapar/transform.hpp"
    "hpx/tensix_algorithms/datapar/transform_reduce.hpp"
    "hpx/tensix_algorithms/datapar_algorithms.hpp"
  HEADERS ${tensix_algorithms_headers}
  MODULE_DEPENDENCIES
    hpx_algorithms
    hpx_async_tensix
    hpx_compute_local
    hpx_config
    hpx_datastructures
    hpx_errors
    hpx_execution
    hpx_execution_base
    hpx_functional
    hpx_futures
    hpx_iterator_support
    hpx_tensix_execution
    hpx_thread_support
    hpx_threading_base
    hpx_timing
  CMAKE_SUBDIRS examples tests tuner
)
