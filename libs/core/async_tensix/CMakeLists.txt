# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http:#www.boost.org/LICENSE_1_0.txt)

if(NOT HPX_WITH_TENSIX)
  return()
endif()

set(async_tensix_headers
    hpx/async_tensix/algorithms.hpp
    hpx/async_tensix/block_allocator.hpp
    hpx/async_tensix/core_pool.hpp
    hpx/async_tensix/detail/block_layout.hpp
    hpx/async_tensix/detail/core_lock.hpp
    hpx/async_tensix/detail/kernel_lookup.hpp
    hpx/async_tensix/detail/tensix_tile.hpp
    hpx/async_tensix/device_memory.hpp
    hpx/async_tensix/device_ptr.hpp
    hpx/async_tensix/get_targets.hpp
    hpx/async_tensix/kernel/bind_kernel.hpp
    hpx/async_tensix/kernel/kernel_list.hpp
    hpx/async_tensix/kernel/program.hpp
    hpx/async_tensix/kernel/protocol.hpp
    hpx/async_tensix/target.hpp
    hpx/async_tensix/target_ptr.hpp
    hpx/async_tensix/tensix_core.hpp
    hpx/async_tensix/tensix_executor.hpp
    hpx/async_tensix/traits/access_target.hpp
    hpx/async_tensix/transfer.hpp
    hpx/async_tensix/value_proxy.hpp
)

set(async_tensix_sources block_layout.cpp core_lock.cpp core_pool.cpp
                         device_memory.cpp tensix_core.cpp ttsim_memory.cpp
)

include(HPX_AddModule)
add_hpx_module(
  core async_tensix
  GLOBAL_HEADER_GEN ON
  EXCLUDE_FROM_GLOBAL_HEADER "hpx/async_tensix/detail/core_lock.hpp"
                             "hpx/async_tensix/detail/tensix_tile.hpp"
  SOURCES ${async_tensix_sources}
  HEADERS ${async_tensix_headers}
  MODULE_DEPENDENCIES
    hpx_algorithms
    hpx_assertion
    hpx_compute_local
    hpx_config
    hpx_datastructures
    hpx_errors
    hpx_execution
    hpx_execution_base
    hpx_executors
    hpx_functional
    hpx_futures
    hpx_iterator_support
    hpx_runtime_local
    hpx_synchronization
    hpx_thread_support
    hpx_threading_base
    hpx_timing
    hpx_type_support
  DEPENDENCIES ${CMAKE_DL_LIBS}
  CMAKE_SUBDIRS examples tests
)
