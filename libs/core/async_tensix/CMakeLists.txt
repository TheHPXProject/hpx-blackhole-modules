# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http:#www.boost.org/LICENSE_1_0.txt)

if(NOT HPX_WITH_TENSIX)
  return()
endif()

set(async_tensix_headers
    hpx/async_tensix/core_pool.hpp
    hpx/async_tensix/datapar_backend.hpp
    hpx/async_tensix/detail/block_layout.hpp
    hpx/async_tensix/detail/core_lock.hpp
    hpx/async_tensix/detail/fence_each_core.hpp
    hpx/async_tensix/detail/kernel_lookup.hpp
    hpx/async_tensix/detail/range_command.hpp
    hpx/async_tensix/detail/tensix_tile.hpp
    hpx/async_tensix/device_memory.hpp
    hpx/async_tensix/device_ptr.hpp
    hpx/async_tensix/get_targets.hpp
    hpx/async_tensix/kernel/bind_kernel.hpp
    hpx/async_tensix/kernel/compute.hpp
    hpx/async_tensix/kernel/kernel_list.hpp
    hpx/async_tensix/kernel/program.hpp
    hpx/async_tensix/kernel/protocol.hpp
    hpx/async_tensix/kernel/zip_ptr.hpp
    hpx/async_tensix/target.hpp
    hpx/async_tensix/tensix_core.hpp
    hpx/async_tensix/tensix_executor.hpp
    hpx/async_tensix/tensix_scheduler.hpp
)

set(async_tensix_sources
    block_layout.cpp
    chunking_costs.cpp
    core_lock.cpp
    core_pool.cpp
    device_memory.cpp
    fence_each_core.cpp
    tensix_core.cpp
    ttsim_memory.cpp
)

# The replay of tt-metal's command lists on the card, see HPX_SetupTensix.cmake.
# tt_metal_replay is linked privately: replay.hpp doesn't include its headers.
# chip_memory.hpp does, so it isn't part of the module's global header, and
# those who include it link with TT::Metalium::Replay themselves.
set(async_tensix_replay_dependencies)
if(HPX_TENSIX_WITH_REPLAY)
  list(APPEND async_tensix_headers hpx/async_tensix/chip_memory.hpp
       hpx/async_tensix/replay.hpp
  )
  list(APPEND async_tensix_sources chip_memory.cpp replay.cpp)
  set(async_tensix_replay_dependencies TT::Metalium::Replay)
endif()

include(HPX_AddModule)
add_hpx_module(
  core async_tensix
  GLOBAL_HEADER_GEN ON
  EXCLUDE_FROM_GLOBAL_HEADER
    "hpx/async_tensix/chip_memory.hpp" "hpx/async_tensix/detail/core_lock.hpp"
    "hpx/async_tensix/detail/fence_each_core.hpp"
    "hpx/async_tensix/detail/tensix_tile.hpp"
  SOURCES ${async_tensix_sources}
  HEADERS ${async_tensix_headers}
  MODULE_DEPENDENCIES
    hpx_assertion
    hpx_config
    hpx_datastructures
    hpx_errors
    hpx_execution
    hpx_execution_base
    hpx_executors
    hpx_functional
    hpx_futures
    hpx_lock_registration
    hpx_runtime_local
    hpx_synchronization
    hpx_threading_base
    hpx_timing
    hpx_type_support
    hpx_util
  DEPENDENCIES ${CMAKE_DL_LIBS}
  PRIVATE_DEPENDENCIES ${async_tensix_replay_dependencies}
  CMAKE_SUBDIRS examples tests
)
