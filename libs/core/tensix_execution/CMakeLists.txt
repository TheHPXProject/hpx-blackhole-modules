# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

if(NOT HPX_WITH_TENSIX)
  return()
endif()

# The tile pack is plain C++ for the Tensix programs (and, with its host model,
# for tests on the CPU): it includes no header of HPX, and the global header of
# the module leaves it out
set(tensix_execution_headers
    hpx/tensix_execution/compute_program.hpp
    hpx/tensix_execution/datapar/detail/device.hpp
    hpx/tensix_execution/datapar/detail/dst_slots.hpp
    hpx/tensix_execution/datapar/detail/host.hpp
    hpx/tensix_execution/datapar/simd.hpp
)

include(HPX_AddModule)
add_hpx_module(
  core tensix_execution
  GLOBAL_HEADER_GEN ON
  EXCLUDE_FROM_GLOBAL_HEADER "hpx/tensix_execution/compute_program.hpp"
                             "hpx/tensix_execution/datapar/simd.hpp"
  HEADERS ${tensix_execution_headers}
  MODULE_DEPENDENCIES hpx_async_tensix hpx_config
  CMAKE_SUBDIRS tests
)
