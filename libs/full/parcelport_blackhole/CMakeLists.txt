# Copyright (c) 2026 Christopher Taylor
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

if(NOT (HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_BLACKHOLE))
  return()
endif()

# On the card's nodes, device_memcpy copies into the other nodes' memory with
# the X280's vector instructions, as large transfers. Without the vector
# extension it falls back to one 8-byte store at a time, which makes the
# parcelport much slower (1d_stencil_8 on the host and four nodes takes more
# than twice as long). The extension has to be on for everything built for the
# nodes (-march=rv64gcv, see the README), so only warn here.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
  include(CheckCXXSourceCompiles)

  # check_cxx_source_compiles keeps its result in the cache and doesn't check
  # again: the flags may have changed since (e.g. -march=rv64gcv added after the
  # warning), so check with the flags of every configuration.
  unset(HPX_PARCELPORT_BLACKHOLE_HAVE_RISCV_VECTOR CACHE)
  check_cxx_source_compiles(
    "#if !defined(__riscv_vector)
     #error no vector extension
     #endif
     int main() { return 0; }"
    HPX_PARCELPORT_BLACKHOLE_HAVE_RISCV_VECTOR
  )

  if(NOT HPX_PARCELPORT_BLACKHOLE_HAVE_RISCV_VECTOR)
    # hpx_warn puts a space between its arguments
    hpx_warn(
      "parcelport_blackhole: the compiler doesn't use the RISC-V vector"
      "extension, device_memcpy falls back to 8-byte stores and the"
      "parcelport is much slower. Build everything for the card's nodes"
      "with -march=rv64gcv."
    )
  endif()
endif()

set(parcelport_blackhole_headers
    hpx/parcelport_blackhole/device_memcpy.hpp
    hpx/parcelport_blackhole/locality.hpp
    hpx/parcelport_blackhole/mailbox_transport.hpp
    hpx/parcelport_blackhole/node_memory.hpp
)

set(parcelport_blackhole_sources host_card.cpp host_keeper.cpp node_memory.cpp
                                 parcelport_blackhole.cpp
)

include(HPX_AddModule)
add_hpx_module(
  full parcelport_blackhole
  GLOBAL_HEADER_GEN ON
  SOURCES ${parcelport_blackhole_sources}
  HEADERS ${parcelport_blackhole_headers}
  DEPENDENCIES hpx_core hpx_dependencies_boost
  MODULE_DEPENDENCIES hpx_actions hpx_command_line_handling hpx_parcelset
                      hpx_parcelset_base hpx_parcelport_mailbox
  CMAKE_SUBDIRS tests
)

set(HPX_STATIC_PARCELPORT_PLUGINS
    ${HPX_STATIC_PARCELPORT_PLUGINS} parcelport_blackhole
    CACHE INTERNAL "" FORCE
)
