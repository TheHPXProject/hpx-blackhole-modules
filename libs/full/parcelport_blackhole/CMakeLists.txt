# Copyright (c) 2026 Christopher Taylor
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

if(NOT (HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_BLACKHOLE))
  return()
endif()

set(parcelport_blackhole_headers
    hpx/parcelport_blackhole/device_memcpy.hpp
    hpx/parcelport_blackhole/locality.hpp
    hpx/parcelport_blackhole/mailbox_transport.hpp
    hpx/parcelport_blackhole/node_memory.hpp
)

set(parcelport_blackhole_sources host_card.cpp node_memory.cpp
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
