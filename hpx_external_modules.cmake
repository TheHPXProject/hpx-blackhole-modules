# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Lists the modules for HPX, see the CMake option HPX_WITH_EXTERNAL_MODULES. The
# options of the modules are defined here as well.

hpx_add_external_modules(
  blackhole
  MINIMUM_HPX_VERSION 2.1.0
  CORE async_tensix tensix_execution tensix_algorithms
  FULL parcelport_blackhole
  PACKAGE_INCLUDES HPX_SetupTensix
)

hpx_option(
  HPX_WITH_TENSIX
  BOOL
  "Enable support for the Tensix cores of Tenstorrent Blackhole cards, for applications that run on the CPUs of the card (default: ON)"
  ON
  ADVANCED
)

if(HPX_WITH_TENSIX)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    hpx_error("HPX_WITH_TENSIX=ON requires Linux")
  endif()

  hpx_add_config_define(HPX_HAVE_TENSIX)
endif()

hpx_option(
  HPX_TENSIX_WITH_REPLAY
  BOOL
  "Replay tt-metal's command lists on the card, with tt_metal_replay of TheHPXProject/tt-metal (hpx/async_tensix/replay.hpp, default: OFF)"
  OFF
  ADVANCED
)

if(HPX_TENSIX_WITH_REPLAY)
  if(NOT HPX_WITH_TENSIX)
    hpx_error("HPX_TENSIX_WITH_REPLAY=ON requires HPX_WITH_TENSIX=ON")
  endif()

  hpx_add_config_define(HPX_HAVE_TENSIX_REPLAY)
endif()

hpx_option(
  HPX_WITH_PARCELPORT_BLACKHOLE
  BOOL
  "Enable the parcelport that connects the CPUs of a Tenstorrent Blackhole card, for applications that run on these CPUs (default: ON)"
  ON
  CATEGORY "Parcelport"
  ADVANCED
)

if(HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_BLACKHOLE)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    hpx_error("HPX_WITH_PARCELPORT_BLACKHOLE=ON requires Linux")
  endif()

  hpx_add_config_define(HPX_HAVE_PARCELPORT_BLACKHOLE)
endif()

include(HPX_SetupTensix)
