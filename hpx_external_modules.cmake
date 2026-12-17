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
  CORE async_tensix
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

include(HPX_SetupTensix)
