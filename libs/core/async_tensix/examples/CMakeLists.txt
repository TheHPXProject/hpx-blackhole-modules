# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# The only example is the replay of tt-metal's command lists. It needs a card,
# so it isn't run as a test (see tensix_replay.cpp).
if(NOT HPX_WITH_EXAMPLES OR NOT HPX_TENSIX_WITH_REPLAY)
  return()
endif()

add_hpx_pseudo_target(examples.modules.async_tensix)
add_hpx_pseudo_dependencies(examples.modules examples.modules.async_tensix)

add_hpx_executable(
  tensix_replay INTERNAL_FLAGS
  SOURCES tensix_replay.cpp
  FOLDER "Examples/Modules/Core/AsyncTensix"
)

add_hpx_example_target_dependencies("modules.async_tensix" tensix_replay)
