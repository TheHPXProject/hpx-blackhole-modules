# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Builds HPX with the modules of this repository, to develop and to test them.
# To use the modules, build HPX with HPX_WITH_EXTERNAL_MODULES instead.

cmake_minimum_required(VERSION 3.18)
project(hpx_blackhole_modules CXX)

# The version of HPX to use, -DHPX_REPOSITORY=... and -DHPX_COMMIT=... change
# it. To use an existing directory instead, set FETCHCONTENT_SOURCE_DIR_HPX.
if(NOT HPX_REPOSITORY)
  set(HPX_REPOSITORY "https://github.com/TheHPXProject/hpx.git")
endif()

if(NOT HPX_COMMIT)
  # A fixed commit of HPX's master that has everything these modules need:
  # HPX_WITH_EXTERNAL_MODULES (pull request 8680), hpx::atomic_thread_fence
  # (8683), the defaults of executor kinds outside HPX (8894), mailbox
  # transports that send from private memory (8928), pages written from the
  # pieces of a message (8945), hpx::traits::needs_preprocessing (8923), peers
  # that come and go in the mailbox parcelports (8996), the parcel handler
  # choosing again when a parcelport's reach changes (9013),
  # parcelport::locality_fenced (9018), queued parcels sent through another
  # parcelport when a link is lost (9060), receivers that drop a message whose
  # sender has given it up (9189), and names for the functions that algorithms
  # give to a scheduler (9285). The nightly CI runs use master instead.
  set(HPX_COMMIT "fddac5a5b6cd82c7b4b4e9d19649474a60a0ea38")
endif()

enable_testing()

include(FetchContent)
fetchcontent_declare(
  hpx
  GIT_REPOSITORY "${HPX_REPOSITORY}"
  GIT_TAG "${HPX_COMMIT}"
)

# The options of HPX, set them here as cache variables. This repository is one
# of HPX's external modules.
if(NOT CMAKE_CURRENT_SOURCE_DIR IN_LIST HPX_WITH_EXTERNAL_MODULES)
  set(HPX_WITH_EXTERNAL_MODULES
      "${CMAKE_CURRENT_SOURCE_DIR}" ${HPX_WITH_EXTERNAL_MODULES}
      CACHE STRING "List of repositories with additional modules" FORCE
  )
endif()

fetchcontent_makeavailable(hpx)

# The target 'check' builds and runs the tests of the modules in this repository
file(
  GLOB module_lists
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/libs"
  CONFIGURE_DEPENDS "libs/*/*/CMakeLists.txt"
)

set(modules)
set(test_targets)
foreach(module_list ${module_lists})
  get_filename_component(module "${module_list}" DIRECTORY)
  get_filename_component(module "${module}" NAME)
  list(APPEND modules ${module})
  foreach(kind unit regressions performance examples headers)
    if(TARGET tests.${kind}.modules.${module})
      list(APPEND test_targets tests.${kind}.modules.${module})
    endif()
  endforeach()
endforeach()

if(test_targets)
  string(REPLACE ";" "|" modules "${modules}")
  add_custom_target(
    check
    COMMAND
      "${CMAKE_CTEST_COMMAND}" --build-config $<CONFIG> --output-on-failure
      --no-tests=error --tests-regex "[.]modules[.](${modules})[.]"
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
    USES_TERMINAL VERBATIM
  )

  add_dependencies(check ${test_targets})
endif()
