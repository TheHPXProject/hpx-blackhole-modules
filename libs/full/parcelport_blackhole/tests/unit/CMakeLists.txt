# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

set(tests device_memcpy remote_actions)

foreach(test ${tests})
  set(sources blackhole_${test}.cpp)

  source_group("Source Files" FILES ${sources})

  add_hpx_executable(
    blackhole_${test}_test INTERNAL_FLAGS
    SOURCES ${sources}
    EXCLUDE_FROM_ALL
    FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
  )
endforeach()

add_hpx_unit_test("modules.parcelport_blackhole" blackhole_device_memcpy)

# These need no card: files that the localities share take the place of the
# memory of the nodes. TCP starts the localities.
if(HPX_WITH_PARCELPORT_TCP)
  set(files "--files=${CMAKE_CURRENT_BINARY_DIR}/node_memory")

  add_hpx_unit_test(
    "modules.parcelport_blackhole" blackhole_remote_actions
    LOCALITIES 2
    THREADS_PER_LOCALITY 2
    PARCELPORTS tcp
    ARGS ${files}
  )

  add_hpx_unit_test(
    "modules.parcelport_blackhole" blackhole_remote_actions_4
    EXECUTABLE blackhole_remote_actions
    PSEUDO_DEPS_NAME blackhole_remote_actions
    LOCALITIES 4
    PARCELPORTS tcp
    ARGS ${files}
  )

  # all parcels are queued, without checksums
  add_hpx_unit_test(
    "modules.parcelport_blackhole" blackhole_remote_actions_queued
    EXECUTABLE blackhole_remote_actions
    PSEUDO_DEPS_NAME blackhole_remote_actions
    LOCALITIES 2
    THREADS_PER_LOCALITY 2
    PARCELPORTS tcp
    ARGS ${files} --hpx:ini=hpx.parcel.blackhole.sendimm=0
         --hpx:ini=hpx.parcel.blackhole.checksum=0
  )

  # the setting of the uncached aliases, which the files don't have
  add_hpx_unit_test(
    "modules.parcelport_blackhole" blackhole_remote_actions_uncached
    EXECUTABLE blackhole_remote_actions
    PSEUDO_DEPS_NAME blackhole_remote_actions
    LOCALITIES 2
    THREADS_PER_LOCALITY 2
    PARCELPORTS tcp
    ARGS ${files} --hpx:ini=hpx.parcel.blackhole.uncached=1
  )
endif()
