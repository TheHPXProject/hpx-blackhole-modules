# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

set(tests device_memcpy fast_path remote_actions)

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

  # four nodes and the host, the fifth peer
  add_hpx_unit_test(
    "modules.parcelport_blackhole" blackhole_remote_actions_host
    EXECUTABLE blackhole_remote_actions
    PSEUDO_DEPS_NAME blackhole_remote_actions
    LOCALITIES 5
    PARCELPORTS tcp
    ARGS ${files}_host --host-peer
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

  # parcels that need no preprocessing take the fast path with the setting
  # hpx.parcel.fast_path at its default (-1)
  add_hpx_unit_test(
    "modules.parcelport_blackhole" blackhole_fast_path
    LOCALITIES 2
    THREADS_PER_LOCALITY 2
    PARCELPORTS tcp
    ARGS "--files=${CMAKE_CURRENT_BINARY_DIR}/node_memory_fast_path"
         --hpx:ini=hpx.parcel.fast_path!=-1
  )

  # Nodes that join a running application, leave it, die and start again: the
  # test is the host, and launches the worker as nodes that connect to it.
  if(HPX_WITH_FORCE_DISCONNECT OR HPX_WITH_SUPERVISION)
    add_hpx_executable(
      blackhole_come_and_go_test INTERNAL_FLAGS
      SOURCES blackhole_come_and_go.cpp blackhole_come_and_go.hpp
      DEPENDENCIES process_component
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    add_hpx_executable(
      blackhole_come_and_go_worker INTERNAL_FLAGS
      SOURCES blackhole_come_and_go_worker.cpp blackhole_come_and_go.hpp
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    # The settings come from the environment, which the workers inherit, and
    # each worker finds its node number itself, as AccretiX starts localities.
    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_come_and_go
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    set(come_and_go_files ${CMAKE_CURRENT_BINARY_DIR}/node_memory_come_and_go)
    set(come_and_go_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=3
        HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=2
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_come_and_go
      PROPERTIES ENVIRONMENT "${come_and_go_environment}"
    )

    # the same with the settings on the command line, and the test giving
    # each worker its node number
    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_come_and_go_ranks
      EXECUTABLE blackhole_come_and_go
      PSEUDO_DEPS_NAME blackhole_come_and_go
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS "--files=${CMAKE_CURRENT_BINARY_DIR}/node_memory_come_and_go_ranks"
           --nodes=3 --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_come_and_go
      blackhole_come_and_go_worker
    )
    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_come_and_go_ranks
      blackhole_come_and_go_worker
    )
  endif()
endif()
