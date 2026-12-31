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

# What tells the nodes that the host and its keeper are gone. The library
# doesn't export it, so its sources are compiled into the test. A static library
# has the symbols, twice would be an error then.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(sources blackhole_host_closed.cpp)

  if(NOT HPX_WITH_STATIC_LINKING)
    list(APPEND sources ../../src/host_card.cpp ../../src/host_keeper.cpp)
  endif()

  add_hpx_executable(
    blackhole_host_closed_test INTERNAL_FLAGS
    SOURCES ${sources}
    EXCLUDE_FROM_ALL
    FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
  )

  add_hpx_unit_test("modules.parcelport_blackhole" blackhole_host_closed)
endif()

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

  # the files of the tests below, each adds a name of its own
  set(come_and_go_files ${CMAKE_CURRENT_BINARY_DIR}/node_memory_come_and_go)

  # How the host takes in the runs of a node, step by step: the test plays the
  # node itself. The heartbeat timeout is switched off, so that only what the
  # node writes makes the host drop it.
  add_hpx_executable(
    blackhole_rejoin_test INTERNAL_FLAGS
    SOURCES blackhole_rejoin.cpp blackhole_come_and_go.hpp
    EXCLUDE_FROM_ALL
    FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
  )

  add_hpx_unit_test(
    "modules.parcelport_blackhole" blackhole_rejoin
    LOCALITIES 1
    THREADS_PER_LOCALITY 2
    PARCELPORTS tcp
    RUN_SERIAL
    TIMEOUT 300
  )

  set(rejoin_environment
      HPX_PARCELPORT_BLACKHOLE_NODES=1 HPX_PARCELPORT_BLACKHOLE_HOST=1
      HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_rejoin
      HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=0
  )

  set_tests_properties(
    tests.unit.modules.parcelport_blackhole.blackhole_rejoin
    PROPERTIES ENVIRONMENT "${rejoin_environment}"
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

    set(come_and_go_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=3 HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=2
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_come_and_go
      PROPERTIES ENVIRONMENT "${come_and_go_environment}"
    )

    # the same with the io threads of the parcelport progressing the transport
    # instead of the worker threads (worker_progress = 0)
    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_come_and_go_io
      EXECUTABLE blackhole_come_and_go
      PSEUDO_DEPS_NAME blackhole_come_and_go
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    set(come_and_go_io_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=3
        HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_io
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=2
        HPX_PARCELPORT_BLACKHOLE_WORKER_PROGRESS=0
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_come_and_go_io
      PROPERTIES ENVIRONMENT "${come_and_go_io_environment}"
    )

    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_come_and_go_io
      blackhole_come_and_go_worker
    )

    # the same with the settings on the command line, and the test giving each
    # worker its node number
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

    # Two nodes that become members of each other only after they have called
    # each other: the calls after that go through the Blackhole parcelport. The
    # test stops a worker (SIGSTOP) for a moment: the heartbeat timeout stays at
    # its default.
    add_hpx_executable(
      blackhole_late_members_test INTERNAL_FLAGS
      SOURCES blackhole_late_members.cpp blackhole_come_and_go.hpp
      DEPENDENCIES process_component
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_late_members
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    set(late_members_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=3 HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_late_members
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_late_members
      PROPERTIES ENVIRONMENT "${late_members_environment}"
    )

    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_late_members
      blackhole_come_and_go_worker
    )

    # A node that the others take for dead while it is stopped (SIGSTOP), and
    # that goes on: it has to learn that it was dropped, and the calls between
    # it and the others go through TCP from then on. The heartbeat timeout is
    # short, so that the others drop it soon.
    add_hpx_executable(
      blackhole_false_alarm_test INTERNAL_FLAGS
      SOURCES blackhole_false_alarm.cpp blackhole_come_and_go.hpp
      DEPENDENCIES process_component
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_false_alarm
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    set(false_alarm_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=2 HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_false_alarm
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=2
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_false_alarm
      PROPERTIES ENVIRONMENT "${false_alarm_environment}"
    )

    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_false_alarm
      blackhole_come_and_go_worker
    )

    # Nodes that HPX's failure detection has fenced: one that runs stays
    # connected, one that is stopped (SIGSTOP) is dropped long before the
    # heartbeat timeout.
    add_hpx_executable(
      blackhole_fenced_test INTERNAL_FLAGS
      SOURCES blackhole_fenced.cpp blackhole_come_and_go.hpp
      DEPENDENCIES process_component
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_fenced
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    set(fenced_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=2 HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_fenced
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=30
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_fenced
      PROPERTIES ENVIRONMENT "${fenced_environment}"
    )

    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_fenced
      blackhole_come_and_go_worker
    )

    # Parcels that are queued for a node when the host drops it though it lives
    # (it is stopped, SIGSTOP) arrive through TCP: with the parcels sent right
    # away if possible, and with all of them queued first.
    add_hpx_executable(
      blackhole_resend_queued_test INTERNAL_FLAGS
      SOURCES blackhole_resend_queued.cpp blackhole_come_and_go.hpp
      DEPENDENCIES process_component
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_resend_queued
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_resend_queued_sendimm_0
      EXECUTABLE blackhole_resend_queued
      PSEUDO_DEPS_NAME blackhole_resend_queued
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
           --hpx:ini=hpx.parcel.blackhole.sendimm!=0
    )

    foreach(test blackhole_resend_queued blackhole_resend_queued_sendimm_0)
      set(resend_queued_environment
          HPX_PARCELPORT_BLACKHOLE_NODES=1 HPX_PARCELPORT_BLACKHOLE_HOST=1
          HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_${test}
          HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=5
      )

      set_tests_properties(
        tests.unit.modules.parcelport_blackhole.${test}
        PROPERTIES ENVIRONMENT "${resend_queued_environment}"
      )

      add_hpx_pseudo_dependencies(
        tests.unit.modules.parcelport_blackhole.${test}
        blackhole_come_and_go_worker
      )
    endforeach()

    # A node that leaves gives up on a message halfway, as the receiver is
    # stopped (SIGSTOP) for a while: the receiver has to drop the message, or
    # the node waits for it forever. The heartbeat timeout is long, as nobody
    # may take the stopped receiver for dead.
    add_hpx_executable(
      blackhole_message_given_up_test INTERNAL_FLAGS
      SOURCES blackhole_message_given_up.cpp blackhole_come_and_go.hpp
      DEPENDENCIES process_component
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_message_given_up
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    set(message_given_up_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=2 HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_message_given_up
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=30
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_message_given_up
      PROPERTIES ENVIRONMENT "${message_given_up_environment}"
    )

    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_message_given_up
      blackhole_come_and_go_worker
    )

    # The host is killed: its block is kept until the node has stopped writing
    # there, or was silent for peer_timeout. The test starts the host itself.
    add_hpx_executable(
      blackhole_host_dies_test INTERNAL_FLAGS
      SOURCES blackhole_host_dies.cpp blackhole_come_and_go.hpp
      DEPENDENCIES process_component
      EXCLUDE_FROM_ALL
      FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
    )

    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_host_dies
      LOCALITIES 1
      THREADS_PER_LOCALITY 2
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS --launch=$<TARGET_FILE:blackhole_come_and_go_worker>
    )

    set(host_dies_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=1 HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_host_dies
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=8
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_host_dies
      PROPERTIES ENVIRONMENT "${host_dies_environment}"
    )

    add_hpx_pseudo_dependencies(
      tests.unit.modules.parcelport_blackhole.blackhole_host_dies
      blackhole_come_and_go_worker
    )

    # How fast HPX notices that a node has aborted, with supervision set up as
    # AccretiX does: prints when the Blackhole parcelport and supervision
    # notice, and when the calls to the node complete. Needs supervision.
    if(HPX_WITH_SUPERVISION)
      add_hpx_executable(
        blackhole_abort_detection_worker INTERNAL_FLAGS
        SOURCES blackhole_abort_detection_worker.cpp
                blackhole_abort_detection.hpp blackhole_come_and_go.hpp
        DEPENDENCIES supervision_dispatch_component
        EXCLUDE_FROM_ALL
        FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
      )

      add_hpx_executable(
        blackhole_abort_detection_test INTERNAL_FLAGS
        SOURCES blackhole_abort_detection.cpp blackhole_abort_detection.hpp
                blackhole_come_and_go.hpp
        DEPENDENCIES process_component supervision_dispatch_component
        EXCLUDE_FROM_ALL
        FOLDER "Tests/Unit/Modules/Full/ParcelportBlackhole"
      )

      add_hpx_unit_test(
        "modules.parcelport_blackhole" blackhole_abort_detection
        LOCALITIES 1
        THREADS_PER_LOCALITY 2
        PARCELPORTS tcp
        RUN_SERIAL
        TIMEOUT 300
        ARGS --launch=$<TARGET_FILE:blackhole_abort_detection_worker>
             --detect=2000
      )

      set(abort_detection_environment
          HPX_PARCELPORT_BLACKHOLE_NODES=2 HPX_PARCELPORT_BLACKHOLE_HOST=1
          HPX_PARCELPORT_BLACKHOLE_DEVICE=${come_and_go_files}_abort_detection
          HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=2
      )

      set_tests_properties(
        tests.unit.modules.parcelport_blackhole.blackhole_abort_detection
        PROPERTIES ENVIRONMENT "${abort_detection_environment}"
      )

      add_hpx_pseudo_dependencies(
        tests.unit.modules.parcelport_blackhole.blackhole_abort_detection
        blackhole_abort_detection_worker
      )
    endif()
  endif()

  # HPX's tests of localities that connect late, run unchanged with the
  # Blackhole parcelport: they launch their workers as AccretiX launches
  # localities (launch_connecting_locality) and pass no setting of the Blackhole
  # parcelport. The settings come from each test's environment, which its
  # workers inherit, and every worker finds its node number itself. The
  # arguments are those HPX gives to the tests (in libs/full/agas and
  # libs/full/runtime_components), including the priority 1000 for TCP: the
  # Blackhole parcelport (priority 1001) is preferred anyway, and TCP starts the
  # localities. Nothing checks yet that the calls of the tests go through the
  # Blackhole parcelport. The settings are given to these tests only: the tests
  # above pass their own (--files), which the environment would override.
  set(late_tests decref_departed_locality locality_name locality_id_reuse)

  set(late_tcp_settings --hpx:ini=hpx.parcel.tcp.priority=1000
                        --hpx:ini=hpx.parcel.bootstrap=tcp
  )

  set(decref_departed_locality_THREADS 1)
  set(decref_departed_locality_ARGS
      --launch=$<TARGET_FILE:decref_departed_locality_worker>
  )
  set(decref_departed_locality_WORKER decref_departed_locality_worker)

  set(locality_name_THREADS 2)

  set(locality_id_reuse_THREADS 1)
  set(locality_id_reuse_ARGS --launch=$<TARGET_FILE:locality_id_reuse_worker>)
  set(locality_id_reuse_WORKER locality_id_reuse_worker)

  if(HPX_WITH_FORCE_DISCONNECT OR HPX_WITH_SUPERVISION)
    set(late_tests ${late_tests} find_symbols_lost_locality)

    set(find_symbols_lost_locality_THREADS 1)
    set(find_symbols_lost_locality_ARGS
        --launch=$<TARGET_FILE:find_symbols_lost_locality_worker>
    )
    set(find_symbols_lost_locality_WORKER find_symbols_lost_locality_worker)
  endif()

  # the host a program is launched on needs a POSIX shell
  if(NOT WIN32)
    set(late_tests ${late_tests} launch_process_on_host)

    set(launch_process_on_host_THREADS 1)
    set(launch_process_on_host_ARGS
        --launch=$<TARGET_FILE:launched_process_test>
        --hpx:expect-connecting-localities
    )
    set(launch_process_on_host_WORKER launched_process_test)
  endif()

  foreach(test ${late_tests})
    add_hpx_unit_test(
      "modules.parcelport_blackhole" blackhole_${test}
      EXECUTABLE ${test}
      PSEUDO_DEPS_NAME ${test}
      LOCALITIES 1
      THREADS_PER_LOCALITY ${${test}_THREADS}
      PARCELPORTS tcp
      RUN_SERIAL
      TIMEOUT 300
      ARGS ${${test}_ARGS} ${late_tcp_settings}
    )

    # three nodes and the host, on files of their own
    set(late_environment
        HPX_PARCELPORT_BLACKHOLE_NODES=3
        HPX_PARCELPORT_BLACKHOLE_HOST=1
        HPX_PARCELPORT_BLACKHOLE_DEVICE=${CMAKE_CURRENT_BINARY_DIR}/node_memory_${test}
        HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT=2
    )

    set_tests_properties(
      tests.unit.modules.parcelport_blackhole.blackhole_${test}
      PROPERTIES ENVIRONMENT "${late_environment}"
    )

    if(${test}_WORKER)
      add_hpx_pseudo_dependencies(
        tests.unit.modules.parcelport_blackhole.blackhole_${test}
        ${${test}_WORKER}
      )
    endif()
  endforeach()
endif()
