# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http:#www.boost.org/LICENSE_1_0.txt)

set(tests tensix_core_pool tensix_executor tensix_scheduler)

# Need no Tensix core, so they aren't run in ttsim below
set(host_tests tensix_card_node tensix_chunking_costs tensix_core_lock
               tensix_fence_each_core tensix_read_words tensix_write_words
)

set(tensix_core_pool_PARAMETERS THREADS_PER_LOCALITY 4)
set(tensix_executor_PARAMETERS THREADS_PER_LOCALITY 4)
set(tensix_scheduler_PARAMETERS THREADS_PER_LOCALITY 4)

foreach(test ${tests} ${host_tests})
  set(sources ${test}.cpp)

  source_group("Source Files" FILES ${sources})

  add_hpx_executable(
    ${test}_test INTERNAL_FLAGS
    SOURCES ${sources} ${${test}_FLAGS}
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Tests/Unit/Modules/Core/AsyncTensix"
  )

  add_hpx_unit_test("modules.async_tensix" ${test} ${${test}_PARAMETERS})
endforeach()

# The ends of the commands read from the mailbox, without completion reports
add_hpx_unit_test(
  "modules.async_tensix" tensix_executor_mailbox
  EXECUTABLE tensix_executor
  PSEUDO_DEPS_NAME tensix_executor
  THREADS_PER_LOCALITY 4
  ARGS --hpx:ini=hpx.tensix.completion_reports!=0
)

# With one worker thread, which polls and runs everything else
add_hpx_unit_test(
  "modules.async_tensix" tensix_scheduler_one_thread
  EXECUTABLE tensix_scheduler
  PSEUDO_DEPS_NAME tensix_scheduler
  THREADS_PER_LOCALITY 1
)

# The same with values configured for the Tensix cores
add_hpx_unit_test(
  "modules.async_tensix" tensix_chunking_costs_configured
  EXECUTABLE tensix_chunking_costs
  PSEUDO_DEPS_NAME tensix_chunking_costs
  ARGS --configured
)

# The same with the real program for the Tensix cores, in Tenstorrent's
# simulator
if(HPX_TENSIX_CXX_COMPILER
   AND HPX_TENSIX_OBJCOPY
   AND HPX_TENSIX_TTSIM_LIBRARY
)

  add_hpx_tensix_program(
    tensix_test_program
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/../common/test_program.cpp
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../common/test_kernels.hpp
  )

  foreach(test ${tests})
    add_dependencies(${test}_test tensix_test_program)

    add_hpx_unit_test(
      "modules.async_tensix" ${test}_ttsim
      EXECUTABLE ${test}
      PSEUDO_DEPS_NAME ${test}
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
           --program=${CMAKE_CURRENT_BINARY_DIR}/tensix_test_program.bin
    )
  endforeach()
endif()

# Kernels compiled for both sides by add_hpx_tensix_program, with the program
# built into the test. It is compared with the file, and run in ttsim.
if(HPX_TENSIX_CXX_COMPILER AND HPX_TENSIX_OBJCOPY)

  add_hpx_executable(
    tensix_kernels_test INTERNAL_FLAGS
    SOURCES tensix_kernels.cpp
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Tests/Unit/Modules/Core/AsyncTensix"
  )

  # The kernels of test_call_kernels. test_call_kernels_image below takes that
  # program as its image and must list the same kernels, or the digests differ
  # and the build refuses the image; in real use both builds run the same
  # add_hpx_tensix_program call, here one build plays both
  set(test_call_kernels_list sum_below scale_both times<2> times<3>
                             plus_one<std::uint32_t>
  )

  add_hpx_tensix_program(
    test_call_kernels
    HEADER ../common/test_kernels.hpp
    CALL ${test_call_kernels_list}
    TARGET tensix_kernels_test
  )

  set(program ${CMAKE_CURRENT_BINARY_DIR}/test_call_kernels.bin)

  add_hpx_unit_test(
    "modules.async_tensix" tensix_kernels
    THREADS_PER_LOCALITY 4
    ARGS --program=${program}
  )

  if(HPX_TENSIX_TTSIM_LIBRARY)
    add_hpx_unit_test(
      "modules.async_tensix" tensix_kernels_ttsim
      EXECUTABLE tensix_kernels
      PSEUDO_DEPS_NAME tensix_kernels
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY} --program=${program}
    )
  endif()

  # The same program, compiled above, taken with IMAGE as a build on the nodes
  # of a card takes the programs of a build on a host: the same test, built with
  # test_call_kernels_image, compares it with the file and runs it
  add_hpx_executable(
    tensix_kernels_image_test INTERNAL_FLAGS
    SOURCES tensix_kernels.cpp
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Tests/Unit/Modules/Core/AsyncTensix"
  )
  target_compile_definitions(
    tensix_kernels_image_test PRIVATE HPX_TENSIX_TEST_IMAGE
  )

  add_hpx_tensix_program(
    test_call_kernels_image
    HEADER ../common/test_kernels.hpp
    CALL ${test_call_kernels_list}
    TARGET tensix_kernels_image_test
    IMAGE ${program}
  )
  add_dependencies(test_call_kernels_image test_call_kernels)

  add_hpx_unit_test(
    "modules.async_tensix" tensix_kernels_image
    THREADS_PER_LOCALITY 4
    ARGS --program=${program}
  )

  if(HPX_TENSIX_TTSIM_LIBRARY)
    add_hpx_unit_test(
      "modules.async_tensix" tensix_kernels_image_ttsim
      EXECUTABLE tensix_kernels_image
      PSEUDO_DEPS_NAME tensix_kernels_image
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY} --program=${program}
    )
  endif()

  # Kernels with a kernel list: the program of HPX_TENSIX_KERNELS in namespace
  # listed, built into the test, which calls them as tensix_executor finds them
  # in the same list
  add_hpx_executable(
    tensix_kernel_list_test INTERNAL_FLAGS
    SOURCES tensix_kernel_list.cpp
    EXCLUDE_FROM_ALL
    HPX_PREFIX ${HPX_BUILD_PREFIX}
    FOLDER "Tests/Unit/Modules/Core/AsyncTensix"
  )

  add_hpx_tensix_program(
    test_kernel_list_program
    HEADER ../common/test_kernel_list.hpp
    NAMESPACE listed
    TARGET tensix_kernel_list_test
  )

  set(list_program ${CMAKE_CURRENT_BINARY_DIR}/test_kernel_list_program.bin)

  add_hpx_unit_test(
    "modules.async_tensix" tensix_kernel_list
    THREADS_PER_LOCALITY 4
    ARGS --program=${list_program}
  )

  if(HPX_TENSIX_TTSIM_LIBRARY)
    add_hpx_unit_test(
      "modules.async_tensix" tensix_kernel_list_ttsim
      EXECUTABLE tensix_kernel_list
      PSEUDO_DEPS_NAME tensix_kernel_list
      THREADS_PER_LOCALITY 4
      ARGS --on=ttsim --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
           --program=${list_program}
    )
  endif()

  # A program of other kernels (sum_below alone) can't take the image of
  # test_call_kernels: the check that the build runs fails. Its target is not
  # built; the test runs the check as the build would. (The phrase it looks for
  # opens the message: CMake wraps the rest, depending on the paths.)
  add_hpx_tensix_program(
    test_call_kernels_other
    HEADER ../common/test_kernels.hpp
    CALL sum_below
    IMAGE ${program}
  )

  add_test(
    NAME tests.unit.modules.async_tensix.tensix_kernels_other_image
    COMMAND
      ${CMAKE_COMMAND}
      -DINPUTS=${CMAKE_CURRENT_BINARY_DIR}/test_call_kernels_other.inputs
      -DIMAGE=${program}
      -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/test_call_kernels_other.bin -P
      ${HPX_TENSIX_IMAGE_SCRIPT}
  )
  set_tests_properties(
    tests.unit.modules.async_tensix.tensix_kernels_other_image
    PROPERTIES PASS_REGULAR_EXPRESSION "the digest differs"
  )
endif()

# What tensix_executor and tensix_scheduler refuse: these must not compile, with
# the message of the static_assert that says why (the test fails if they
# compile, or fail for another reason)
set(compile_fail_tests fail_bulk_chunked fail_call_ambiguous
                       fail_function_after_kernel fail_kernel_not_listed
)
set(fail_bulk_chunked_MESSAGE "use bulk_unchunked instead of bulk_chunked")
set(fail_function_after_kernel_MESSAGE "have to follow schedule")
set(fail_kernel_not_listed_MESSAGE "isn't in the kernel list of its namespace")
set(fail_call_ambiguous_MESSAGE
    "convert to the argument types of more than one"
)

foreach(test ${compile_fail_tests})
  add_hpx_unit_compile_test(
    "modules.async_tensix" ${test}
    SOURCES ${test}.cpp
    FOLDER "Tests/Unit/Modules/Core/AsyncTensix/CompileOnly"
  )

  set_tests_properties(
    tests.unit.modules.async_tensix.${test} PROPERTIES PASS_REGULAR_EXPRESSION
                                                       "${${test}_MESSAGE}"
  )
endforeach()
