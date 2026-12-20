# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# ~~~
# Run by add_hpx_tensix_program (see HPX_SetupTensix.cmake) when a program is
# built, in one of two ways:
#
#   cmake -DINPUTS=<name>.inputs -DOUTPUT=<name>.digest
#         -P HPX_TensixProgramImage.cmake
#
# after the program was compiled: writes the digest of what it was made from.
#
#   cmake -DINPUTS=<name>.inputs -DIMAGE=<file>.bin -DOUTPUT=<name>.bin
#         -P HPX_TensixProgramImage.cmake
#
# for a program that is built elsewhere: Tenstorrent's compiler (sfpi) exists
# only for x86_64, so the builds on the nodes of a card take the programs of a
# build on a host. Copies IMAGE to OUTPUT if the digest next to IMAGE
# (<file>.digest) is that of the inputs here: the program was made from the
# same kernels, headers of HPX and flags. Fails otherwise, as a program from
# other kernels would run the wrong code for them, or none.
#
# INPUTS, written by add_hpx_tensix_program, has the text that tells the
# program's kind and flags apart on its first line, and the files the program
# is made from on the others. The digest is over the text and the contents of
# the files, not their paths, which differ between the builds.
# ~~~

foreach(_var INPUTS OUTPUT)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "HPX_TensixProgramImage.cmake: ${_var} isn't set")
  endif()
endforeach()

file(STRINGS "${INPUTS}" _lines)
list(POP_FRONT _lines _text)
set(_all "${_text}")
foreach(_file IN LISTS _lines)
  if(NOT EXISTS "${_file}")
    message(FATAL_ERROR "HPX_TensixProgramImage.cmake: there is no ${_file}")
  endif()

  file(SHA256 "${_file}" _sha)
  string(APPEND _all "\n${_sha}")
endforeach()
string(SHA256 _digest "${_all}")

if(NOT DEFINED IMAGE)
  # Unchanged if the digest is the same, so that nothing depends on the time
  file(WRITE "${OUTPUT}.tmp" "${_digest}\n")
  configure_file("${OUTPUT}.tmp" "${OUTPUT}" COPYONLY)
  file(REMOVE "${OUTPUT}.tmp")
  return()
endif()

# <dir>/<file>.bin comes with <dir>/<file>.digest
get_filename_component(_dir "${IMAGE}" DIRECTORY)
get_filename_component(_name "${IMAGE}" NAME_WLE)
set(_expected_file "${_dir}/${_name}.digest")
if(NOT EXISTS "${IMAGE}" OR NOT EXISTS "${_expected_file}")
  message(
    FATAL_ERROR
      "HPX_TensixProgramImage.cmake: ${IMAGE} and ${_expected_file} are needed, "
      "built by add_hpx_tensix_program with Tenstorrent's compiler"
  )
endif()

file(STRINGS "${_expected_file}" _expected LIMIT_COUNT 1)
if(NOT _expected STREQUAL _digest)
  message(
    FATAL_ERROR
      "HPX_TensixProgramImage.cmake: the digest differs: ${IMAGE} was built "
      "from other kernels, headers of HPX or flags than those of ${OUTPUT}: "
      "build it again with the same sources"
  )
endif()

configure_file("${IMAGE}" "${OUTPUT}" COPYONLY)
