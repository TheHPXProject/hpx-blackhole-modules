# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Run by add_hpx_tensix_program(... TARGET) (see HPX_SetupTensix.cmake) when the
# program is built, as
#
# cmake -DINPUT=<name>.bin -DOUTPUT=<name>_image.cpp -DNAME=<name>
# -DHEADER=<name>.hpp -P HPX_TensixEmbedProgram.cmake
#
# Writes a source file with the image of the program and the function <name>
# that returns it as a hpx::tensix::experimental::program, declared in HEADER.

foreach(_var INPUT OUTPUT NAME HEADER)
  if(NOT DEFINED ${_var})
    message(FATAL_ERROR "HPX_TensixEmbedProgram.cmake: ${_var} isn't set")
  endif()
endforeach()

file(READ "${INPUT}" _hex HEX)
string(LENGTH "${_hex}" _length)
math(EXPR _rest "${_length} % 8")
if(_length EQUAL 0 OR NOT _rest EQUAL 0)
  message(
    FATAL_ERROR
      "HPX_TensixEmbedProgram.cmake: ${INPUT} is empty, or not made of 32-bit words"
  )
endif()

# The bytes of each word, which the Tensix cores store little-endian, as one
# number, and eight numbers on a line
set(_byte "[0-9a-f][0-9a-f]")
string(REGEX REPLACE "(${_byte})(${_byte})(${_byte})(${_byte})"
                     "0x\\4\\3\\2\\1u, " _words "${_hex}"
)
# (CMake's regular expressions don't know {8})
set(_word "0x[0-9a-f]+u, ")
string(REPEAT "${_word}" 8 _eight)
string(REGEX REPLACE "(${_eight})" "\\1\n    " _words "${_words}")

file(
  WRITE "${OUTPUT}.tmp"
  "// Generated from ${INPUT} by add_hpx_tensix_program, don't change it

#include <hpx/config.hpp>
#include <hpx/async_tensix/core_pool.hpp>

#include \"${HEADER}\"

#include <cstdint>
#include <iterator>
#include <vector>

namespace {

    constexpr std::uint32_t image[] = {
    ${_words}
    };
}    // namespace

hpx::tensix::experimental::program const& ${NAME}()
{
    static hpx::tensix::experimental::program const p =
        hpx::tensix::experimental::make_program(
            std::vector<std::uint32_t>(std::begin(image), std::end(image)));
    return p;
}
"
)

# Unchanged if the program is the same, so that nothing is compiled again
configure_file("${OUTPUT}.tmp" "${OUTPUT}" COPYONLY)
file(REMOVE "${OUTPUT}.tmp")
