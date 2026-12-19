# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Included by HPX's own build and, through HPXConfig.cmake, by the projects that
# use HPX, if HPX_WITH_TENSIX is set.

if(NOT HPX_WITH_TENSIX)
  return()
endif()

# HPX may have been built without the compiler
foreach(_tool HPX_TENSIX_CXX_COMPILER HPX_TENSIX_OBJCOPY)
  if(NOT ${_tool})
    unset(${_tool})
    unset(${_tool} CACHE)
  endif()
endforeach()

# Tenstorrent's compiler for the programs on the Tensix cores (sfpi), see
# https://github.com/tenstorrent/sfpi
find_program(
  HPX_TENSIX_CXX_COMPILER riscv-tt-elf-g++
  HINTS ${SFPI_ROOT} ENV SFPI_ROOT
  PATHS /opt/tenstorrent/sfpi
  PATH_SUFFIXES compiler/bin
  DOC "Compiler for Tensix cores"
)

find_program(
  HPX_TENSIX_OBJCOPY riscv-tt-elf-objcopy
  HINTS ${SFPI_ROOT} ENV SFPI_ROOT
  PATHS /opt/tenstorrent/sfpi
  PATH_SUFFIXES compiler/bin
  DOC "objcopy for Tensix cores"
)

# Tenstorrent's simulator, see https://github.com/tenstorrent/ttsim
find_file(
  HPX_TENSIX_TTSIM_LIBRARY libttsim_bh.so
  HINTS ${TTSIM_ROOT} ENV TTSIM_ROOT
  DOC "Tenstorrent's simulator for Blackhole"
)

mark_as_advanced(
  HPX_TENSIX_CXX_COMPILER HPX_TENSIX_OBJCOPY HPX_TENSIX_TTSIM_LIBRARY
)

set(HPX_TENSIX_LINKER_SCRIPT ${CMAKE_CURRENT_LIST_DIR}/tensix_program.ld)

# used by add_hpx_tensix_program(... TARGET) when the program is built
set(HPX_TENSIX_EMBED_SCRIPT
    ${CMAKE_CURRENT_LIST_DIR}/HPX_TensixEmbedProgram.cmake
)

# The headers for the programs: in this repository, or where HPX is installed
# (this file is in <prefix>/<lib>/cmake/HPX, and <lib> may have two parts)
set(HPX_TENSIX_INCLUDE_DIR)
foreach(_dir ../libs/core/async_tensix/include ../../../include
             ../../../../include
)

  if(NOT HPX_TENSIX_INCLUDE_DIR
     AND EXISTS
         "${CMAKE_CURRENT_LIST_DIR}/${_dir}/hpx/async_tensix/kernel/program.hpp"
  )

    get_filename_component(
      HPX_TENSIX_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/${_dir}" ABSOLUTE
    )
  endif()
endforeach()

# ~~~
# add_hpx_tensix_program(<name>
#     {SOURCES <files> | HEADER <file> [CALL <types>] [FUNCTION <types>]}
#     [TARGET <target>]
#     [DEPENDS <files>]
#     [LINKER_SCRIPT <file>]
#     [COMPILE_FLAGS <flags>]
#     [VECTOR_UNIT])
#
# Adds the target <name> that compiles a program for Tensix cores to
# <name>.bin in the current binary directory. See
# hpx/async_tensix/kernel/program.hpp.
#
# The program comes from one of
# SOURCES        files that make it, with a main that calls serve_commands
# HEADER         kernels written as function objects. The program serves them;
#                the application includes the same header and runs them with
#                tensix_executor on the Tensix cores, or with any other
#                executor on the CPUs. So they are compiled twice
#   CALL         function objects called once, see call_kernel
#   FUNCTION     function objects for the parallel algorithms, see
#                function_program
#
# TARGET         builds the program into <target>: the header <name>.hpp in the
#                current binary directory declares the function <name>(), which
#                returns it as a hpx::tensix::experimental::program. <name> has
#                to be a C++ identifier then. <target> may be a library: what
#                links it sees the header too. Call it in the directory in which
#                <target> is created
# DEPENDS        other files that the program is made of, like headers
# LINKER_SCRIPT  instead of the one of HPX
# COMPILE_FLAGS  come after those of HPX
# VECTOR_UNIT    for a program that uses Tenstorrent's types for the vector unit
#                (sfpi.h). Only processors T0 to T2 can run it, and with the
#                vector instructions of the RISC-V processor itself only T2
#
# For instance:
#
#   add_hpx_tensix_program(app_kernels HEADER kernels.hpp CALL scale TARGET app)
#
#   // a source of app
#   #include "kernels.hpp"
#   #include "app_kernels.hpp"    // generated
#
#   tensix::tensix_executor exec(pool.acquire(app_kernels()));
#   hpx::future<float> f = hpx::async(exec, scale{2.0f, 3.0f});
# ~~~
function(add_hpx_tensix_program name)
  cmake_parse_arguments(
    program "VECTOR_UNIT" "LINKER_SCRIPT;HEADER;TARGET"
    "SOURCES;CALL;FUNCTION;DEPENDS;COMPILE_FLAGS" ${ARGN}
  )

  if(program_UNPARSED_ARGUMENTS)
    hpx_error(
      "add_hpx_tensix_program(${name}): doesn't know \"${program_UNPARSED_ARGUMENTS}\""
    )
  endif()

  if(program_SOURCES
     AND (program_HEADER
          OR program_CALL
          OR program_FUNCTION)
  )
    hpx_error(
      "add_hpx_tensix_program(${name}): takes SOURCES or HEADER, not both"
    )
  endif()

  if(NOT program_SOURCES AND (NOT program_HEADER OR (NOT program_CALL
                                                     AND NOT program_FUNCTION))
  )
    hpx_error(
      "add_hpx_tensix_program(${name}): needs SOURCES, or HEADER with CALL or FUNCTION"
    )
  endif()

  if(program_TARGET)
    if(NOT TARGET ${program_TARGET})
      hpx_error(
        "add_hpx_tensix_program(${name}): there is no target ${program_TARGET}"
      )
    endif()

    string(MAKE_C_IDENTIFIER "${name}" identifier)
    if(NOT identifier STREQUAL name)
      hpx_error(
        "add_hpx_tensix_program(${name}): with TARGET, the name has to be a C++ identifier"
      )
    endif()
  endif()

  if(NOT HPX_TENSIX_CXX_COMPILER OR NOT HPX_TENSIX_OBJCOPY)
    hpx_error(
      "add_hpx_tensix_program(${name}): can't find Tenstorrent's compiler (riscv-tt-elf-g++), set SFPI_ROOT to its directory"
    )
  endif()

  if(NOT HPX_TENSIX_INCLUDE_DIR)
    hpx_error(
      "add_hpx_tensix_program(${name}): can't find hpx/async_tensix/kernel/program.hpp"
    )
  endif()

  set(output ${CMAKE_CURRENT_BINARY_DIR}/${name})
  set(sources ${program_SOURCES})
  set(depends ${program_DEPENDS})

  # A program from the kernels: a handler for each kind of them, tried one after
  # the other
  if(program_HEADER)
    get_filename_component(
      header ${program_HEADER} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
    )

    set(handlers)
    if(program_CALL)
      list(JOIN program_CALL ", " types)
      list(APPEND handlers "tensix::call_program<${types}>()(env, c)")
    endif()

    if(program_FUNCTION)
      list(JOIN program_FUNCTION ", " types)
      list(APPEND handlers "tensix::function_program<${types}>()(env, c)")
    endif()
    list(JOIN handlers "\n                || " handlers)

    # file(GENERATE) writes the file only if it changes
    file(
      GENERATE
      OUTPUT ${output}_program.cpp
      CONTENT
        "// Generated by add_hpx_tensix_program(${name}), don't change it

#include <hpx/async_tensix/kernel/program.hpp>

#include \"${header}\"

int main()
{
    namespace tensix = hpx::tensix::experimental;
    tensix::serve_commands(
        tensix::kernel_environment(), [](auto const& env, auto& c) {
            return ${handlers};
        });
    return 0;
}
"
    )

    set(sources ${output}_program.cpp)
    list(APPEND depends ${header})
  endif()

  if(program_LINKER_SCRIPT)
    get_filename_component(
      linker_script ${program_LINKER_SCRIPT} ABSOLUTE BASE_DIR
      ${CMAKE_CURRENT_SOURCE_DIR}
    )
  else()
    set(linker_script ${HPX_TENSIX_LINKER_SCRIPT})
  endif()

  if(program_VECTOR_UNIT)
    # <sfpi>/compiler/bin/riscv-tt-elf-g++
    get_filename_component(sfpi ${HPX_TENSIX_CXX_COMPILER} DIRECTORY)
    set(target_flags -mcpu=tt-bh-vector-tensix -I${sfpi}/../../include)
  else()
    # The floating point instructions aren't used by default.
    set(target_flags -mcpu=tt-bh -march=rv32imf_zmmul_zaamo_zba_zbb)
  endif()

  # what the program needs doesn't depend on HPX
  file(GLOB headers ${HPX_TENSIX_INCLUDE_DIR}/hpx/async_tensix/kernel/*.hpp)

  # Fused multiply-add is not exact on these processors.
  add_custom_command(
    OUTPUT ${output}.bin
    COMMAND
      ${HPX_TENSIX_CXX_COMPILER} ${target_flags} -mabi=ilp32 -std=c++20 -O2
      -fsplit-loops -funroll-loops -ffp-contract=off -ffreestanding
      -fno-exceptions -fno-rtti -fno-tree-loop-distribute-patterns -Wall -Wextra
      -nostdlib -Wl,--fatal-warnings -I${HPX_TENSIX_INCLUDE_DIR}
      ${program_COMPILE_FLAGS} -T ${linker_script} ${sources} -o ${output}.elf
    COMMAND ${HPX_TENSIX_OBJCOPY} -O binary ${output}.elf ${output}.bin
    DEPENDS ${sources} ${depends} ${headers} ${linker_script}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Building program for Tensix cores ${name}.bin"
    VERBATIM
  )

  add_custom_target(${name} DEPENDS ${output}.bin)

  if(NOT program_TARGET)
    return()
  endif()

  # The program, built into the target: a header that declares the function that
  # returns it, and a source with the image that defines it
  if(program_HEADER)
    set(from "the kernels of ${program_HEADER}")
  else()
    set(from "${program_SOURCES}")
  endif()

  file(
    GENERATE
    OUTPUT ${output}.hpp
    CONTENT
      "// Generated by add_hpx_tensix_program(${name}), don't change it

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/core_pool.hpp>

/// The program for the Tensix cores from ${from}
hpx::tensix::experimental::program const& ${name}();
"
  )

  add_custom_command(
    OUTPUT ${output}_image.cpp
    COMMAND ${CMAKE_COMMAND} -DINPUT=${output}.bin -DOUTPUT=${output}_image.cpp
            -DNAME=${name} -DHEADER=${output}.hpp -P ${HPX_TENSIX_EMBED_SCRIPT}
    DEPENDS ${output}.bin ${HPX_TENSIX_EMBED_SCRIPT}
    COMMENT "Building ${name}.bin into ${program_TARGET}"
    VERBATIM
  )

  # The header is public: the program can be built into a library, which the
  # application and its tests link
  target_sources(${program_TARGET} PRIVATE ${output}_image.cpp)
  target_include_directories(
    ${program_TARGET} PUBLIC ${CMAKE_CURRENT_BINARY_DIR}
  )
  add_dependencies(${program_TARGET} ${name})
endfunction()
