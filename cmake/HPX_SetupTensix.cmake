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
#     SOURCES <files>
#     [DEPENDS <files>]
#     [LINKER_SCRIPT <file>]
#     [COMPILE_FLAGS <flags>]
#     [VECTOR_UNIT])
#
# Adds a target that compiles a program for Tensix cores to <name>.bin in the
# current binary directory. See hpx/async_tensix/kernel/program.hpp.
#
# DEPENDS        other files that the program is made of, like headers
# LINKER_SCRIPT  instead of the one of HPX
# COMPILE_FLAGS  come after those of HPX
# VECTOR_UNIT    for a program that uses Tenstorrent's types for the vector unit
#                (sfpi.h). Only processors T0 to T2 can run it, and with the
#                vector instructions of the RISC-V processor itself only T2
# ~~~
function(add_hpx_tensix_program name)
  cmake_parse_arguments(
    program "VECTOR_UNIT" "LINKER_SCRIPT" "SOURCES;DEPENDS;COMPILE_FLAGS"
    ${ARGN}
  )

  if(NOT program_SOURCES OR program_UNPARSED_ARGUMENTS)
    hpx_error(
      "add_hpx_tensix_program(${name}): needs SOURCES, and doesn't know \"${program_UNPARSED_ARGUMENTS}\""
    )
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
  set(output ${CMAKE_CURRENT_BINARY_DIR}/${name})

  # Fused multiply-add is not exact on these processors.
  add_custom_command(
    OUTPUT ${output}.bin
    COMMAND
      ${HPX_TENSIX_CXX_COMPILER} ${target_flags} -mabi=ilp32 -std=c++20 -O2
      -fsplit-loops -funroll-loops -ffp-contract=off -ffreestanding
      -fno-exceptions -fno-rtti -fno-tree-loop-distribute-patterns -Wall -Wextra
      -nostdlib -Wl,--fatal-warnings -I${HPX_TENSIX_INCLUDE_DIR}
      ${program_COMPILE_FLAGS} -T ${linker_script} ${program_SOURCES} -o
      ${output}.elf
    COMMAND ${HPX_TENSIX_OBJCOPY} -O binary ${output}.elf ${output}.bin
    DEPENDS ${program_SOURCES} ${program_DEPENDS} ${headers} ${linker_script}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Building program for Tensix cores ${name}.bin"
    VERBATIM
  )

  add_custom_target(${name} DEPENDS ${output}.bin)
endfunction()
