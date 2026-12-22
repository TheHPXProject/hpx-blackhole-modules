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

# for the programs of the compute processors
set(HPX_TENSIX_COMPUTE_LINKER_SCRIPT
    ${CMAKE_CURRENT_LIST_DIR}/tensix_compute_program.ld
)

# The headers of tt-llk and tt-metal for the compute processors, from
# TheHPXProject/tt-metal (tt_metal/llk_headers, installed on its own). Needed
# only for add_hpx_tensix_program(... COMPUTE_HEADER). Set tt_metal_llk_ROOT to
# find them.
find_package(tt_metal_llk 0.85.0 QUIET)

# used by add_hpx_tensix_program(... TARGET) when the program is built
set(HPX_TENSIX_EMBED_SCRIPT
    ${CMAKE_CURRENT_LIST_DIR}/HPX_TensixEmbedProgram.cmake
)

# used by add_hpx_tensix_program for the digests of the programs, and to take
# programs built elsewhere
set(HPX_TENSIX_IMAGE_SCRIPT
    ${CMAKE_CURRENT_LIST_DIR}/HPX_TensixProgramImage.cmake
)

# Tenstorrent's compiler exists only for x86_64: a build on the nodes of a card
# takes the programs that a build on a host compiled, from its directory
# tensix_programs (see add_hpx_tensix_program)
set(HPX_TENSIX_PROGRAM_DIR
    ""
    CACHE
      PATH
      "Take the programs for the Tensix cores from this directory instead of compiling them"
)

# tt_metal_replay of TheHPXProject/tt-metal (tt_metal/replay, built on its own
# and installed) replays command lists that tt-metal saved on the host. Set
# tt_metal_replay_DIR or CMAKE_PREFIX_PATH to find it.
if(HPX_TENSIX_WITH_REPLAY)
  find_package(tt_metal_replay 0.85.0 REQUIRED)
endif()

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

# The headers for the programs of the compute processors come from two more
# modules, in this repository next to async_tensix
set(HPX_TENSIX_COMPUTE_INCLUDE_DIRS ${HPX_TENSIX_INCLUDE_DIR})
foreach(_module tensix_execution tensix_algorithms)
  get_filename_component(
    _dir "${HPX_TENSIX_INCLUDE_DIR}/../../${_module}/include" ABSOLUTE
  )
  if(EXISTS "${_dir}/hpx/${_module}")
    list(APPEND HPX_TENSIX_COMPUTE_INCLUDE_DIRS ${_dir})
  endif()
endforeach()

# For add_hpx_tensix_program: compiles <output>_compute.cpp for each compute
# processor to <output>_compute[0-2].bin, and sets compute_programs to these
# files. Uses inputs of its caller.
function(add_tensix_compute_programs output simulator flags)
  set(includes)
  foreach(dir ${HPX_TENSIX_COMPUTE_INCLUDE_DIRS})
    list(APPEND includes -I${dir})
  endforeach()

  # <sfpi>/compiler/bin/riscv-tt-elf-g++
  get_filename_component(sfpi ${HPX_TENSIX_CXX_COMPILER} DIRECTORY)
  foreach(dir ${sfpi}/../../include ${tt_metal_llk_INCLUDE_DIRS})
    list(APPEND includes -I${dir})
  endforeach()

  # ttsim has no macros of the vector unit, and not all registers
  set(simulator_flags)
  if(simulator)
    set(simulator_flags -DTT_METAL_TTSIM -DDISABLE_SFPLOADMACRO)
  endif()

  set(names UNPACK MATH PACK)
  set(files)
  foreach(i 0 1 2)
    list(GET names ${i} processor)
    # compute_program_address and compute_program_size of protocol.hpp, and
    # there the initial values of the global data, behind 32 KB of code
    math(EXPR begin "0x180000 - (3 - ${i}) * 0x9000" OUTPUT_FORMAT HEXADECIMAL)
    math(EXPR data "${begin} + 0x8000" OUTPUT_FORMAT HEXADECIMAL)
    math(EXPR end "${begin} + 0x9000" OUTPUT_FORMAT HEXADECIMAL)
    set(file ${output}_compute${i})

    # The flags of tt-llk's tests (test_config.py), with C++20. -O3, as the
    # loops over the faces of a tile have to be unrolled.
    add_custom_command(
      OUTPUT ${file}.bin
      COMMAND
        ${HPX_TENSIX_CXX_COMPILER} -mcpu=tt-bh-tensix -O3 -std=c++20 -ftt-nttp
        -ftt-constinit -ftt-consteval -ftt-no-dyninit -ffast-math
        -fno-finite-math-only -fsigned-zeros -fno-associative-math
        -fno-exceptions -fno-rtti -fno-use-cxa-atexit -Wall
        -Wno-error=deprecated-declarations -mno-tt-fix-ebreak -DTENSIX_FIRMWARE
        -DENV_LLK_INFRA -DKERNEL_BUILD -DENABLE_LLK_ASSERT -DARCH_BLACKHOLE
        -DLLK_BOOT_MODE_TRISC -DCOMPILE_FOR_TRISC=${i} -DLLK_TRISC_${processor}
        ${simulator_flags} ${includes} ${flags} -nostdlib -nostartfiles
        -Wl,--fatal-warnings -Wl,--defsym=program_address=${begin} -T
        ${HPX_TENSIX_COMPUTE_LINKER_SCRIPT} ${output}_compute.cpp -lc -lgcc -o
        ${file}.elf
      COMMAND
        ${HPX_TENSIX_OBJCOPY} -O binary --only-section=.text
        --only-section=.ldm_data --change-section-address .ldm_data=${data}
        --gap-fill 0 --pad-to ${end} ${file}.elf ${file}.bin
      DEPENDS ${output}_compute.cpp ${inputs}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      COMMENT "Building ${file}.bin for compute processor ${i}"
      VERBATIM
    )
    list(APPEND files ${file}.bin)
  endforeach()
  set(compute_programs
      ${files}
      PARENT_SCOPE
  )
endfunction()

# ~~~
# add_hpx_tensix_program(<name>
#     {SOURCES <files> |
#      [HEADER <file> [NAMESPACE <namespace>] [CALL <types>] [FUNCTION <types>]]
#      [COMPUTE_HEADER <file> COMPUTE_NAMESPACE <namespace>
#       [COMPUTE_FLAGS <flags>] [SIMULATOR]]}
#     [TARGET <target>]
#     [DEPENDS <files>]
#     [LINKER_SCRIPT <file>]
#     [COMPILE_FLAGS <flags>]
#     [VECTOR_UNIT]
#     [IMAGE <file>.bin])
#
# Adds the target <name> that compiles a program for Tensix cores to
# <name>.bin in the current binary directory. See
# hpx/async_tensix/kernel/program.hpp. With the program comes <name>.digest,
# a digest of what it was made from: the sources or the kernels, the headers of
# HPX it includes, and the flags. Both are copied to the directory
# tensix_programs of the top binary directory as well.
#
# The program comes from one of
# SOURCES        files that make it, with a main that calls serve_commands
# HEADER         kernels written as function objects. The program serves them;
#                the application includes the same header and runs them with
#                tensix_executor on the Tensix cores, or with any other
#                executor on the CPUs. So they are compiled twice
#   NAMESPACE    the namespace whose HPX_TENSIX_KERNELS(...) in the header
#                lists the kernels, see kernel_list. tensix_executor finds the
#                same list for the kernels it is given, so the application and
#                the program can't disagree about them
#   CALL         function objects called once, see call_kernel
#   FUNCTION     function objects for the parallel algorithms, see
#                function_program
#
# COMPUTE_HEADER kernels for the three compute processors of the core, which
#                control its coprocessor (see hpx/async_tensix/kernel/
#                compute.hpp): loops on tiles, listed with HPX_TENSIX_KERNELS in
#                COMPUTE_NAMESPACE. With or without a HEADER for the first
#                processor. Needs tt_metal_llk. The application then has 60 KB
#                less of the core's memory, and the program has 92 KB
#   COMPUTE_FLAGS come after those of HPX for these processors
#   SIMULATOR    for ttsim, which doesn't know everything that a card does. Such
#                a program is slower on a card, one without this may end ttsim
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
# IMAGE          the program compiled elsewhere, instead of compiling it here:
#                Tenstorrent's compiler exists only for x86_64, so a build on
#                the nodes of a card takes the programs of a build on a host.
#                <file>.digest has to come with it, and has to be the digest of
#                what the program is made from here, or the build fails. The
#                other arguments are those of the build that compiled it. If
#                HPX_TENSIX_PROGRAM_DIR is set, IMAGE is <dir>/<name>.bin by
#                default: the directory tensix_programs of that build
#
# For instance:
#
#   // kernels.hpp
#   namespace app {
#       struct scale { float value, factor; float operator()() const; };
#       HPX_TENSIX_KERNELS(scale);
#   }
#
#   add_hpx_tensix_program(app_kernels HEADER kernels.hpp NAMESPACE app
#                          TARGET app)
#
#   // a source of app
#   #include "kernels.hpp"
#   #include "app_kernels.hpp"    // generated
#
#   tensix::tensix_executor exec(pool.acquire(app_kernels()));
#   hpx::future<float> f = hpx::async(exec, app::scale{2.0f, 3.0f});
# ~~~
function(add_hpx_tensix_program name)
  cmake_parse_arguments(
    program
    "VECTOR_UNIT;SIMULATOR"
    "LINKER_SCRIPT;HEADER;NAMESPACE;COMPUTE_HEADER;COMPUTE_NAMESPACE;TARGET;IMAGE"
    "SOURCES;CALL;FUNCTION;DEPENDS;COMPILE_FLAGS;COMPUTE_FLAGS"
    ${ARGN}
  )

  if(program_UNPARSED_ARGUMENTS)
    hpx_error(
      "add_hpx_tensix_program(${name}): doesn't know \"${program_UNPARSED_ARGUMENTS}\""
    )
  endif()

  if(program_SOURCES
     AND (program_HEADER
          OR program_COMPUTE_HEADER
          OR program_NAMESPACE
          OR program_CALL
          OR program_FUNCTION
         )
  )
    hpx_error(
      "add_hpx_tensix_program(${name}): takes SOURCES or HEADER, not both"
    )
  endif()

  if(NOT program_SOURCES
     AND NOT (program_COMPUTE_HEADER AND NOT program_HEADER)
     AND (NOT program_HEADER
          OR (NOT program_NAMESPACE
              AND NOT program_CALL
              AND NOT program_FUNCTION)
         )
  )
    hpx_error(
      "add_hpx_tensix_program(${name}): needs SOURCES, or HEADER with NAMESPACE, CALL or FUNCTION"
    )
  endif()

  if((program_COMPUTE_HEADER AND NOT program_COMPUTE_NAMESPACE)
     OR (NOT program_COMPUTE_HEADER
         AND (program_COMPUTE_NAMESPACE
              OR program_COMPUTE_FLAGS
              OR program_SIMULATOR)
        )
  )
    hpx_error(
      "add_hpx_tensix_program(${name}): COMPUTE_HEADER and COMPUTE_NAMESPACE need each other, COMPUTE_FLAGS and SIMULATOR need both"
    )
  endif()

  if(NOT program_HEADER
     AND (program_NAMESPACE
          OR program_CALL
          OR program_FUNCTION)
  )
    hpx_error(
      "add_hpx_tensix_program(${name}): NAMESPACE, CALL and FUNCTION need HEADER"
    )
  endif()

  # a namespace as C++ writes it, for instance app or app::kernels; it ends up
  # in the generated source of the program
  foreach(_option NAMESPACE COMPUTE_NAMESPACE)
    if(program_${_option}
       AND NOT program_${_option} MATCHES
           "^(::)?[A-Za-z_][A-Za-z0-9_]*(::[A-Za-z_][A-Za-z0-9_]*)*$"
    )
      hpx_error(
        "add_hpx_tensix_program(${name}): ${_option} ${program_${_option}} isn't the name of a namespace"
      )
    endif()
  endforeach()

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

  # a program compiled elsewhere
  set(image ${program_IMAGE})
  if(NOT image AND HPX_TENSIX_PROGRAM_DIR)
    set(image ${HPX_TENSIX_PROGRAM_DIR}/${name}.bin)
  endif()
  if(image)
    get_filename_component(
      image ${image} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
    )
  endif()

  if(NOT image AND (NOT HPX_TENSIX_CXX_COMPILER OR NOT HPX_TENSIX_OBJCOPY))
    hpx_error(
      "add_hpx_tensix_program(${name}): can't find Tenstorrent's compiler (riscv-tt-elf-g++), set SFPI_ROOT to its directory"
    )
  endif()

  if(NOT image AND program_COMPUTE_HEADER)
    if(NOT tt_metal_llk_FOUND)
      hpx_error(
        "add_hpx_tensix_program(${name}): can't find tt_metal_llk (the headers of TheHPXProject/tt-metal for the compute processors), set tt_metal_llk_ROOT to its directory"
      )
    endif()

    # the headers have code for one version of the compiler
    execute_process(
      COMMAND ${HPX_TENSIX_CXX_COMPILER} --version OUTPUT_VARIABLE version
    )
    string(FIND "${version}" "sfpi:${tt_metal_llk_SFPI_VERSION}[" found)
    if(found EQUAL -1)
      string(REGEX REPLACE "\n.*" "" version "${version}")
      hpx_error(
        "add_hpx_tensix_program(${name}): tt_metal_llk needs version ${tt_metal_llk_SFPI_VERSION} of Tenstorrent's compiler (sfpi), this is ${version}"
      )
    endif()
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
  if(NOT program_SOURCES)
    set(include_header)
    if(program_HEADER)
      get_filename_component(
        header ${program_HEADER} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
      )
      set(include_header "#include \"${header}\"\n")
      list(APPEND depends ${header})
    endif()

    # the list of the namespace first: CALL and FUNCTION may name kernels that
    # aren't in it, for instance while a header moves to HPX_TENSIX_KERNELS
    set(handlers)
    if(program_NAMESPACE)
      list(
        APPEND handlers
        "tensix::list_program<${program_NAMESPACE}::tensix_kernels>()(env, c)"
      )
    endif()

    if(program_CALL)
      list(JOIN program_CALL ", " types)
      list(APPEND handlers "tensix::call_program<${types}>()(env, c)")
    endif()

    if(program_FUNCTION)
      list(JOIN program_FUNCTION ", " types)
      list(APPEND handlers "tensix::function_program<${types}>()(env, c)")
    endif()

    # the last one, as it takes every command
    set(start_compute)
    if(program_COMPUTE_HEADER)
      set(start_compute
          "    tensix::compute_processors<tensix::kernel_environment> compute(
        (tensix::kernel_environment()));\n"
      )
      list(APPEND handlers "compute(env, c)")
    endif()
    list(JOIN handlers "\n                || " handlers)

    # file(GENERATE) writes the file only if it changes
    file(
      GENERATE
      OUTPUT ${output}_program.cpp
      CONTENT
        "// Generated by add_hpx_tensix_program(${name}), don't change it

#include <hpx/async_tensix/kernel/compute.hpp>
#include <hpx/async_tensix/kernel/program.hpp>

${include_header}
int main()
{
    namespace tensix = hpx::tensix::experimental;
${start_compute}    tensix::serve_commands(
        tensix::kernel_environment(), [&](auto const& env, auto& c) {
            return ${handlers};
        });
    return 0;
}
"
    )

    set(sources ${output}_program.cpp)
  endif()

  # The program of the compute processors, compiled for each of them
  if(program_COMPUTE_HEADER)
    get_filename_component(
      compute_header ${program_COMPUTE_HEADER} ABSOLUTE BASE_DIR
      ${CMAKE_CURRENT_SOURCE_DIR}
    )
    list(APPEND depends ${compute_header})

    file(
      GENERATE
      OUTPUT ${output}_compute.cpp
      CONTENT
        "// Generated by add_hpx_tensix_program(${name}), don't change it

#include <hpx/tensix_execution/compute_program.hpp>

#include \"${compute_header}\"

int main()
{
    hpx::tensix::experimental::serve_compute_jobs<
        ${program_COMPUTE_NAMESPACE}::tensix_kernels>();
}
"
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

  if(program_VECTOR_UNIT AND NOT image)
    # <sfpi>/compiler/bin/riscv-tt-elf-g++
    get_filename_component(sfpi ${HPX_TENSIX_CXX_COMPILER} DIRECTORY)
    set(target_flags -mcpu=tt-bh-vector-tensix -I${sfpi}/../../include)
  else()
    # The floating point instructions aren't used by default.
    set(target_flags -mcpu=tt-bh -march=rv32imf_zmmul_zaamo_zba_zbb)
  endif()

  # what the program needs doesn't depend on HPX
  file(GLOB headers ${HPX_TENSIX_INCLUDE_DIR}/hpx/async_tensix/kernel/*.hpp)
  if(program_COMPUTE_HEADER)
    # one after the other: the order must not depend on whether HPX is
    # installed, where all are in one directory
    foreach(module tensix_execution tensix_algorithms/datapar)
      foreach(dir ${HPX_TENSIX_COMPUTE_INCLUDE_DIRS})
        file(GLOB_RECURSE compute_headers ${dir}/hpx/${module}/*.hpp)
        list(APPEND headers ${compute_headers})
      endforeach()
    endforeach()
    list(APPEND headers ${HPX_TENSIX_COMPUTE_LINKER_SCRIPT})
  endif()

  # What the program is made from, for its digest: a text that tells its kind
  # and flags apart, and the files, whose contents count, not their paths. This
  # file is among them, for the flags that every program is compiled with. The
  # generated source of a program from HEADER isn't: it has the header's path,
  # and is made of the header and the kernels, which are.
  if(NOT program_SOURCES)
    set(text "HEADER")
    if(program_NAMESPACE)
      string(APPEND text " NAMESPACE ${program_NAMESPACE}")
    endif()
    string(APPEND text " CALL ${program_CALL} FUNCTION ${program_FUNCTION}")
  else()
    set(text "SOURCES")
  endif()
  if(program_VECTOR_UNIT)
    string(APPEND text " VECTOR_UNIT")
  endif()
  string(APPEND text " COMPILE_FLAGS ${program_COMPILE_FLAGS}")
  if(program_COMPUTE_HEADER)
    string(APPEND text " COMPUTE_NAMESPACE ${program_COMPUTE_NAMESPACE}"
           " COMPUTE_FLAGS ${program_COMPUTE_FLAGS}"
           " SIMULATOR ${program_SIMULATOR}"
    )
  endif()
  list(JOIN text " " text)

  set(inputs)
  foreach(file ${sources} ${depends} ${headers} ${linker_script}
               ${CMAKE_CURRENT_FUNCTION_LIST_FILE}
  )
    get_filename_component(
      file ${file} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
    )
    list(APPEND inputs ${file})
  endforeach()
  if(NOT program_SOURCES)
    list(REMOVE_ITEM inputs ${output}_program.cpp)
  endif()
  list(JOIN inputs "\n" inputs_lines)
  file(
    GENERATE
    OUTPUT ${output}.inputs
    CONTENT "${text}\n${inputs_lines}\n"
  )

  # The program compiled elsewhere, if its digest is that of what it is made
  # from here
  if(image)
    # <dir>/<file>.bin comes with <dir>/<file>.digest
    get_filename_component(image_dir ${image} DIRECTORY)
    get_filename_component(image_name ${image} NAME_WLE)
    add_custom_command(
      OUTPUT ${output}.bin
      COMMAND ${CMAKE_COMMAND} -DINPUTS=${output}.inputs -DIMAGE=${image}
              -DOUTPUT=${output}.bin -P ${HPX_TENSIX_IMAGE_SCRIPT}
      DEPENDS ${image} ${image_dir}/${image_name}.digest ${output}.inputs
              ${inputs} ${HPX_TENSIX_IMAGE_SCRIPT}
      COMMENT "Taking program for Tensix cores ${name}.bin from ${image}"
      VERBATIM
    )
  else()
    # Fused multiply-add is not exact on these processors. The program and its
    # digest go to the directory for the builds that take them, too. It depends
    # on this file, which has the flags, and whose contents are in the digest.
    set(programs ${CMAKE_BINARY_DIR}/tensix_programs)
    set(image_command COMMAND ${HPX_TENSIX_OBJCOPY} -O binary ${output}.elf
                      ${output}.bin
    )
    if(program_COMPUTE_HEADER)
      add_tensix_compute_programs(
        ${output} "${program_SIMULATOR}" "${program_COMPUTE_FLAGS}"
      )
      # the image: the program, filled up to the mailbox, and behind it the
      # programs of the three (see main_program_words in tensix_tile.hpp)
      set(image_command
          COMMAND ${HPX_TENSIX_OBJCOPY} -O binary --gap-fill 0 --pad-to 0x8000
          ${output}.elf ${output}_main.bin COMMAND ${CMAKE_COMMAND} -E cat
          ${output}_main.bin ${output}_compute0.bin ${output}_compute1.bin
          ${output}_compute2.bin > ${output}.bin
      )
    endif()
    add_custom_command(
      OUTPUT ${output}.bin ${output}.digest
      COMMAND
        ${HPX_TENSIX_CXX_COMPILER} ${target_flags} -mabi=ilp32 -std=c++20 -O2
        -fsplit-loops -funroll-loops -ffp-contract=off -ffreestanding
        -fno-exceptions -fno-rtti -fno-tree-loop-distribute-patterns -Wall
        -Wextra -nostdlib -Wl,--fatal-warnings -I${HPX_TENSIX_INCLUDE_DIR}
        ${program_COMPILE_FLAGS} -T ${linker_script} ${sources} -o ${output}.elf
        ${image_command}
      COMMAND ${CMAKE_COMMAND} -DINPUTS=${output}.inputs
              -DOUTPUT=${output}.digest -P ${HPX_TENSIX_IMAGE_SCRIPT}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${programs}
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${output}.bin
              ${output}.digest ${programs}
      DEPENDS ${sources}
              ${depends}
              ${headers}
              ${linker_script}
              ${CMAKE_CURRENT_FUNCTION_LIST_FILE}
              ${output}.inputs
              ${HPX_TENSIX_IMAGE_SCRIPT}
              ${compute_programs}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      COMMENT "Building program for Tensix cores ${name}.bin"
      VERBATIM
    )
  endif()

  add_custom_target(${name} DEPENDS ${output}.bin)

  if(NOT program_TARGET)
    return()
  endif()

  # The program, built into the target: a header that declares the function that
  # returns it, and a source with the image that defines it
  if(NOT program_SOURCES)
    set(from ${program_HEADER} ${program_COMPUTE_HEADER})
    list(JOIN from " and " from)
    set(from "the kernels of ${from}")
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
