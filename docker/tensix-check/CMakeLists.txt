# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Checks the image hpx (see ../tensix.Dockerfile) as an application uses it:
# HPX is found where it is installed, a program for the Tensix cores is built
# from a header with add_hpx_tensix_program and built into the application,
# and the kernel runs on a simulated Tensix core and on the CPU.

cmake_minimum_required(VERSION 3.20)
project(tensix_check CXX)

find_package(HPX REQUIRED)

if(NOT COMMAND add_hpx_tensix_program)
  message(FATAL_ERROR "this HPX has no add_hpx_tensix_program")
endif()

add_executable(tensix_check check.cpp)
target_link_libraries(tensix_check PRIVATE HPX::hpx)
target_compile_options(tensix_check PRIVATE -ffp-contract=off)

add_hpx_tensix_program(
  check_kernels
  HEADER kernels.hpp
  CALL check::scale
  TARGET tensix_check
)
