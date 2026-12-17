//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The program of the tests for the Tensix cores

#include <hpx/async_tensix/kernel/program.hpp>

#include "test_kernels.hpp"

int main()
{
    tensix::serve_commands(
        tensix::kernel_environment(), test_program<tensix::block_ptr>());
    return 0;
}
