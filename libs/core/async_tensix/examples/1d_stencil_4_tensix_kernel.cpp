//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The program for the Tensix cores: the operators of the stencil

#include <hpx/async_tensix/kernel/program.hpp>

#include "1d_stencil_4_tensix_operators.hpp"

int main()
{
    using namespace hpx::tensix::experimental;
    serve_commands(kernel_environment(),
        function_program<initial_value_operator<block_ptr<real>>,
            heat_operator<block_ptr<real const>, block_ptr<real>>>());
    return 0;
}
