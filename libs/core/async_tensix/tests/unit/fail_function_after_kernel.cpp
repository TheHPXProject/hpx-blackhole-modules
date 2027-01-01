//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Must not compile: a function of the application after a kernel, which could
// only run on the Tensix core

#include <hpx/execution.hpp>
#include <hpx/modules/async_tensix.hpp>

#include <cstdint>

#include "../common/test_kernels.hpp"

int main()
{
    namespace ex = hpx::execution::experimental;
    hpx::tensix::experimental::tensix_scheduler const sched;
    hpx::this_thread::experimental::sync_wait(ex::schedule(sched) |
        ex::then(sum_below{5u}) | ex::then([](std::uint32_t) {}));
    return 0;
}
