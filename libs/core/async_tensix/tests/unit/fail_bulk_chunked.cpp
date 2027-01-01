//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Must not compile: the program on the Tensix cores calls a function with one
// index, not with a range

#include <hpx/execution.hpp>
#include <hpx/modules/async_tensix.hpp>

#include <cstdint>

int main()
{
    namespace ex = hpx::execution::experimental;
    hpx::tensix::experimental::tensix_scheduler const sched;
    hpx::this_thread::experimental::sync_wait(ex::schedule(sched) |
        ex::bulk_chunked(ex::par, 5, [](std::uint32_t, std::uint32_t) {}));
    return 0;
}
