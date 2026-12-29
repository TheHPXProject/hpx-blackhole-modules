//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The fence on each core of a node, which chip_memory runs before it uses a
// window. Needs no card. Whether the stores of a killed program have arrived
// can only be seen there. This checks that the function gets through all cores
// (it checks itself that it runs on each of them), and that the calling thread
// stays where it may run.

#include <hpx/async_tensix/detail/fence_each_core.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/testing.hpp>

#include <sched.h>
#include <unistd.h>

using hpx::tensix::experimental::detail::fence_each_core;

namespace {

    cpu_set_t allowed_cores()
    {
        cpu_set_t cores;
        CPU_ZERO(&cores);
        HPX_TEST_EQ(::sched_getaffinity(0, sizeof(cores), &cores), 0);
        return cores;
    }

    void test_fence()
    {
        int const all = static_cast<int>(::sysconf(_SC_NPROCESSORS_CONF));
        cpu_set_t const before = allowed_cores();
        bool const confined = CPU_COUNT(&before) != all;

        try
        {
            HPX_TEST_EQ(fence_each_core(), all);
        }
        catch (hpx::exception const& e)
        {
            // refused rather than incomplete, for instance in a container that
            // has only some of the cores
            HPX_TEST(confined);
            HPX_TEST_EQ(e.get_error(), hpx::error::kernel_error);
        }

        cpu_set_t const after = allowed_cores();
        HPX_TEST(CPU_EQUAL(&before, &after));
    }
}    // namespace

int main()
{
    test_fence();

    // Also from a thread that is bound to one core, as HPX's workers are
    cpu_set_t const before = allowed_cores();
    int first = 0;
    while (!CPU_ISSET(first, &before))
        ++first;

    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(first, &one);
    HPX_TEST_EQ(::sched_setaffinity(0, sizeof(one), &one), 0);

    if (CPU_COUNT(&before) == ::sysconf(_SC_NPROCESSORS_CONF))
    {
        HPX_TEST_EQ(fence_each_core(), CPU_COUNT(&before));
    }
    cpu_set_t const after = allowed_cores();
    HPX_TEST(CPU_EQUAL(&one, &after));

    return hpx::util::report_errors();
}
