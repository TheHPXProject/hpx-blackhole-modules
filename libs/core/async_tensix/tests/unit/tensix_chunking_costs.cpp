//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What tensix_executor answers for get_chunking_costs: the defaults the module
// registers with HPX for the Tensix cores, a device, or the values configured
// for them, never HPX's global values. Needs no Tensix core. With --configured
// it starts the runtime with values for all numbers of cores, for 8 cores and
// global ones:
//
//   tensix_chunking_costs_test [--configured]

#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/execution.hpp>
#include <hpx/modules/testing.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

namespace ex = hpx::execution::experimental;
namespace tensix = hpx::tensix::experimental;

using std::chrono::nanoseconds;

namespace {

    bool configured = false;

    void test_defaults()
    {
        for (std::size_t const cores :
            {std::size_t(0), std::size_t(1), std::size_t(8), std::size_t(30)})
        {
            ex::chunking_costs const costs =
                tensix::detail::get_tensix_chunking_costs(cores);

            HPX_TEST(costs.core_cost == tensix::detail::default_core_cost);
            HPX_TEST(costs.start_cost == tensix::detail::default_start_cost);

            // the minimal run time of a chunk compiled into HPX
            HPX_TEST(costs.min_chunk_time ==
                ex::detail::get_task_size_chunk_size_defaults().min_chunk_time);
        }

        // registered with HPX once, as the defaults of its kind
        ex::chunking_costs const kind =
            ex::detail::get_kind_default_chunking_costs("tensix");
        HPX_TEST(kind.core_cost == tensix::detail::default_core_cost);
        HPX_TEST(kind.start_cost == tensix::detail::default_start_cost);

        ex::detail::executor_kind_defaults again;
        again.executor = "tensix";
        again.device = true;
        HPX_TEST(!ex::detail::register_executor_kind_defaults(again));
    }

    void test_configured()
    {
        // for all numbers of cores: core_cost_ns = 1500, no start cost; the
        // global start_cost_ns = 5000 and core_cost_ns = 700 are the host's
        for (std::size_t const cores : {std::size_t(1), std::size_t(30)})
        {
            ex::chunking_costs const costs =
                tensix::detail::get_tensix_chunking_costs(cores);
            HPX_TEST(costs.core_cost == nanoseconds(1500));
            HPX_TEST(costs.start_cost == tensix::detail::default_start_cost);
            HPX_TEST(costs.min_chunk_time == nanoseconds(4000));
        }

        // for 8 cores also: core_cost_ns = 2000, start_cost_ns = 9000
        ex::chunking_costs const costs =
            tensix::detail::get_tensix_chunking_costs(8);
        HPX_TEST(costs.core_cost == nanoseconds(2000));
        HPX_TEST(costs.start_cost == nanoseconds(9000));
        HPX_TEST(costs.min_chunk_time == nanoseconds(4000));
    }

    void test_executor()
    {
        // without Tensix cores the executor has none, and asks for the costs
        // of all numbers of cores
        tensix::tensix_executor const exec;
        ex::chunking_costs const costs = ex::get_chunking_costs(exec);
        ex::chunking_costs const expected =
            tensix::detail::get_tensix_chunking_costs(0);

        HPX_TEST(costs.core_cost == expected.core_cost);
        HPX_TEST(costs.start_cost == expected.start_cost);
        HPX_TEST(costs.min_chunk_time == expected.min_chunk_time);
    }
}    // namespace

int hpx_main()
{
    if (configured)
    {
        test_configured();
    }
    else
    {
        test_defaults();
    }
    test_executor();
    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    // the test's own option, among those the test runner adds
    std::vector<char*> args(argv, argv + argc);
    auto const option = std::find_if(args.begin(), args.end(),
        [](char const* arg) { return std::string(arg) == "--configured"; });

    hpx::local::init_params params;
    if (option != args.end())
    {
        args.erase(option);
        configured = true;
        // != adds an entry HPX doesn't know yet
        params.cfg = {
            "hpx.task_size_chunk_size.tensix.core_cost_ns!=1500",
            "hpx.task_size_chunk_size.tensix.min_chunk_time_us!=4",
            "hpx.task_size_chunk_size.tensix.8.core_cost_ns!=2000",
            "hpx.task_size_chunk_size.tensix.8.start_cost_ns!=9000",
            "hpx.task_size_chunk_size.core_cost_ns=700",
            "hpx.task_size_chunk_size.start_cost_ns=5000",
        };
    }
    HPX_TEST_EQ(hpx::local::init(hpx_main, static_cast<int>(args.size()),
                    args.data(), params),
        0);
    return hpx::util::report_errors();
}
