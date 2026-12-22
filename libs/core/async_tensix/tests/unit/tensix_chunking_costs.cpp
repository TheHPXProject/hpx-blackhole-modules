//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What tensix_executor answers for get_chunking_costs: the module's defaults
// for the cost of a core and the start cost, or the values configured for the
// Tensix cores. Needs no Tensix core. With --configured it starts the runtime
// with values for all numbers of cores and for 8 cores:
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
            ex::chunking_costs const host =
                ex::detail::get_executor_chunking_costs("tensix", cores);

            HPX_TEST(costs.core_cost == tensix::detail::default_core_cost);
            HPX_TEST(costs.start_cost == tensix::detail::default_start_cost);

            // the others as HPX's executors have them
            HPX_TEST(costs.min_chunk_time == host.min_chunk_time);
            HPX_TEST(costs.continuation_cost == host.continuation_cost);
            HPX_TEST(costs.cores_by_work == host.cores_by_work);
        }
    }

    void test_configured()
    {
        // for all numbers of cores: core_cost_ns = 1500, no start cost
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
        };
    }
    HPX_TEST_EQ(hpx::local::init(hpx_main, static_cast<int>(args.size()),
                    args.data(), params),
        0);
    return hpx::util::report_errors();
}
