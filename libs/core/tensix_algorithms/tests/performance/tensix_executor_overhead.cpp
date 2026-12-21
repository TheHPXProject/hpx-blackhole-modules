//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The time to run a kernel that does nearly nothing. See test_cores.hpp for
// where it runs. The times with ttsim say nothing about the hardware.

#include <hpx/algorithm.hpp>
#include <hpx/chrono.hpp>
#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/modules/tensix_algorithms.hpp>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

#include "../../../async_tensix/tests/common/test_cores.hpp"
#include "../../../async_tensix/tests/common/test_kernels.hpp"

template <typename F>
void measure(char const* name, std::size_t const n, F&& f)
{
    f(n / 10 + 1);    // warm up
    hpx::chrono::high_resolution_timer const timer;
    f(n);
    std::cout << name << "," << n << ","
              << timer.elapsed() * 1e6 / static_cast<double>(n) << std::endl;
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    std::size_t const iterations = vm["iterations"].as<std::size_t>();
    {
        auto core = make_core(vm);
        tensix::tensix_executor exec(*core);

        std::cout << "how,kernels,us_per_kernel" << std::endl;
        measure("sync_execute", iterations, [&](std::size_t n) {
            for (std::size_t i = 0; i != n; ++i)
                exec.sync_execute(add, 1u, 2u);
        });
        measure("async_execute and get", iterations, [&](std::size_t n) {
            for (std::size_t i = 0; i != n; ++i)
                exec.async_execute(add, 1u, 2u).get();
        });
        measure("async_execute, get all", iterations, [&](std::size_t n) {
            std::vector<hpx::future<std::uint32_t>> futures;
            futures.reserve(n);
            for (std::size_t i = 0; i != n; ++i)
                futures.push_back(exec.async_execute(add, 1u, 2u));
            for (auto& f : futures)
                f.get();
        });
        measure("bulk_async_execute", iterations, [&](std::size_t n) {
            for (auto& f :
                exec.bulk_async_execute(add, std::vector<std::uint32_t>(n), 2u))
                f.get();
        });
        // an algorithm for one element, on one core
        {
            hpx::compute::vector<std::uint32_t,
                tensix::block_allocator<std::uint32_t>>
                v(1, tensix::target(*core));
            auto const policy = hpx::execution::par.on(exec);
            measure("for_each_n", iterations, [&](std::size_t n) {
                for (std::size_t i = 0; i != n; ++i)
                {
                    hpx::for_each_n(policy,
                        hpx::util::counting_iterator<std::size_t>(0), 1,
                        set_index{v.data().device_ptr(), 1u});
                }
            });
            measure("for_each", iterations, [&](std::size_t n) {
                for (std::size_t i = 0; i != n; ++i)
                    hpx::for_each(
                        policy, v.begin(), v.end(), increment_element{});
            });
        }
        // the part of the time that is for futures
        measure(
            "only a promise and its future", iterations, [&](std::size_t n) {
                for (std::size_t i = 0; i != n; ++i)
                {
                    hpx::promise<std::uint32_t> p;
                    hpx::future<std::uint32_t> f = p.get_future();
                    p.set_value(1u);
                    f.get();
                }
            });
    }
    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    auto desc = test_options();
    desc.add_options()("iterations",
        hpx::program_options::value<std::size_t>()->default_value(10000),
        "number of kernels");
    hpx::local::init_params params;
    params.desc_cmdline = desc;
    return hpx::local::init(hpx_main, argc, argv, params);
}
