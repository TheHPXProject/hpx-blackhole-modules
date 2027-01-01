//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The scheduler for kernels: as a future, with sync_wait, in chains, with
// errors.
// On threads that stand in for Tensix cores, in ttsim, or on a card, see
// test_cores.hpp.

#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/testing.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../common/test_cores.hpp"
#include "../common/test_kernels.hpp"

namespace ex = hpx::execution::experimental;
namespace tt = hpx::this_thread::experimental;

hpx::program_options::variables_map options;

std::unique_ptr<tensix::tensix_core> make_core(unsigned const i = 0)
{
    auto core = make_core(options, i);

    // for append: the memory of a real core isn't empty
    std::uint32_t const zero = 0;
    core->write(tensix::data_address, &zero, 1);
    return core;
}

// the sender for a kernel with a number
template <typename Kernel, typename... Ts>
auto kernel(tensix::tensix_scheduler const& sched, Kernel const& k, Ts... ts)
{
    return ex::schedule(sched) | ex::then(tensix::bind_kernel(k, ts...));
}

// for indices, unknown to the program
struct unknown_function
{
    std::uint32_t value = 0;

    void operator()(std::uint32_t) const {}
};

template <typename Sender>
auto value_of(Sender&& s)
{
    auto result = tt::sync_wait(std::forward<Sender>(s));
    HPX_TEST(result.has_value());
    return std::get<0>(*std::move(result));
}

template <typename Sender>
void test_fails(Sender&& s)
{
    bool caught = false;
    try
    {
        tt::sync_wait(std::forward<Sender>(s));
    }
    catch (hpx::exception const& e)
    {
        caught = true;
        HPX_TEST_EQ(e.get_error(), hpx::error::kernel_error);
    }
    HPX_TEST(caught);
}

///////////////////////////////////////////////////////////////////////////////
void test_one()
{
    auto core = make_core();
    tensix::tensix_scheduler const sched(tensix::tensix_executor{*core});

    static_assert(ex::scheduler<tensix::tensix_scheduler>);
    static_assert(ex::sender<decltype(kernel(sched, add, 1u, 2u))>);

    HPX_TEST_EQ(value_of(kernel(sched, add, 40u, 2u)), 42u);

    // through the executor of HPX that returns senders
    ex::explicit_scheduler_executor const exec(sched);
    static_assert(hpx::scheduler_executor<std::decay_t<decltype(exec)>>);
    HPX_TEST_EQ(value_of(exec.async_execute(sum_below{6u})), 15u);
    HPX_TEST_EQ(value_of(hpx::async(exec, sum_below{7u})), 21u);
    HPX_TEST_EQ(exec.sync_execute(tensix::bind_kernel(add, 6u, 7u)), 13u);

    // the executor that returns futures takes the same function objects
    HPX_TEST_EQ(tensix::tensix_executor{*core}.sync_execute(
                    tensix::bind_kernel(add, 7u, 8u)),
        15u);

    // nothing runs before the sender is started, and it can be started again
    auto const s = kernel(sched, append, tensix::data_address, 7u);
    auto const count = [&] {
        tensix::target(*core).synchronize();
        std::uint32_t n = 0;
        core->read(tensix::data_address, &n, 1);
        return n;
    };
    HPX_TEST_EQ(count(), 0u);
    HPX_TEST(tt::sync_wait(s).has_value());
    HPX_TEST(tt::sync_wait(s).has_value());
    HPX_TEST_EQ(count(), 2u);

    // a future of a sender
    hpx::future<std::uint32_t> f = ex::make_future(kernel(sched, add, 1u, 2u) |
        ex::continues_on(ex::thread_pool_scheduler{}) |
        ex::then([](std::uint32_t const sum) { return 2 * sum; }));
    HPX_TEST_EQ(f.get(), 6u);

    // a kernel written as a function object
    HPX_TEST_EQ(value_of(ex::schedule(sched) | ex::then(sum_below{5u})),
        sum_below{5u}());
}

// A kernel that needs the result of another one: started without an HPX thread
void test_chain()
{
    auto core = make_core();
    tensix::tensix_scheduler const sched(tensix::tensix_executor{*core});

    auto const next = [&sched](std::uint32_t const sum) {
        return kernel(sched, add, sum, 10u);
    };
    HPX_TEST_EQ(value_of(kernel(sched, add, 1u, 2u) | ex::let_value(next) |
                    ex::let_value(next)),
        23u);

    // two at the same time
    auto both =
        ex::when_all(kernel(sched, add, 1u, 2u), kernel(sched, add, 3u, 4u)) |
        ex::continues_on(ex::thread_pool_scheduler{}) |
        ex::then(
            [](std::uint32_t const a, std::uint32_t const b) { return a * b; });
    HPX_TEST_EQ(value_of(std::move(both)), 21u);
}

void test_many_threads()
{
    auto core = make_core();
    tensix::tensix_scheduler const sched(tensix::tensix_executor{*core});

    std::vector<hpx::future<void>> futures(64);
    std::generate(futures.begin(), futures.end(), [&] {
        return hpx::async([&sched] {
            for (std::uint32_t i = 0; i != 20; ++i)
            {
                HPX_TEST_EQ(value_of(kernel(sched, add, i, 1u)), i + 1);
            }
        });
    });
    hpx::wait_all(futures);
    for (auto& f : futures)
        f.get();    // throws if a kernel has failed
}

// a function that the program knows, with its data on the cores
using set_values = set_index<tensix::device_ptr<std::uint32_t>>;

void test_bulk(unsigned const num_cores)
{
    std::vector<std::unique_ptr<tensix::tensix_core>> cores(num_cores);
    std::generate(cores.begin(), cores.end(),
        [i = 0u]() mutable { return make_core(i++); });
    std::vector<tensix::target> targets;
    std::transform(cores.begin(), cores.end(), std::back_inserter(targets),
        [](auto const& core) { return tensix::target(*core); });
    tensix::tensix_scheduler const sched(tensix::tensix_executor{targets});
    ex::explicit_scheduler_executor const exec(sched);

    auto const expect = [&](std::uint32_t const n, std::uint32_t const base) {
        std::uint32_t const size = (n + num_cores - 1) / num_cores;
        for (std::uint32_t i = 0; i != n; ++i)
        {
            std::uint32_t value = 0;
            cores[i / size]->read(
                tensix::data_address + 4 * (i % size), &value, 1);
            HPX_TEST_EQ(value, base + i);
        }
    };

    // fewer than cores, blocks of different sizes, none
    std::uint32_t base = 1000;
    for (std::uint32_t const n : {1u, 2u, 3u, 100u, 0u})
    {
        set_values f{
            tensix::device_ptr<std::uint32_t>(tensix::data_address), ++base};
        HPX_TEST(
            tt::sync_wait(ex::schedule(sched) | ex::bulk(n, f)).has_value());
        expect(n, base);

        f.base = ++base;
        HPX_TEST(tt::sync_wait(
            ex::schedule(sched) | ex::bulk_unchunked(ex::par, n, f))
                .has_value());
        expect(n, base);

        // through the executor
        f.base = ++base;
        HPX_TEST(tt::sync_wait(exec.bulk_async_execute(f, n)).has_value());
        expect(n, base);

        f.base = ++base;
        ex::make_future(exec.bulk_async_execute(f, n)).get();
        expect(n, base);
    }

    // more indices than a program can count
    bool caught = false;
    try
    {
        tt::sync_wait(exec.bulk_async_execute(
            set_values{
                tensix::device_ptr<std::uint32_t>(tensix::data_address), 0},
            (std::numeric_limits<std::size_t>::max)()));
    }
    catch (hpx::exception const& e)
    {
        caught = true;
        HPX_TEST_EQ(e.get_error(), hpx::error::bad_parameter);
    }
    HPX_TEST(caught);

    // the kernels fail on all cores
    test_fails(ex::schedule(sched) | ex::bulk(40, unknown_function{}));
    HPX_TEST_EQ(value_of(kernel(sched, add, 1u, 1u)), 2u);
}

// The sender keeps the owner of the cores until the kernel has ended
void test_owner()
{
    std::shared_ptr<tensix::tensix_core> core = make_core();
    std::weak_ptr<tensix::tensix_core> const watch = core;
    {
        auto s = kernel(tensix::tensix_scheduler(tensix::tensix_executor(
                            {tensix::target(*core)}, core)),
            add, 1u, 2u);
        core.reset();
        HPX_TEST(!watch.expired());
        HPX_TEST_EQ(value_of(s), 3u);
    }
    HPX_TEST(watch.expired());

    // the last owner goes at the end of a kernel, while a worker polls
    for (int i = 0; i != 20; ++i)
    {
        core = make_core();
        std::weak_ptr<tensix::tensix_core> const last = core;
        std::vector<tensix::target> const targets(1, tensix::target(*core));
        ex::start_detached(
            kernel(tensix::tensix_scheduler(
                       tensix::tensix_executor(targets, std::move(core))),
                append, tensix::data_address, 1u));
        hpx::util::yield_while([&] { return !last.expired(); });
    }
}

void test_errors()
{
    auto core = make_core();
    tensix::tensix_scheduler const sched(tensix::tensix_executor{*core});

    test_fails(kernel(sched, unknown));
    auto f = ex::make_future(kernel(sched, unknown));
    f.wait();
    HPX_TEST(f.has_exception());

    // the kernels after it run
    HPX_TEST_EQ(value_of(kernel(sched, add, 1u, 1u)), 2u);

    // handled without an exception
    HPX_TEST_EQ(
        value_of(kernel(sched, unknown) |
            ex::continues_on(ex::thread_pool_scheduler{}) |
            ex::then([] { return 1; }) |
            ex::upon_error([](std::exception_ptr const&) { return 2; })),
        2);
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    options = vm;

    test_one();
    test_chain();
    test_many_threads();
    test_bulk(1);
    if (vm["cores"].as<unsigned>() >= 3)
        test_bulk(3);
    test_owner();
    test_errors();

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    auto const desc = test_options();
    hpx::local::init_params params;
    params.desc_cmdline = desc;
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv, params), 0);
    return hpx::util::report_errors();
}
