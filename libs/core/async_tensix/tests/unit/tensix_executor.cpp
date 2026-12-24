//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Runs kernels on threads that stand in for Tensix cores, in ttsim, or on a
// card, see test_cores.hpp.

#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/testing.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../common/test_cores.hpp"
#include "../common/test_kernels.hpp"

///////////////////////////////////////////////////////////////////////////////
hpx::program_options::variables_map options;

std::unique_ptr<tensix::tensix_core> make_core(unsigned const i = 0)
{
    auto core = make_core(options, i);

    // for append: the memory of a real core isn't empty
    std::uint32_t const zero = 0;
    core->write(tensix::data_address, &zero, 1);
    return core;
}

// A core that starts, but never runs a command
struct dead_memory : tensix::device_memory
{
    std::vector<std::uint32_t> words =
        std::vector<std::uint32_t>(tensix::l1_size / 4);

    void write(std::uint32_t address, std::uint32_t const* from,
        std::size_t n) override
    {
        std::copy_n(from, n, words.data() + address / 4);
    }
    void read(std::uint32_t address, std::uint32_t* to, std::size_t n) override
    {
        std::copy_n(words.data() + address / 4, n, to);
    }
    void start() override
    {
        words[(tensix::mailbox_address + offsetof(tensix::mailbox, started)) /
            4] = tensix::mailbox::ready;
    }
    void stop() override {}
    std::uint32_t position() const noexcept override
    {
        return 0;
    }
};

///////////////////////////////////////////////////////////////////////////////
static_assert(hpx::traits::is_one_way_executor_v<tensix::tensix_executor>);
static_assert(hpx::traits::is_two_way_executor_v<tensix::tensix_executor>);
static_assert(hpx::traits::is_bulk_two_way_executor_v<tensix::tensix_executor>);

// The targets are the cores, in the order in which they were created.
void test_targets()
{
    HPX_TEST(tensix::get_local_targets().empty());
    auto core1 = make_core();
    auto core2 = make_core(1);

    auto const targets = tensix::target::get_local_targets();
    HPX_TEST_EQ(targets.size(), std::size_t(2));
    HPX_TEST_EQ(&targets[0].native_handle().get_device(), core1.get());
    HPX_TEST(targets[1] == tensix::target(*core2));
    HPX_TEST(targets[0] != targets[1]);

    HPX_TEST(tensix::tensix_device.targets() == targets);
    tensix::tensix_executor const exec(targets[1]);
    HPX_TEST(exec == tensix::tensix_executor(*core2));
    HPX_TEST(exec != tensix::tensix_executor(targets));

    // waits for all kernels before it
    for (std::uint32_t i = 0; i != 100; ++i)
        hpx::post(exec, append, tensix::data_address, i);
    hpx::future<void> f = targets[1].get_future();
    targets[1].synchronize();
    HPX_TEST(f.is_ready());
    f.get();
    std::uint32_t count = 0;
    core2->read(tensix::data_address, &count, 1);
    HPX_TEST_EQ(count, 100u);
}

void test_async()
{
    auto core = make_core();
    tensix::tensix_executor exec(*core);

    hpx::future<std::uint32_t> f = hpx::async(exec, add, 40u, 2u);
    HPX_TEST_EQ(f.get(), 42u);

    // a result of more than one word
    std::vector<float> const values = {1.0f, 2.0f, 3.5f};
    core->write(tensix::data_address,
        reinterpret_cast<std::uint32_t const*>(values.data()), values.size());
    two_values const r =
        exec.async_execute(scaled_sum, tensix::data_address, 3u, 2.0f).get();
    HPX_TEST_EQ(r.sum, 13.0f);
    HPX_TEST_EQ(r.count, 3u);

    // continuations
    auto g = hpx::async(exec, add, 1u, 2u).then([&](auto&& h) {
        return hpx::async(exec, add, h.get(), 10u);
    });
    HPX_TEST_EQ(g.get(), 13u);
}

// Kernels written as function objects, compiled for both sides: the members
// are the arguments, the result is that of the call operator
void test_call()
{
    // what can be a kernel written as a function object, and its number
    static_assert(tensix::is_call_kernel_v<sum_below>);
    static_assert(tensix::is_call_kernel_v<scale_both>);
    static_assert(!tensix::is_call_kernel_v<int>);
    static_assert(!tensix::is_call_kernel_v<two_values>);    // no operator()
    static_assert(tensix::call_kernel<sum_below>::operation !=
        tensix::call_kernel<scale_both>::operation);

    auto core = make_core();
    tensix::tensix_executor exec(*core);

    sum_below const sum{10};
    HPX_TEST_EQ(hpx::async(exec, sum).get(), 45u);
    HPX_TEST_EQ(sum(), 45u);    // the same on this side

    // a result of two words
    two_values const r = exec.async_execute(scale_both{1.0f, 2.5f, 2.0f}).get();
    HPX_TEST_EQ(r.sum, 7.0f);
    HPX_TEST_EQ(r.count, 2u);
    HPX_TEST_EQ(exec.sync_execute(sum_below{4}), 6u);

    // the same kernels on the CPUs, as HPX tasks, with the same results
    hpx::execution::parallel_executor const cpus;
    HPX_TEST_EQ(hpx::async(cpus, sum).get(), 45u);
    two_values const s = hpx::async(cpus, scale_both{1.0f, 2.5f, 2.0f}).get();
    HPX_TEST_EQ(s.sum, r.sum);
    HPX_TEST_EQ(s.count, r.count);
}

// An executor that owns its core: the core exists as long as the executor or
// a copy of it does, and no longer
void test_owner()
{
    std::shared_ptr<tensix::tensix_core> core = make_core();
    std::weak_ptr<tensix::tensix_core> const alive = core;

    std::optional<tensix::tensix_executor> copy;
    {
        tensix::tensix_executor const exec(
            std::vector<tensix::target>(1, tensix::target(*core)), core);
        core.reset();    // the executor keeps it now
        HPX_TEST(!alive.expired());
        HPX_TEST_EQ(hpx::async(exec, add, 40u, 2u).get(), 42u);

        copy = exec;
        HPX_TEST(*copy == exec);
    }

    // the copy still has it
    HPX_TEST(!alive.expired());
    HPX_TEST_EQ(hpx::async(*copy, add, 1u, 2u).get(), 3u);

    // and the last copy destroys it (which stops its program)
    copy.reset();
    HPX_TEST(alive.expired());
}

// more commands than fit into the ring, which have to keep their order
void test_order()
{
    auto core = make_core();
    tensix::tensix_executor exec(*core);

    constexpr std::uint32_t n = 1000;
    std::vector<hpx::future<void>> futures;
    for (std::uint32_t i = 0; i != n; ++i)
    {
        if (i % 3 == 0)
            hpx::post(exec, append, tensix::data_address, i);
        else
            futures.push_back(
                hpx::async(exec, append, tensix::data_address, i));
    }
    for (auto& f : futures)
        f.get();
    hpx::async(exec, add, 0u, 0u).get();    // the last one is from post

    std::vector<std::uint32_t> result(n + 1);
    core->read(tensix::data_address, result.data(), result.size());
    HPX_TEST_EQ(result[0], n);
    for (std::uint32_t i = 0; i != n; ++i)
        HPX_TEST_EQ(result[i + 1], i);
}

void test_many_threads()
{
    auto core = make_core();
    tensix::tensix_executor exec(*core);

    std::vector<hpx::future<bool>> futures;
    for (std::uint32_t t = 0; t != 100; ++t)
    {
        futures.push_back(hpx::async([&, t] {
            bool ok = true;
            for (std::uint32_t i = 0; i != 50; ++i)
                ok = ok && hpx::async(exec, add, t, i).get() == t + i;
            return ok;
        }));
    }
    for (auto& f : futures)
        HPX_TEST(f.get());
}

void test_bulk(std::size_t const num_cores)
{
    std::vector<std::unique_ptr<tensix::tensix_core>> cores;
    for (std::size_t i = 0; i != num_cores; ++i)
    {
        cores.push_back(make_core(static_cast<unsigned>(i)));
    }
    tensix::tensix_executor exec(tensix::get_local_targets());

    std::vector<std::uint32_t> shape(101);
    std::iota(shape.begin(), shape.end(), 0u);

    std::vector<hpx::future<std::uint32_t>> futures =
        hpx::parallel::execution::bulk_async_execute(exec, add, shape, 1000u);
    HPX_TEST_EQ(futures.size(), shape.size());
    for (std::uint32_t i = 0; i != futures.size(); ++i)
        HPX_TEST_EQ(futures[i].get(), 1000u + i);

    std::vector<std::uint32_t> const results =
        hpx::parallel::execution::bulk_sync_execute(exec, add, shape, 1000u);
    HPX_TEST_EQ(results.size(), shape.size());
    for (std::uint32_t i = 0; i != results.size(); ++i)
        HPX_TEST_EQ(results[i], 1000u + i);

    // element i runs on core i % num_cores: the address is the same on all
    std::vector<std::uint32_t> const addresses(
        5 * num_cores, tensix::data_address);
    for (auto& f : exec.bulk_async_execute(append, addresses, 7u))
        f.get();
    for (auto const& core : cores)
    {
        std::uint32_t count = 0;
        core->read(tensix::data_address, &count, 1);
        HPX_TEST_EQ(count, 5u);
    }

    bool caught = false;
    try
    {
        exec.bulk_sync_execute(unknown_with_index, shape);
    }
    catch (hpx::exception const&)
    {
        caught = true;
    }
    HPX_TEST(caught);

    shape.clear();
    HPX_TEST(exec.bulk_async_execute(add, shape, 1u).empty());
    HPX_TEST(exec.bulk_sync_execute(add, shape, 1u).empty());
}

void test_sync()
{
    auto core = make_core();
    tensix::tensix_executor exec(*core);

    HPX_TEST_EQ(hpx::sync(exec, add, 40u, 2u), 42u);

    for (std::uint32_t i = 0; i != 10; ++i)
        exec.sync_execute(append, tensix::data_address, i);
    std::uint32_t count = 0;
    core->read(tensix::data_address, &count, 1);
    HPX_TEST_EQ(count, 10u);

    // from many threads at the same time
    std::vector<hpx::future<bool>> futures;
    for (std::uint32_t t = 0; t != 100; ++t)
    {
        futures.push_back(hpx::async(
            [&, t] { return hpx::sync(exec, add, t, 1u) == t + 1; }));
    }
    for (auto& f : futures)
        HPX_TEST(f.get());

    bool caught = false;
    try
    {
        exec.sync_execute(unknown);
    }
    catch (hpx::exception const&)
    {
        caught = true;
    }
    HPX_TEST(caught);
}

void test_unknown_kernel()
{
    auto core = make_core();
    tensix::tensix_executor exec(*core);

    auto f = hpx::async(exec, unknown);
    f.wait();
    HPX_TEST(f.has_exception());

    // the core still works
    HPX_TEST_EQ(hpx::async(exec, add, 1u, 1u).get(), 2u);

    // Only the command that failed has an error, not those after it. More
    // than fit into the ring.
    for (std::uint32_t i = 0; i != 40; ++i)
    {
        auto good = hpx::async(exec, add, i, 2u);
        auto bad = hpx::async(exec, unknown);
        HPX_TEST_EQ(good.get(), i + 2);
        bad.wait();
        HPX_TEST(bad.has_exception());
        HPX_TEST_EQ(hpx::sync(exec, add, i, 3u), i + 3);
    }
}

void test_timeout()
{
    tensix::tensix_core core(
        std::make_unique<dead_memory>(), std::chrono::milliseconds(100));
    tensix::tensix_executor exec(core);

    // some of them don't fit into the ring
    std::vector<hpx::future<std::uint32_t>> futures;
    for (std::uint32_t i = 0; i != 2 * tensix::mailbox::slots; ++i)
        futures.push_back(hpx::async(exec, add, i, i));
    for (auto& f : futures)
    {
        f.wait();
        HPX_TEST(f.has_exception());
    }

    auto f = hpx::async(exec, add, 1u, 1u);
    f.wait();
    HPX_TEST(f.has_exception());

    auto g = tensix::target(core).get_future();
    g.wait();
    HPX_TEST(g.has_exception());
}

// A core on a thread that counts the reads of mailbox::completed
struct counting_memory : tensix::device_memory
{
    tensix::simulated_memory<test_program<tensix::device_ptr>> memory{
        test_program<tensix::device_ptr>()};
    std::size_t completed_reads = 0;

    void write(std::uint32_t address, std::uint32_t const* from,
        std::size_t n) override
    {
        memory.write(address, from, n);
    }
    void read(std::uint32_t address, std::uint32_t* to, std::size_t n) override
    {
        if (address ==
            tensix::mailbox_address + offsetof(tensix::mailbox, completed))
        {
            ++completed_reads;
        }
        memory.read(address, to, n);
    }
    void start() override
    {
        memory.start();
    }
    void stop() override
    {
        memory.stop();
    }
    std::uint32_t position() const noexcept override
    {
        return memory.position();
    }
    tensix::completion_slot completion_reports() override
    {
        return memory.completion_reports();
    }
};

// The end of the commands comes from the completion reports, unless they are
// switched off, and then from the mailbox.
void test_completion_reports()
{
    auto memory = std::make_unique<counting_memory>();
    counting_memory const& counts = *memory;
    std::size_t reads = 0;
    {
        tensix::tensix_core core(std::move(memory));
        tensix::tensix_executor exec(core);

        std::vector<hpx::future<std::uint32_t>> futures;
        for (std::uint32_t i = 0; i != 2 * tensix::mailbox::slots; ++i)
            futures.push_back(hpx::async(exec, add, i, 1u));
        for (std::uint32_t i = 0; i != futures.size(); ++i)
            HPX_TEST_EQ(futures[i].get(), i + 1);

        // and a failed one
        auto f = hpx::async(exec, unknown);
        f.wait();
        HPX_TEST(f.has_exception());
        reads = counts.completed_reads;
    }

    bool const reports =
        hpx::get_config_entry("hpx.tensix.completion_reports", "1") != "0";
    if (reports)
        HPX_TEST_EQ(reads, std::size_t(0));
    else
        HPX_TEST_LT(std::size_t(0), reads);
}

// Without a core, the future has the error.
void test_no_core()
{
    hpx::future<std::uint32_t> f =
        tensix::tensix_device.async_execute(add, 1u, 2u);
    HPX_TEST(f.has_exception());
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    options = vm;

    test_no_core();
    if (vm["cores"].as<unsigned>() >= 2)
        test_targets();
    test_async();
    test_call();
    test_owner();
    test_order();
    test_many_threads();
    test_bulk(1);
    if (vm["cores"].as<unsigned>() >= 3)
        test_bulk(3);
    test_sync();
    test_unknown_kernel();
    test_timeout();
    test_async();    // polling starts again
    if (vm["on"].as<std::string>() == "thread")
        test_completion_reports();

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    auto const desc = test_options();
    hpx::local::init_params params;
    params.desc_cmdline = desc;
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv, params), 0);
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv, params), 0);    // again
    return hpx::util::report_errors();
}
