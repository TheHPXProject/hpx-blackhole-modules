//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What it costs to start a kernel that does nothing and to learn that it has
// ended: with a future, with an HPX thread that waits, and with an object that
// holds the command and is called when it ends, as the operation state of a
// sender does.
//
// --on=instant (default): a core that ends each command at once, so this is the
// time of the software alone. --on=thread, ttsim and card as in the tests.

#include <hpx/config.hpp>
#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/synchronization.hpp>
#include <hpx/modules/testing.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "../common/test_cores.hpp"
#include "../common/test_kernels.hpp"

///////////////////////////////////////////////////////////////////////////////
// Memory that is asked for with operator new, in the whole process. Not inline,
// as the compiler would take malloc and delete for a mismatch.
std::atomic<std::uint64_t> allocations{0};

HPX_NOINLINE void* operator new(std::size_t const size)
{
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size != 0 ? size : 1))
        return p;
    throw std::bad_alloc();
}
HPX_NOINLINE void operator delete(void* p) noexcept
{
    std::free(p);
}
HPX_NOINLINE void operator delete(void* p, std::size_t) noexcept
{
    std::free(p);
}

///////////////////////////////////////////////////////////////////////////////
// A core that has ended each command when the application has sent it
struct instant_memory final : tensix::device_memory
{
    void write(std::uint32_t const address, std::uint32_t const* from,
        std::size_t) override
    {
        if (address ==
            tensix::mailbox_address + offsetof(tensix::mailbox, submitted))
        {
            completed.store(tensix::detail::make_completed(*from, false),
                std::memory_order_release);
        }
    }
    void read(std::uint32_t const address, std::uint32_t* to,
        std::size_t const n) override
    {
        std::fill_n(to, n, 0);
        if (address ==
            tensix::mailbox_address + offsetof(tensix::mailbox, started))
        {
            *to = tensix::mailbox::ready;
        }
        else if (address ==
            tensix::mailbox_address + offsetof(tensix::mailbox, completed))
        {
            *to = completed.load(std::memory_order_acquire);
        }
    }
    void start() override {}
    void stop() override {}
    std::uint32_t position() const noexcept override
    {
        return 0;
    }

    std::atomic<std::uint32_t> completed{0};
};

inline constexpr tensix::kernel<void()> nothing{tensix::empty_operation};

///////////////////////////////////////////////////////////////////////////////
// Runs the kernel n times, one after the other. Each end starts the next one,
// and no HPX thread waits for them but for the last.
class chained_kernels
{
public:
    chained_kernels(tensix::tensix_core& core, std::size_t const n)
      : core_(core)
      , left_(n)
      , done_(1)
    {
    }

    void run()
    {
        start();
        done_.wait();
        if (error_)
            std::rethrow_exception(error_);
    }

private:
    void start()
    {
        core_.submit({nothing.make_command(),
            [this](std::exception_ptr const& e, std::uint32_t const*) {
                ended(e);
            },
            0});
    }
    void ended(std::exception_ptr const& e)
    {
        error_ = e;
        if (!e && --left_ != 0)
            start();
        else
            done_.count_down(1);
    }

    tensix::tensix_core& core_;
    std::size_t left_;
    std::exception_ptr error_;
    hpx::latch done_;
};

///////////////////////////////////////////////////////////////////////////////
// The median over several runs of f, which starts n kernels
template <typename F>
void measure(std::string const& name, std::size_t const n, F&& f)
{
    f();

    constexpr std::size_t runs = 11;
    std::vector<double> ns(runs);
    std::uint64_t const before = allocations.load();
    std::generate(ns.begin(), ns.end(), [&] {
        auto const start = std::chrono::steady_clock::now();
        f();
        std::chrono::duration<double, std::nano> const t =
            std::chrono::steady_clock::now() - start;
        return t.count() / static_cast<double>(n);
    });
    double const allocated = static_cast<double>(allocations.load() - before) /
        static_cast<double>(runs * n);

    std::sort(ns.begin(), ns.end());
    hpx::util::format_to(std::cout,
        "{:-34} {:8.0} ns ({:.0} to {:.0}), {:.2} allocations\n", name,
        ns[runs / 2], ns.front(), ns.back(), allocated)
        << std::flush;
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    std::size_t const n = vm["iterations"].as<std::size_t>();
    {
        std::unique_ptr<tensix::tensix_core> const core =
            vm["on"].as<std::string>() == "instant" ?
            std::make_unique<tensix::tensix_core>(
                std::make_unique<instant_memory>()) :
            make_core(vm);
        tensix::tensix_executor const exec(*core);

        hpx::util::format_to(std::cout,
            "on={} threads={} iterations={}, for each kernel, median of 11\n",
            vm["on"].as<std::string>(), hpx::get_num_worker_threads(), n);

        measure("one by one: future", n, [&] {
            for (std::size_t i = 0; i != n; ++i)
                hpx::async(exec, nothing).get();
        });
        measure("one by one: sync_execute", n, [&] {
            for (std::size_t i = 0; i != n; ++i)
                exec.sync_execute(nothing);
        });
        measure("one by one: then", n, [&] {
            hpx::future<void> f = hpx::async(exec, nothing);
            for (std::size_t i = 1; i != n; ++i)
            {
                f = f.then(hpx::launch::sync, [&exec](hpx::future<void>&& g) {
                    g.get();
                    return hpx::async(exec, nothing);
                });
            }
            f.get();
        });
        measure("one by one: operation state", n,
            [&] { chained_kernels(*core, n).run(); });

        namespace ex = hpx::execution::experimental;
        tensix::tensix_scheduler const sched(exec);
        measure("one by one: sender, sync_wait", n, [&] {
            for (std::size_t i = 0; i != n; ++i)
            {
                hpx::this_thread::experimental::sync_wait(ex::schedule(sched) |
                    ex::then(tensix::bind_kernel(nothing)));
            }
        });
        measure("one by one: sender, make_future", n, [&] {
            for (std::size_t i = 0; i != n; ++i)
                ex::make_future(ex::schedule(sched) |
                    ex::then(tensix::bind_kernel(nothing)))
                    .get();
        });

        // each kernel starts the next one, and a thread waits for the last
        auto const kernel = [&sched] {
            return ex::schedule(sched) | ex::then(tensix::bind_kernel(nothing));
        };
        measure("chains of 8: let_value, sync_wait", n / 8 * 8, [&] {
            for (std::size_t i = 0; i != n / 8; ++i)
            {
                hpx::this_thread::experimental::sync_wait(kernel() |
                    ex::let_value(kernel) | ex::let_value(kernel) |
                    ex::let_value(kernel) | ex::let_value(kernel) |
                    ex::let_value(kernel) | ex::let_value(kernel) |
                    ex::let_value(kernel));
            }
        });
        measure("chains of 8: future, then", n / 8 * 8, [&] {
            for (std::size_t i = 0; i != n / 8; ++i)
            {
                hpx::future<void> f = exec.async_execute(nothing);
                for (int k = 0; k != 7; ++k)
                {
                    f = f.then(hpx::launch::sync, [&](hpx::future<void>&&) {
                        return exec.async_execute(nothing);
                    });
                }
                f.get();
            }
        });

        // as many as the core's ring has room for
        constexpr std::size_t together = tensix::mailbox::slots;
        std::vector<std::uint32_t> const shape(together);
        constexpr tensix::kernel<void(std::uint32_t)> nothing_bulk{
            tensix::empty_operation};
        std::size_t const rounds = (std::max) (n / together, std::size_t(1));

        measure("16 at once: futures", rounds * together, [&] {
            for (std::size_t i = 0; i != rounds; ++i)
                hpx::wait_all(exec.bulk_async_execute(nothing_bulk, shape));
        });
        measure("16 at once: bulk_sync_execute", rounds * together, [&] {
            for (std::size_t i = 0; i != rounds; ++i)
                exec.bulk_sync_execute(nothing_bulk, shape);
        });
        // one command for all of them
        set_index<tensix::device_ptr<std::uint32_t>> const set{
            tensix::device_ptr<std::uint32_t>(tensix::data_address), 0};
        measure("16 at once: bulk_unchunked", rounds * together, [&] {
            for (std::size_t i = 0; i != rounds; ++i)
            {
                hpx::this_thread::experimental::sync_wait(ex::schedule(sched) |
                    ex::bulk_unchunked(ex::par, together, set));
            }
        });
        measure("16 at once: counter", rounds * together, [&] {
            for (std::size_t i = 0; i != rounds; ++i)
            {
                hpx::latch done(together);
                std::vector<tensix::tensix_core::invocation> v(together);
                for (auto& k : v)
                {
                    k = {nothing.make_command(),
                        [&done](std::exception_ptr const&,
                            std::uint32_t const*) { done.count_down(1); },
                        0};
                }
                core->submit(std::move(v));
                done.wait();
            }
        });
    }
    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    using namespace hpx::program_options;
    options_description desc = test_options();
    // clang-format off
    desc.add_options()
        ("iterations", value<std::size_t>()->default_value(20000),
         "how many kernels a run starts");
    // clang-format on

    // another default than in the tests
    std::vector<char*> args(argv, argv + argc);
    std::string instant = "--on=instant";
    if (std::none_of(args.begin() + 1, args.end(),
            [](char const* a) { return std::string(a).starts_with("--on="); }))
    {
        args.push_back(instant.data());
    }

    hpx::local::init_params params;
    params.desc_cmdline = desc;
    return hpx::local::init(
        hpx_main, static_cast<int>(args.size()), args.data(), params);
}
