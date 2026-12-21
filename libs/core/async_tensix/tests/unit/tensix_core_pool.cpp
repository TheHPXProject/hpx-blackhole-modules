//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The pool of Tensix cores, with tensix_executor on the targets it hands out.
// A pool needs real cores: with --on=thread only a pool without cores is
// tested, with --on=ttsim (or card) the pool itself.

#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/testing.hpp>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "../common/test_cores.hpp"
#include "../common/test_kernels.hpp"

namespace {

    // runs the kernel `add` on the first of the targets and checks its result
    bool adds(tensix::leased_targets const& t)
    {
        tensix::tensix_executor const exec(t);
        return hpx::async(exec, add, 40u, 2u).get() == 42u;
    }

    // A locality without Tensix cores: the pool hands out nothing, and the
    // application runs its work on the CPUs instead
    void test_without_cores()
    {
        auto const pool =
            std::make_shared<tensix::core_pool>(tensix::pool_options{});
        tensix::leased_targets const t = pool->acquire(tensix::program{{1}, 1});
        HPX_TEST(t.targets.empty());
        HPX_TEST(!t.owner);
        HPX_TEST_EQ(pool->counts().refused, 1u);
        HPX_TEST_EQ(pool->counts().cores, 0u);

        // the pool of this locality
        HPX_TEST(!tensix::get_local_pool());
        tensix::set_local_pool(pool);
        HPX_TEST(tensix::get_local_pool() == pool);
        tensix::set_local_pool(nullptr);
        HPX_TEST(!tensix::get_local_pool());
    }

    void test_pool(hpx::program_options::variables_map& vm)
    {
        std::string const on = vm["on"].as<std::string>();
        unsigned const x = vm["x"].as<unsigned>();
        unsigned const y = vm["y"].as<unsigned>();

        // three cores in the share, at most two taken at a time
        tensix::pool_options options;
        options.where = on == "card" ? tensix::pool_options::kind::card :
                                       tensix::pool_options::kind::ttsim;
        if (on == "ttsim")
            options.ttsim_library = vm["ttsim"].as<std::string>();
        options.share = {{x, y}, {x, y + 1}, {x, y + 2}};
        options.max_cores = 2;
        auto const pool = std::make_shared<tensix::core_pool>(options);

        tensix::program const p =
            tensix::read_program(vm["program"].as<std::string>());
        HPX_TEST(!p.image.empty() && p.id != 0);

        {
            // Two requests get a core each, the third none: the pool never
            // waits for a core
            tensix::leased_targets const a = pool->acquire(p);
            tensix::leased_targets const b = pool->acquire(p);
            tensix::leased_targets const c = pool->acquire(p);
            HPX_TEST_EQ(a.targets.size(), 1u);
            HPX_TEST_EQ(b.targets.size(), 1u);
            HPX_TEST(c.targets.empty());
            HPX_TEST(a.targets[0] != b.targets[0]);
            HPX_TEST(adds(a));
            HPX_TEST(adds(b));

            auto const n = pool->counts();
            HPX_TEST_EQ(n.cores, 2u);
            HPX_TEST_EQ(n.leases, 2u);
            HPX_TEST_EQ(n.loads, 2u);
            HPX_TEST_EQ(n.refused, 1u);
        }

        // Given back with the program still loaded: the next request gets a
        // core without a load
        {
            tensix::leased_targets const a = pool->acquire(p);
            HPX_TEST(adds(a));
            auto const n = pool->counts();
            HPX_TEST_EQ(n.cores, 2u);
            HPX_TEST_EQ(n.loads, 2u);
            HPX_TEST_EQ(n.leases, 3u);
        }

        // The executor keeps the cores: they go back to the pool when the
        // last copy of the owner is gone, not with the leased_targets
        {
            std::optional<tensix::tensix_executor> exec;
            {
                tensix::leased_targets t = pool->acquire(p, 2);
                HPX_TEST_EQ(t.targets.size(), 2u);
                exec.emplace(HPX_MOVE(t));
            }
            HPX_TEST(pool->acquire(p).targets.empty());    // both are taken
            HPX_TEST_EQ(hpx::async(*exec, add, 1u, 2u).get(), 3u);
            exec.reset();
            HPX_TEST_EQ(pool->acquire(p).targets.size(), 1u);
        }

        // A program with another number is loaded onto a free core
        {
            tensix::program other = p;
            ++other.id;
            tensix::leased_targets const a = pool->acquire(other);
            HPX_TEST(adds(a));
            HPX_TEST_EQ(pool->counts().loads, 3u);
        }

        // More cores than the pool has, with a minimum: refused without
        // loading anything. Up to two, at least two: both cores, the one
        // with the other program gets this one again.
        {
            auto const before = pool->counts();
            tensix::leased_targets const a = pool->acquire(p, 3, 3);
            HPX_TEST(a.targets.empty());
            HPX_TEST_EQ(pool->counts().loads, before.loads);
            HPX_TEST_EQ(pool->counts().refused, before.refused + 1);

            tensix::leased_targets const b = pool->acquire(p, 2, 2);
            HPX_TEST_EQ(b.targets.size(), 2u);
            HPX_TEST_EQ(pool->counts().loads, before.loads + 1);
            HPX_TEST(adds(b));
        }

        // A retired core isn't used again once it is given back; its slot
        // takes the third core of the share
        {
            tensix::target retired_target = [&] {
                tensix::leased_targets const a = pool->acquire(p);
                HPX_TEST(adds(a));
                pool->retire(a);
                HPX_TEST_EQ(pool->counts().retired, 0u);    // still handed out
                return a.targets[0];
            }();
            HPX_TEST_EQ(pool->counts().retired, 1u);

            tensix::leased_targets const b = pool->acquire(p);
            tensix::leased_targets const c = pool->acquire(p);
            HPX_TEST(b.targets.size() == 1u && c.targets.size() == 1u);
            HPX_TEST(b.targets[0] != retired_target);
            HPX_TEST(c.targets[0] != retired_target);
            HPX_TEST(adds(b));
            HPX_TEST(adds(c));
            HPX_TEST_EQ(pool->counts().loads, 5u);    // the third core
        }

        auto const n = pool->counts();
        hpx::util::format_to(std::cout,
            "pool: {} cores, {} leases, {} loads, {} refused, {} retired, "
            "{:.3f} s leased, {} kernel cycles\n",
            n.cores, n.leases, n.loads, n.refused, n.retired, n.leased_seconds,
            n.kernel_cycles)
            << std::flush;
        HPX_TEST_EQ(n.cores, 2u);
        HPX_TEST(n.kernel_cycles > 0);

        // the pool stops its cores here, on this HPX thread
    }
}    // namespace

namespace {

    // Requests at the same time load cores at the same time, outside the
    // lock of the pool: each has to get a core of its own. On the card the
    // lock of a core would refuse a second load, in ttsim nothing does.
    void test_concurrent_loads(hpx::program_options::variables_map& vm)
    {
        unsigned const x = vm["x"].as<unsigned>();
        unsigned const y = vm["y"].as<unsigned>();
        std::string const on = vm["on"].as<std::string>();

        tensix::pool_options options;
        options.where = on == "card" ? tensix::pool_options::kind::card :
                                       tensix::pool_options::kind::ttsim;
        if (on == "ttsim")
            options.ttsim_library = vm["ttsim"].as<std::string>();
        options.share = {{x, y}, {x, y + 1}, {x, y + 2}};
        options.max_cores = 3;
        auto const pool = std::make_shared<tensix::core_pool>(options);

        tensix::program const p =
            tensix::read_program(vm["program"].as<std::string>());

        std::vector<hpx::future<tensix::leased_targets>> asked;
        for (int i = 0; i != 3; ++i)
            asked.push_back(hpx::async([&] { return pool->acquire(p); }));

        // Keeps all of them until the end: a request that starts late would
        // otherwise get a core that was given back, without a load
        std::vector<tensix::leased_targets> leases;
        for (auto& f : asked)
            leases.push_back(f.get());

        std::set<std::uint32_t> positions;
        for (tensix::leased_targets const& t : leases)
        {
            HPX_TEST_EQ(t.targets.size(), 1u);
            if (t.targets.empty())
                continue;
            positions.insert(
                t.targets[0].native_handle().get_device().position());
            HPX_TEST(adds(t));
        }
        HPX_TEST_EQ(positions.size(), 3u);
        HPX_TEST_EQ(pool->counts().loads, 3u);
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    test_without_cores();
    if (vm["on"].as<std::string>() != "thread")
    {
        test_pool(vm);
        test_concurrent_loads(vm);
    }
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
