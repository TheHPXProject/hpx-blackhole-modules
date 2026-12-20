//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/core_pool.hpp>
#include <hpx/async_tensix/detail/tensix_tile.hpp>
#include <hpx/async_tensix/device_memory.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/async_tensix/tensix_core.hpp>
#include <hpx/modules/assertion.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/synchronization.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hpx::tensix::experimental {

    namespace {

        using clock = std::chrono::steady_clock;
        using position_type = std::pair<unsigned, unsigned>;

        // card_memory uses two windows of the L2CPU for each core, and
        // windows 216 to 223 are free (see bh_nodes.c of the card's Linux)
        constexpr unsigned first_window = 216;
        constexpr std::size_t card_windows = 4;
    }    // namespace

    ///////////////////////////////////////////////////////////////////////////
    program make_program(std::vector<std::uint32_t> image)
    {
        detail::check_program(image);

        program p;
        p.image = HPX_MOVE(image);

        // FNV-1a over the bytes of the image, in the order of the file (the
        // Tensix cores and the X280 are little-endian). Programs are told
        // apart by this number: a core that has a program with the same
        // number keeps it.
        p.id = 0xcbf29ce484222325ull;
        for (std::uint32_t const word : p.image)
        {
            for (unsigned byte = 0; byte != 4; ++byte)
            {
                p.id ^= (word >> (8 * byte)) & 0xffu;
                p.id *= 0x100000001b3ull;
            }
        }
        return p;
    }

    program read_program(std::string const& file)
    {
        return make_program(detail::read_program(file));
    }

    ///////////////////////////////////////////////////////////////////////////
    struct core_pool::data
    {
        // One place for a core. It keeps its windows; the core in it changes
        // when it fails, or when another process had the old one.
        struct slot
        {
            enum class state
            {
                empty,      // no core
                loading,    // take() is getting a core or loading a program
                idle,       // a core with a program, not handed out
                leased,     // handed out
            };

            state st = state::empty;
            unsigned window = 0;    // the first of its two windows (card only)

            // valid unless empty. The core doesn't change while the slot is
            // leased, so the owner reads it without the lock.
            position_type position{};
            std::unique_ptr<tensix_core> core;
            std::uint64_t program_id = 0;

            // while leased
            bool failed = false;    // see retire()
            clock::time_point leased_since{};
            std::uint32_t cycles_at_lease = 0;
        };

        // What leased_targets::owner points to: the slots of one acquire().
        // The last copy of it gives them back.
        struct owner;

        explicit data(pool_options o);

        // One core with the program, or nothing. Counts the loads, not the
        // leases.
        std::optional<std::size_t> take(program const& p);

        // Gives the slots back: retired if they failed, else idle with their
        // program
        void release(std::vector<std::size_t> const& taken) noexcept;

        pool_options const options;
        mutable hpx::spinlock mtx;
        std::vector<slot> slots;    // never resized after the constructor
        std::vector<position_type> retired;    // not tried again
        pool_counts totals;
    };

    struct core_pool::data::owner
    {
        owner(std::shared_ptr<core_pool> p, data& d) noexcept
          : pool(HPX_MOVE(p))
          , pool_data(d)
        {
        }

        owner(owner const&) = delete;
        owner& operator=(owner const&) = delete;

        ~owner()
        {
            pool_data.release(taken);
        }

        std::shared_ptr<core_pool> pool;    // keeps pool_data alive
        data& pool_data;
        std::vector<std::size_t> taken;
    };

    namespace {

        // The time a core has spent in kernels, or fallback if the core
        // doesn't answer: the counts are no reason to fail.
        std::uint32_t read_cycles(
            tensix_core& core, std::uint32_t const fallback) noexcept
        {
            try
            {
                return core.cycles();
            }
            catch (...)
            {
                return fallback;
            }
        }

        // Takes the core at position, resets it and starts the program
        // (tensix_core's constructor does). Throws hpx::error::lock_error if
        // another process of this node has the core, and other errors if the
        // core can't be used.
        std::unique_ptr<tensix_core> load(pool_options const& options,
            position_type const position, unsigned const window,
            std::vector<std::uint32_t> image)
        {
            std::unique_ptr<device_memory> memory;
            if (options.where == pool_options::kind::card)
            {
                memory = std::make_unique<card_memory>(
                    position.first, position.second, window, HPX_MOVE(image));
            }
            else
            {
                HPX_ASSERT(options.where == pool_options::kind::ttsim);
                memory = std::make_unique<ttsim_memory>(options.ttsim_library,
                    position.first, position.second, HPX_MOVE(image));
            }
            return std::make_unique<tensix_core>(
                HPX_MOVE(memory), options.timeout);
        }
    }    // namespace

    core_pool::data::data(pool_options o)
      : options(HPX_MOVE(o))
    {
        std::size_t n = options.where == pool_options::kind::none ?
            0 :
            (std::min) (options.max_cores, options.share.size());
        if (options.where == pool_options::kind::card)
            n = (std::min) (n, card_windows);

        slots.resize(n);
        for (std::size_t i = 0; i != n; ++i)
            slots[i].window = first_window + 2 * static_cast<unsigned>(i);
    }

    std::optional<std::size_t> core_pool::data::take(program const& p)
    {
        std::unique_lock<hpx::spinlock> l(mtx);

        // 1. A free core that has the program already: no load, no reset
        for (std::size_t i = 0; i != slots.size(); ++i)
        {
            slot& s = slots[i];
            if (s.st == slot::state::idle && s.program_id == p.id)
            {
                s.st = slot::state::leased;
                s.failed = false;
                s.leased_since = clock::now();
                l.unlock();

                // a read from the core, so outside the lock
                s.cycles_at_lease = read_cycles(*s.core, 0);
                return i;
            }
        }

        // 2. A slot without a core, or else 3. a free core with another
        // program. The slot is marked as loading, so that nobody else uses
        // it, and the core is taken without holding the lock: starting a
        // program waits until it runs.
        std::size_t chosen = slots.size();
        for (auto const wanted : {slot::state::empty, slot::state::idle})
        {
            for (std::size_t i = 0; i != slots.size() && chosen == slots.size();
                ++i)
            {
                if (slots[i].st == wanted)
                    chosen = i;
            }
        }
        if (chosen == slots.size())
            return std::nullopt;

        slot& s = slots[chosen];
        bool const had_core = s.st == slot::state::idle;
        std::unique_ptr<tensix_core> old = HPX_MOVE(s.core);
        position_type const old_position = s.position;
        s.st = slot::state::loading;
        l.unlock();

        // Stop the old program first: this releases the lock of its core, and
        // the windows are free for the new one. The old core is tried first
        // again, as it is most likely still free.
        old.reset();

        std::vector<position_type> candidates;
        if (had_core)
            candidates.push_back(old_position);
        for (auto const& position : options.share)
        {
            if (!(had_core && position == old_position))
                candidates.push_back(position);
        }

        std::unique_ptr<tensix_core> core;
        position_type position{};
        for (auto const& candidate : candidates)
        {
            // Claim the position under the lock before loading it: other
            // slots may be loading at the same time. Skip it if another slot
            // has it or claims it, or if it failed. On the card the lock of
            // the core would refuse a second load, but not in ttsim.
            {
                std::lock_guard<hpx::spinlock> lg(mtx);
                bool const taken =
                    std::ranges::find(retired, candidate) != retired.end() ||
                    std::ranges::any_of(slots, [&](slot const& other) {
                        return &other != &s && other.st != slot::state::empty &&
                            other.position == candidate;
                    });
                if (taken)
                    continue;
                s.position = candidate;
            }

            bool usable = true;
            try
            {
                core = load(options, candidate, s.window, p.image);
                position = candidate;
                break;
            }
            catch (hpx::exception const& e)
            {
                // Another process of this node has it: try the next one.
                // Anything else means that this core can't be used (no clock,
                // the program doesn't start).
                usable = e.get_error() == hpx::error::lock_error;
            }
            catch (std::exception const&)
            {
                usable = false;
            }

            if (!usable)
            {
                std::lock_guard<hpx::spinlock> lg(mtx);
                retired.push_back(candidate);
                ++totals.retired;
            }
        }

        l.lock();
        if (!core)
        {
            s.st = slot::state::empty;
            return std::nullopt;
        }

        s.core = HPX_MOVE(core);
        s.position = position;
        s.program_id = p.id;
        s.st = slot::state::leased;
        s.failed = false;
        s.leased_since = clock::now();
        ++totals.loads;
        l.unlock();

        s.cycles_at_lease = read_cycles(*s.core, 0);
        return chosen;
    }

    void core_pool::data::release(
        std::vector<std::size_t> const& taken) noexcept
    {
        if (taken.empty())
            return;

        // Which of them failed: a failed core may not answer, so its cycles
        // aren't read
        std::vector<bool> failed(taken.size());
        {
            std::lock_guard<hpx::spinlock> l(mtx);
            for (std::size_t i = 0; i != taken.size(); ++i)
                failed[i] = slots[taken[i]].failed;
        }

        // outside the lock, as in take()
        std::vector<std::uint32_t> cycles(taken.size());
        for (std::size_t i = 0; i != taken.size(); ++i)
        {
            slot& s = slots[taken[i]];
            cycles[i] = failed[i] ? s.cycles_at_lease :
                                    read_cycles(*s.core, s.cycles_at_lease);
        }

        std::vector<std::unique_ptr<tensix_core>> broken;
        {
            std::lock_guard<hpx::spinlock> l(mtx);
            auto const now = clock::now();
            for (std::size_t i = 0; i != taken.size(); ++i)
            {
                slot& s = slots[taken[i]];
                HPX_ASSERT(s.st == slot::state::leased);

                totals.leased_seconds +=
                    std::chrono::duration<double>(now - s.leased_since).count();
                // unsigned arithmetic: correct across one wrap-around
                totals.kernel_cycles +=
                    static_cast<std::uint32_t>(cycles[i] - s.cycles_at_lease);

                if (failed[i])
                {
                    // The slot keeps its windows for another core; this core
                    // isn't tried again
                    retired.push_back(s.position);
                    ++totals.retired;
                    broken.push_back(HPX_MOVE(s.core));
                    s.st = slot::state::empty;
                }
                else
                {
                    s.st = slot::state::idle;    // keeps its program
                }
            }
        }

        // Destroying a core waits until its program has stopped, at most for
        // the timeout. Outside the lock.
        broken.clear();
    }

    ///////////////////////////////////////////////////////////////////////////
    core_pool::core_pool(pool_options options)
      : data_(std::make_unique<data>(HPX_MOVE(options)))
    {
    }

    // Every owner holds the pool, so no core is handed out any more. The cores
    // stop their programs and release their locks when data_ is destroyed;
    // this has to run on an HPX thread (see tensix_core).
    core_pool::~core_pool() = default;

    leased_targets core_pool::acquire(
        program const& p, std::size_t const cores, std::size_t min_cores)
    {
        if (cores == 0)
            return {};
        min_cores = (std::min) (min_cores, cores);

        data& d = *data_;
        {
            // Too few slots that aren't taken: refused at once, without
            // loading programs onto cores that the request couldn't use
            std::lock_guard<hpx::spinlock> l(d.mtx);
            auto const usable = static_cast<std::size_t>(
                std::ranges::count_if(d.slots, [](data::slot const& s) {
                    return s.st == data::slot::state::empty ||
                        s.st == data::slot::state::idle;
                }));
            if (usable < min_cores)
            {
                ++d.totals.refused;
                return {};
            }
        }

        // The owner gives back what it has taken, also if fewer than
        // min_cores were found (other threads took them meanwhile, or the
        // cores of the share were in use by other processes)
        auto o = std::make_shared<data::owner>(shared_from_this(), d);
        while (o->taken.size() != cores)
        {
            std::optional<std::size_t> const i = d.take(p);
            if (!i)
                break;
            o->taken.push_back(*i);
        }

        {
            std::lock_guard<hpx::spinlock> l(d.mtx);
            if (o->taken.size() < min_cores)
            {
                ++d.totals.refused;
                return {};    // o gives back the cores it has
            }
            d.totals.leases += o->taken.size();
        }

        // The cores of leased slots don't change, so no lock is needed
        leased_targets result;
        result.targets.reserve(o->taken.size());
        for (std::size_t const i : o->taken)
            result.targets.emplace_back(*d.slots[i].core);
        result.owner = HPX_MOVE(o);
        return result;
    }

    void core_pool::retire(leased_targets const& t)
    {
        data& d = *data_;
        std::lock_guard<hpx::spinlock> l(d.mtx);
        for (data::slot& s : d.slots)
        {
            if (s.st == data::slot::state::leased &&
                std::ranges::find(t.targets, target(*s.core)) !=
                    t.targets.end())
            {
                s.failed = true;    // retired when it is given back
            }
        }
    }

    pool_counts core_pool::counts() const
    {
        data const& d = *data_;
        std::lock_guard<hpx::spinlock> l(d.mtx);
        pool_counts c = d.totals;
        c.cores = static_cast<std::size_t>(
            std::ranges::count_if(d.slots, [](data::slot const& s) {
                return s.st == data::slot::state::idle ||
                    s.st == data::slot::state::leased;
            }));
        return c;
    }

    ///////////////////////////////////////////////////////////////////////////
    namespace {

        hpx::spinlock local_pool_mtx;
        std::shared_ptr<core_pool> local_pool;
    }    // namespace

    std::shared_ptr<core_pool> get_local_pool()
    {
        std::lock_guard<hpx::spinlock> l(local_pool_mtx);
        return local_pool;
    }

    void set_local_pool(std::shared_ptr<core_pool> pool)
    {
        std::shared_ptr<core_pool> old;
        {
            std::lock_guard<hpx::spinlock> l(local_pool_mtx);
            old = std::exchange(local_pool, HPX_MOVE(pool));
        }
        // The old pool, unless an owner still holds it, stops its cores here,
        // outside the lock
    }
}    // namespace hpx::tensix::experimental
