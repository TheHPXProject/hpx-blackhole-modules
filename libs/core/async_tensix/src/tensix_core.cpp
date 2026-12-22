//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/get_targets.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/async_tensix/tensix_core.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/execution_base.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/threading_base.hpp>

#include "launch_timing.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <typeinfo>
#include <utility>
#include <vector>

namespace hpx::tensix::experimental {

    namespace detail {

        // The cores the scheduler polls
        struct core_registry
        {
            using polling_status =
                hpx::threads::policies::detail::polling_status;

            // held by add and remove, and while targets are made of cores
            hpx::spinlock mtx;
            std::vector<tensix_core*> cores;

            // the commands that haven't ended, of all cores
            std::atomic<std::size_t> open{0};

            // Several workers poll at the same time, each a few cores, so
            // that the reads from the cores (0.39 us each on the card)
            // overlap. The workers that poll, and whether cores is being
            // changed: then none starts, and the change waits until those
            // that poll have finished.
            std::atomic<std::size_t> pollers{0};
            std::atomic<bool> changing{false};

            // where the next worker starts
            std::atomic<std::size_t> next{0};

            // How many cores a worker polls at a time: a worker that runs
            // tasks polls between two of them, and shouldn't spend much
            // longer on it than on reading a few cores.
            static constexpr std::size_t cores_per_poll = 8;

            static core_registry& get()
            {
                static core_registry registry;
                return registry;
            }

            static polling_status poll(void*)
            {
                auto& self = get();
                if (self.open.load(std::memory_order_relaxed) == 0)
                    return polling_status::idle;

                std::vector<tensix_core::finished> done;
                if (!self.poll_some(done))
                    return polling_status::idle;

                // without a lock, this may run continuations
                for (auto& d : done)
                {
                    d.callback(HPX_MOVE(d.error), d.results);
                    self.open.fetch_sub(1, std::memory_order_relaxed);
                }

                return self.open.load(std::memory_order_relaxed) == 0 ?
                    polling_status::idle :
                    polling_status::busy;
            }

            // Poll up to cores_per_poll cores, from where the last worker
            // stopped; a core that another worker polls is skipped (see
            // tensix_core::poll). False if cores is being changed.
            bool poll_some(std::vector<tensix_core::finished>& done)
            {
                pollers.fetch_add(1, std::memory_order_seq_cst);
                if (changing.load(std::memory_order_seq_cst))
                {
                    pollers.fetch_sub(1, std::memory_order_seq_cst);
                    return false;
                }

                std::size_t const size = cores.size();
                if (size != 0)
                {
                    std::size_t const count = (std::min) (size, cores_per_poll);
                    std::size_t const first =
                        next.fetch_add(count, std::memory_order_relaxed);
                    for (std::size_t i = 0; i != count; ++i)
                        cores[(first + i) % size]->poll(done);
                }

                pollers.fetch_sub(1, std::memory_order_seq_cst);
                return true;
            }

            static std::size_t work_count(void*)
            {
                return get().open.load(std::memory_order_relaxed);
            }

            static auto* scheduler()
            {
                return hpx::resource::get_thread_pool(0).get_scheduler();
            }

            // Change cores, once no worker polls. Called with mtx held.
            template <typename F>
            void change(F&& f)
            {
                // spins without suspending the thread, which holds mtx: a
                // worker polls only a few cores
                changing.store(true, std::memory_order_seq_cst);
                hpx::util::yield_while<false>(
                    [&] {
                        return pollers.load(std::memory_order_seq_cst) != 0;
                    },
                    "tensix core_registry::change");
                f();
                changing.store(false, std::memory_order_seq_cst);
            }

            void add(tensix_core* core);
            void remove(tensix_core* core);
        };

        // stays valid, as a worker may still call it once after its removal
        constexpr hpx::threads::policies::detail::polling_function
            polling_function{
                &core_registry::poll, &core_registry::work_count, nullptr};

        void core_registry::add(tensix_core* core)
        {
            std::unique_lock<hpx::spinlock> l(mtx);
            if (cores.empty())
                scheduler()->add_polling_function(&polling_function);
            change([&] { cores.push_back(core); });
        }

        void core_registry::remove(tensix_core* core)
        {
            std::unique_lock<hpx::spinlock> l(mtx);
            change([&] {
                cores.erase(std::find(cores.begin(), cores.end(), core));
            });
            if (cores.empty())
                scheduler()->remove_polling_function(&polling_function);
        }
    }    // namespace detail

    std::vector<target> get_local_targets()
    {
        auto& registry = detail::core_registry::get();
        std::lock_guard<hpx::spinlock> l(registry.mtx);

        std::vector<target> targets;
        targets.reserve(registry.cores.size());
        for (tensix_core* core : registry.cores)
            targets.emplace_back(*core);
        return targets;
    }

    std::vector<target> detail::get_existing_targets()
    {
        std::vector<target> targets = get_local_targets();
        if (targets.empty())
        {
            HPX_THROW_EXCEPTION(hpx::error::invalid_status,
                "tensix::get_local_targets", "there is no tensix_core");
        }
        return targets;
    }

    hpx::future<void> target::get_future() const
    {
        hpx::promise<void> p;
        hpx::future<void> f = p.get_future();
        native_handle().get_device().submit(
            {command{empty_operation, {}, command_status::success, {}},
                [p = HPX_MOVE(p)](
                    std::exception_ptr e, std::uint32_t const*) mutable {
                    if (e)
                        p.set_exception(HPX_MOVE(e));
                    else
                        p.set_value();
                },
                0});
        return f;
    }

    void target::synchronize() const
    {
        get_future().get();
    }

    ///////////////////////////////////////////////////////////////////////////
    namespace detail {

        // for all cores, as an allocation may be on several
        hpx::spinlock allocation_mtx;

        // the first gap that is large enough, and is free on all cores
        std::uint32_t core_memory::allocate(
            std::vector<target> const& targets, std::size_t const bytes)
        {
            // where the memory of all targets ends: some may have programs for
            // the compute processors, others not
            std::uint32_t end = l1_size;
            for (target const& t : targets)
            {
                end =
                    (std::min) (end, t.native_handle().get_device().data_end());
            }
            // begin may be behind it, after a range that only another target has
            auto const fits = [end](std::uint32_t const begin,
                                  std::uint32_t const size) {
                return begin <= end && size <= end - begin;
            };

            std::unique_lock<hpx::spinlock> l(allocation_mtx);
            if (bytes <= end)
            {
                // the caches of the processors have lines of 16 bytes
                auto const size =
                    (std::max) (static_cast<std::uint32_t>(bytes + 15) / 16 *
                            16,
                        std::uint32_t(16));

                std::uint32_t begin = data_address;
                for (bool moved = true; moved && fits(begin, size);)
                {
                    moved = false;
                    for (target const& t : targets)
                    {
                        for (auto const& [used_begin, used_end] :
                            t.native_handle().memory_->used_)
                        {
                            if (used_begin < begin + size && begin < used_end)
                            {
                                begin = used_end;
                                moved = true;
                            }
                        }
                    }
                }
                if (fits(begin, size))
                {
                    for (target const& t : targets)
                    {
                        t.native_handle().memory_->used_.emplace(
                            begin, begin + size);
                    }
                    return begin;
                }
            }
            l.unlock();
            HPX_THROW_EXCEPTION(hpx::error::out_of_memory,
                "tensix::block_allocator",
                "the memory of the Tensix core is full");
        }

        void core_memory::deallocate(std::vector<target> const& targets,
            std::uint32_t const address) noexcept
        {
            std::lock_guard<hpx::spinlock> l(allocation_mtx);
            for (target const& t : targets)
                t.native_handle().memory_->used_.erase(address);
        }
    }    // namespace detail

    namespace {

        std::uint32_t command_address(std::uint32_t const index) noexcept
        {
            return static_cast<std::uint32_t>(mailbox_address +
                offsetof(mailbox, commands) +
                index % mailbox::slots * sizeof(command));
        }
    }    // namespace

    ///////////////////////////////////////////////////////////////////////////
    tensix_core::tensix_core(std::unique_ptr<device_memory> memory,
        std::chrono::milliseconds const timeout)
      : memory_(HPX_MOVE(memory))
      , used_(std::make_shared<detail::core_memory>(*this))
      , timeout_(timeout)
    {
        std::uint32_t const zeros[sizeof(mailbox) / 4] = {};
        memory_->write(mailbox_address, zeros, std::size(zeros));
        memory_->start();

        auto const start = std::chrono::steady_clock::now();
        while (read_word(offsetof(mailbox, started)) != mailbox::ready)
        {
            if (std::chrono::steady_clock::now() - start > timeout_)
            {
                HPX_THROW_EXCEPTION(hpx::error::kernel_error,
                    "tensix_core::tensix_core",
                    "the program on the Tensix core doesn't start");
            }
            hpx::execution_base::this_thread::yield("tensix_core");
        }
        detail::core_registry::get().add(this);
    }

    tensix_core::~tensix_core()
    {
        hpx::promise<bool> p;
        hpx::future<bool> stopped = p.get_future();
        submit({command{stop_operation, {}, command_status::success, {}},
            [p = HPX_MOVE(p)](std::exception_ptr const& e,
                std::uint32_t const*) mutable { p.set_value(!e); },
            0});

        bool const success = stopped.get();
        detail::core_registry::get().remove(this);
        if (success)
            memory_->stop();
    }

    // A word of the mailbox
    std::uint32_t tensix_core::read_word(std::size_t const offset)
    {
        std::uint32_t value;
        memory_->read(
            static_cast<std::uint32_t>(mailbox_address + offset), &value, 1);
        return value;
    }

    void tensix_core::submit(invocation&& i)
    {
        std::vector<invocation> v;
        v.push_back(HPX_MOVE(i));
        submit(HPX_MOVE(v));
    }

    void tensix_core::submit(std::vector<invocation>&& v)
    {
        auto& timing = detail::launch_timing::get();
        timing.submit_commands.add(v.size() * 1000);
        detail::launch_timing::scope const timed{timing.submit};
        std::exception_ptr error;
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            error = error_;
            if (!error)
            {
                accept(HPX_MOVE(v));
                send();
            }
        }
        if (error)
        {
            for (auto& i : v)
                i.callback(error, nullptr);
        }
    }

    void tensix_core::submit(std::vector<batch>&& batches)
    {
        // one batch for each core, in the order in which they are locked
        std::sort(batches.begin(), batches.end(),
            [](batch const& lhs, batch const& rhs) {
                return std::less<tensix_core*>()(lhs.core, rhs.core);
            });
        auto out = batches.begin();
        for (auto first = batches.begin(); first != batches.end();)
        {
            auto const last = std::find_if(first, batches.end(),
                [&](batch const& b) { return b.core != first->core; });
            std::for_each(std::next(first), last, [&](batch& b) {
                std::move(b.invocations.begin(), b.invocations.end(),
                    std::back_inserter(first->invocations));
            });
            if (!first->invocations.empty())
            {
                if (out != first)    // not onto itself, which would empty it
                    *out = HPX_MOVE(*first);
                ++out;
            }
            first = last;
        }
        batches.erase(out, batches.end());
        if (batches.empty())
            return;
        if (batches.size() == 1)
        {
            batches.front().core->submit(HPX_MOVE(batches.front().invocations));
            return;
        }

        auto& timing = detail::launch_timing::get();
        timing.submit_commands.add(1000 *
            std::accumulate(batches.begin(), batches.end(), std::size_t(0),
                [](std::size_t n, batch const& b) {
                    return n + b.invocations.size();
                }));
        detail::launch_timing::scope const timed{timing.submit};
        std::uint64_t const lock_start = detail::launch_timing::now();

        // Lock all of them, without holding one while waiting for another
        // (the thread may be suspended there).
        std::vector<std::unique_lock<hpx::spinlock>> locks;
        locks.reserve(batches.size());
        for (;;)
        {
            locks.emplace_back(batches.front().core->mtx_);
            bool const all = std::all_of(
                std::next(batches.begin()), batches.end(), [&](batch& b) {
                    std::unique_lock<hpx::spinlock> l(
                        b.core->mtx_, std::try_to_lock);
                    if (!l.owns_lock())
                        return false;
                    locks.push_back(HPX_MOVE(l));
                    return true;
                });
            if (all)
                break;
            locks.clear();
            hpx::execution_base::this_thread::yield("tensix_core::submit");
        }
        timing.lock_wait.add(detail::launch_timing::now() - lock_start);

        // The commands of all cores, one wait for each type of memory until
        // they have arrived, then the counters and one more wait (see
        // publish). Nothing between the first post and the last order may
        // suspend the thread, as order waits only for the writes of the CPU
        // core it runs on.
        std::vector<std::pair<batch*, std::exception_ptr>> failed;
        std::vector<tensix_core*> staged;
        std::for_each(batches.begin(), batches.end(), [&](batch& b) {
            if (b.core->error_)
            {
                failed.emplace_back(&b, b.core->error_);
                return;
            }
            b.core->accept(HPX_MOVE(b.invocations));
            if (b.core->stage())
                staged.push_back(b.core);
        });
        // one memory of each type
        std::vector<device_memory*> types;
        std::for_each(staged.begin(), staged.end(), [&](tensix_core* core) {
            device_memory& memory = *core->memory_;
            if (std::none_of(types.begin(), types.end(),
                    [&](device_memory const* other) {
                        return typeid(*other) == typeid(memory);
                    }))
            {
                types.push_back(&memory);
            }
        });
        auto const order = [&] {
            std::for_each(types.begin(), types.end(),
                [](device_memory* memory) { memory->order(); });
        };
        order();
        std::for_each(staged.begin(), staged.end(),
            [](tensix_core* core) { core->publish(); });
        order();

        locks.clear();

        std::for_each(failed.begin(), failed.end(), [](auto& f) {
            std::for_each(f.first->invocations.begin(),
                f.first->invocations.end(),
                [&](invocation& i) { i.callback(f.second, nullptr); });
        });
    }

    // Take commands to run. Called with mtx_ held.
    void tensix_core::accept(std::vector<invocation>&& v)
    {
        // before they can end
        detail::core_registry::get().open.fetch_add(
            v.size(), std::memory_order_relaxed);
        if (active_.empty())
            progress_ = true;    // the timeout starts now
        std::move(v.begin(), v.end(), std::back_inserter(waiting_));
    }

    // Write commands to the ring while there is room, without waiting until
    // they have arrived (see device_memory::post). Whether any were written.
    // Called with mtx_ held.
    bool tensix_core::stage()
    {
        bool sent = false;
        for (; !waiting_.empty() && active_.size() != mailbox::slots;
            sent = true)
        {
            // the part that the Tensix core reads
            constexpr std::size_t n = 1 + command::max_arguments;
            static_assert(offsetof(command, status) == n * 4);
            static_assert(offsetof(command, results) == (n + 1) * 4);

            command const& c = waiting_.front().cmd;
            std::uint32_t words[n + 2] = {c.operation};
            std::copy_n(c.arguments, command::max_arguments, words + 1);
            words[n + 1] = c.results[0];
            memory_->post(command_address(submitted_++), words,
                detail::has_halo_update(c.operation) ? n + 2 : n);

            active_.push_back({HPX_MOVE(waiting_.front().callback),
                waiting_.front().results, detail::launch_timing::now()});
            waiting_.pop_front();
        }
        return sent;
    }

    // The counter after the commands, once they have arrived. It has to
    // arrive before the mutex is released: the next counter may be written by
    // another CPU core, and must not arrive before this one (see send).
    // Called with mtx_ held.
    void tensix_core::publish()
    {
        memory_->post(
            mailbox_address + offsetof(mailbox, submitted), &submitted_, 1);
    }

    // Move commands to the ring while there is room. Called with mtx_ held.
    void tensix_core::send()
    {
        if (stage())
        {
            memory_->order();
            publish();
            memory_->order();
        }
    }

    // Collect the commands that have ended.
    void tensix_core::poll(std::vector<finished>& done)
    {
        auto& timing = detail::launch_timing::get();
        std::unique_lock<hpx::spinlock> l(mtx_, std::try_to_lock);
        if (!l.owns_lock())
        {
            timing.core_busy.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (active_.empty())
            return;

        detail::launch_timing::scope const timed{timing.poll_read};
        std::uint32_t const completed = read_word(offsetof(mailbox, completed));
        std::uint32_t const count =
            detail::completed_since(completed, completed_);
        if (count == 0)
            timing.empty_reads.fetch_add(1, std::memory_order_relaxed);
        if (count != 0)
        {
            // a wrong value would end commands that don't exist
            if (count > active_.size())
            {
                fail_all(done);
                return;
            }

            for (std::uint32_t i = 0; i != count; ++i, ++completed_)
            {
                // Every word that is read from the Tensix core takes time.
                std::uint32_t const address = command_address(completed_);
                finished f{HPX_MOVE(active_.front().callback), nullptr, {}};
                if (active_.front().results != 0)
                {
                    memory_->read(static_cast<std::uint32_t>(
                                      address + offsetof(command, results)),
                        f.results, active_.front().results);
                }
                if (detail::has_failed(completed) &&
                    static_cast<command_status>(read_word(address -
                        mailbox_address + offsetof(command, status))) !=
                        command_status::success)
                {
                    f.error = HPX_GET_EXCEPTION(hpx::error::kernel_error,
                        "tensix_core::poll",
                        "the program on the Tensix core doesn't know this "
                        "kernel");
                }
                done.push_back(HPX_MOVE(f));
                timing.latency.add(
                    detail::launch_timing::now() - active_.front().written);
                active_.pop_front();
            }
            progress_ = true;
            send();
            return;
        }

        // Look at the clock only now and then.
        if (++idle_polls_ % 1024 != 0)
            return;
        auto const now = std::chrono::steady_clock::now();
        if (progress_)
        {
            progress_ = false;
            last_progress_ = now;
        }
        else if (now - last_progress_ > timeout_)
        {
            fail_all(done);
        }
    }

    // The Tensix core can't be used any more. Called with mtx_ held.
    void tensix_core::fail_all(std::vector<finished>& done)
    {
        error_ = HPX_GET_EXCEPTION(hpx::error::kernel_error,
            "tensix_core::poll", "the Tensix core doesn't answer");
        for (auto& r : active_)
            done.push_back({HPX_MOVE(r.callback), error_, {}});
        for (auto& i : waiting_)
            done.push_back({HPX_MOVE(i.callback), error_, {}});
        active_.clear();
        waiting_.clear();
    }

    void tensix_core::write(std::uint32_t const address,
        std::uint32_t const* from, std::size_t const n)
    {
        memory_->write(address, from, n);
    }

    void tensix_core::read(
        std::uint32_t const address, std::uint32_t* to, std::size_t const n)
    {
        memory_->read(address, to, n);
    }

    std::uint32_t tensix_core::data_end() const noexcept
    {
        return memory_->data_end();
    }

    std::uint32_t tensix_core::position() const noexcept
    {
        return memory_->position();
    }

    bool tensix_core::can_reach(tensix_core const& other) const noexcept
    {
        device_memory const& mine = *memory_;
        device_memory const& others = *other.memory_;
        return typeid(mine) == typeid(others);
    }

    std::uint32_t tensix_core::cycles()
    {
        return read_word(offsetof(mailbox, cycles));
    }
}    // namespace hpx::tensix::experimental
