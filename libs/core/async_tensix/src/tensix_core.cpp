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
#include <hpx/modules/functional.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/lock_registration.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/threading_base.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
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

                tensix_core::finished_list done;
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
            bool poll_some(tensix_core::finished_list& done)
            {
                pollers.fetch_add(1, std::memory_order_seq_cst);

                // released on every exit, also when reading a core throws
                auto const release = hpx::experimental::scope_exit([this] {
                    pollers.fetch_sub(1, std::memory_order_seq_cst);
                });

                if (changing.load(std::memory_order_seq_cst))
                    return false;

                std::size_t const size = cores.size();
                if (size != 0)
                {
                    std::size_t const count = (std::min) (size, cores_per_poll);
                    std::size_t const first =
                        next.fetch_add(count, std::memory_order_relaxed);
                    for (std::size_t i = 0; i != count; ++i)
                        cores[(first + i) % size]->poll(done);
                }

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

            // Change cores, once no worker polls. Called with mtx held by l.
            template <typename F>
            void change(std::unique_lock<hpx::spinlock>& l, F&& f)
            {
                // A worker polls only a few cores, but a read of a core can
                // take long (on ttsim), and then the wait suspends the thread,
                // which holds mtx. No worker takes mtx, and a thread that
                // waits for it in add, remove or get_local_targets yields.
                changing.store(true, std::memory_order_seq_cst);

                // polling resumes also when the change throws
                auto const reset = hpx::experimental::scope_exit([this] {
                    changing.store(false, std::memory_order_seq_cst);
                });

                [[maybe_unused]] hpx::util::ignore_while_checking il(&l);
                hpx::util::yield_while<false>(
                    [&] {
                        return pollers.load(std::memory_order_seq_cst) != 0;
                    },
                    "tensix core_registry::change");
                f();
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
            change(l, [&] { cores.push_back(core); });
        }

        void core_registry::remove(tensix_core* core)
        {
            std::unique_lock<hpx::spinlock> l(mtx);
            change(l, [&] {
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

        // The core reports the end of its commands to a word that is faster
        // to read than the mailbox, where its memory offers one, unless
        // hpx.tensix.completion_reports is 0.
        if (hpx::get_config_entry("hpx.tensix.completion_reports", "1") != "0")
        {
            completion_slot const slot = memory_->completion_reports();
            if (slot.word != nullptr)
            {
                std::uint32_t const target[] = {
                    slot.target.position, slot.target.low, slot.target.high};
                memory_->write(mailbox_address + offsetof(mailbox, report),
                    target, std::size(target));
                report_ = slot.word;
            }
        }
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

    // The value of mailbox::completed, from the core's last report if it
    // reports, which is faster to read
    std::uint32_t tensix_core::read_completed()
    {
        if (report_ == nullptr)
            return read_word(offsetof(mailbox, completed));

        std::uint32_t const value = *report_;
        hpx::atomic_thread_fence(std::memory_order_seq_cst);    // then results
        return value;
    }

    // A word of the mailbox
    std::uint32_t tensix_core::read_word(std::size_t const offset)
    {
        std::uint32_t value;
        memory_->read(
            static_cast<std::uint32_t>(mailbox_address + offset), &value, 1);
        return value;
    }

    // Called with mtx_ held, before the commands can end
    void tensix_core::expect(std::size_t const commands)
    {
        detail::core_registry::get().open.fetch_add(
            commands, std::memory_order_relaxed);
        if (active_.empty())
            progress_ = true;    // the timeout starts now
    }

    void tensix_core::submit(invocation&& i)
    {
        std::exception_ptr error;
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            error = error_;
            if (!error)
            {
                expect(1);
                waiting_.push_back(HPX_MOVE(i));
                send();
            }
        }
        if (error)
            i.callback(error, nullptr);
    }

    void tensix_core::submit(std::vector<invocation>&& v)
    {
        std::exception_ptr error;
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            error = error_;
            if (!error)
            {
                expect(v.size());
                std::move(v.begin(), v.end(), std::back_inserter(waiting_));
                send();
            }
        }
        if (error)
        {
            for (auto& i : v)
                i.callback(error, nullptr);
        }
    }

    // Move commands to the ring while there is room. Called with mtx_ held.
    void tensix_core::send()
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
            memory_->write(command_address(submitted_++), words,
                detail::has_halo_update(c.operation) ? n + 2 : n);

            active_.push_back({HPX_MOVE(waiting_.front().callback),
                waiting_.front().results});
            waiting_.pop_front();
        }

        // the counter after the commands
        if (sent)
        {
            memory_->write(
                mailbox_address + offsetof(mailbox, submitted), &submitted_, 1);
        }
    }

    // Collect the commands that have ended.
    void tensix_core::poll(finished_list& done)
    {
        std::unique_lock<hpx::spinlock> l(mtx_, std::try_to_lock);
        if (!l.owns_lock() || active_.empty())
            return;

        std::uint32_t const completed = read_completed();
        std::uint32_t const count =
            detail::completed_since(completed, completed_);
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
    void tensix_core::fail_all(finished_list& done)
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
