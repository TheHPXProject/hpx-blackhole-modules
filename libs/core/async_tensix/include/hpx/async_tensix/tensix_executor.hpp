//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/tensix_executor.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/core_pool.hpp>
#include <hpx/async_tensix/datapar_backend.hpp>
#include <hpx/async_tensix/detail/kernel_lookup.hpp>
#include <hpx/async_tensix/get_targets.hpp>
#include <hpx/async_tensix/kernel/bind_kernel.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/async_tensix/tensix_core.hpp>
#include <hpx/modules/assertion.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/execution.hpp>
#include <hpx/modules/execution_base.hpp>
#include <hpx/modules/executors.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/modules/timing.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace hpx::tensix::experimental {

    namespace detail {

        HPX_CXX_CORE_EXPORT template <typename T>
        struct is_kernel : std::false_type
        {
        };

        HPX_CXX_CORE_EXPORT template <typename Signature>
        struct is_kernel<kernel<Signature>> : std::true_type
        {
        };

        // What an executor is asked to run: a kernel (see kernel), or a
        // kernel written as a function object (see call_kernel). The parallel
        // algorithms give it their own function objects, for which
        // algorithms.hpp has specializations.
        HPX_CXX_CORE_EXPORT template <typename F>
        struct kernel_of
        {
            static_assert(is_kernel<F>::value || is_call_kernel_v<F>,
                "tensix_executor can only run kernels for Tensix cores (see "
                "hpx::tensix::experimental::kernel and call_kernel), and the "
                "algorithms hpx::for_each and hpx::for_each_n, not other "
                "functions of the application");

            // A namespace with a kernel list has a program made of it, so a
            // function object that isn't in the list can't run: say so here
            // instead of when the program refuses it on the Tensix core.
            static_assert(is_kernel<F>::value || !has_kernel_list_v<F> ||
                    in_kernel_list_v<F, kernel_list_of_t<F>>,
                "this kernel isn't in the kernel list of its namespace (add "
                "it to HPX_TENSIX_KERNELS(...))");

            static constexpr auto call(
                F const& f, std::vector<target> const&) noexcept
            {
                if constexpr (is_kernel<F>::value)
                    return f;
                else
                    return call_kernel<F>{f};
            }
        };

        // \param targets  where the executor runs it. The kernel may refer to
        //                  them.
        HPX_CXX_CORE_EXPORT template <typename F>
        constexpr auto as_kernel(F const& f, std::vector<target> const& targets)
        {
            return kernel_of<F>::call(f, targets);
        }

        // The owner first, so that it is destroyed after the targets, which
        // refer to its cores
        HPX_CXX_CORE_EXPORT struct owned_targets
        {
            std::shared_ptr<void const> owner;
            std::vector<target> targets;
        };

        // Destroying a core waits for its program to stop, which polling finds
        // out. What runs at the end of a command runs while polling, so it
        // leaves that to an HPX thread.
        HPX_CXX_CORE_EXPORT inline void release(owned_targets const* p)
        {
            if (hpx::threads::get_self_ptr() == nullptr &&
                hpx::get_worker_thread_num() != std::size_t(-1))
            {
                hpx::parallel::execution::post(
                    hpx::execution::parallel_executor(), [p] { delete p; });
            }
            else
            {
                delete p;
            }
        }

        // Lets an HPX thread wait for commands. It lives on the stack of that
        // thread, as a wait that needs no future is cheaper.
        HPX_CXX_CORE_EXPORT class command_waiter
        {
        public:
            explicit command_waiter(std::size_t const commands)
              : agent_(hpx::execution_base::this_thread::agent())
              , open_(commands)
            {
            }

            // Called by the callback of each command, as the last thing that
            // uses anything on the stack of the waiting thread.
            void command_ended()
            {
                if (open_.fetch_sub(1, std::memory_order_acq_rel) != 1)
                    return;

                // If the thread isn't suspended, it can go on from here, and
                // this object is gone.
                auto agent = agent_;
                if (now_.exchange(progress::done, std::memory_order_acq_rel) ==
                    progress::suspended)
                {
                    agent.resume(hpx::threads::thread_priority::default_,
                        "tensix_executor::sync_execute");
                }
            }

            // Other HPX threads run in the meantime. Short kernels end while
            // this thread yields a few times. For others it is suspended until
            // the last command resumes it.
            void wait()
            {
                for (std::size_t i = 0; i != 32 && !done(); ++i)
                {
                    hpx::execution_base::this_thread::yield(
                        "tensix_executor::sync_execute");
                }
                progress expected = progress::running;
                if (now_.compare_exchange_strong(expected, progress::suspended,
                        std::memory_order_acq_rel, std::memory_order_acquire))
                {
                    agent_.suspend("tensix_executor::sync_execute");
                }
                HPX_ASSERT(done());
            }

        private:
            enum class progress
            {
                running,
                suspended,    // the thread waits to be resumed
                done
            };

            bool done() const noexcept
            {
                return now_.load(std::memory_order_acquire) == progress::done;
            }

            hpx::execution_base::agent_ref agent_;
            std::atomic<std::size_t> open_;
            std::atomic<progress> now_{progress::running};
        };

        // What each core costs a loop on the Tensix cores when nothing else
        // is configured (hpx.task_size_chunk_size.tensix.core_cost_ns): one
        // X280 thread starts the cores' kernels one after the other, about
        // 2.8 us each on the card (2026-12-22: a 1024-element copy took 7.7
        // us on 1 core, 28 us on 8 and 86 us on 30).
        HPX_CXX_CORE_EXPORT inline constexpr std::chrono::nanoseconds
            default_core_cost{2800};

        // What starting the cores costs when nothing else is configured
        // (hpx.task_size_chunk_size.tensix.start_cost_ns): none. On the
        // host's cores a loop shorter than the start cost runs on the calling
        // thread; tensix_executor always runs a loop on its cores, so the
        // cost of the first core is paid either way.
        HPX_CXX_CORE_EXPORT inline constexpr std::chrono::nanoseconds
            default_start_cost{0};

        // What running a loop on more than one core costs on the given number
        // of Tensix cores: the values configured with
        // hpx.task_size_chunk_size.tensix.<cores> and
        // hpx.task_size_chunk_size.tensix, as for HPX's executors. The module
        // registers the Tensix cores with HPX as a device
        // (register_executor_kind_defaults), so HPX's global values don't
        // apply to them: a value that isn't configured for them is the
        // default above, the minimal run time of a chunk the one compiled
        // into HPX.
        HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT
            hpx::execution::experimental::chunking_costs
            get_tensix_chunking_costs(std::size_t cores) noexcept;
    }    // namespace detail

    /// \brief Runs kernels on one or more Tensix cores.
    ///
    /// \code
    ///     tensix_executor exec(core);
    ///     hpx::future<float> f = hpx::async(exec, scale, address, 2.0f);
    /// \endcode
    ///
    /// Only kernels (see kernel) can run on a Tensix core, not functions of the
    /// application. The executor has targets, whose cores have to exist until
    /// all its kernels have ended: the application keeps them, or gives the
    /// executor an owner of them to keep. The kernels of a core run one after
    /// the other, in the order in which they were started.
    ///
    /// With this executor, the parallel algorithms hpx::for_each and
    /// hpx::for_each_n run function objects on the Tensix cores, see
    /// tensix_device. They give each core one chunk of the indices.
    HPX_CXX_CORE_EXPORT class tensix_executor
    {
    public:
        /// \cond NOINTERNAL
        using execution_category = hpx::execution::parallel_execution_tag;
        using executor_parameters_type =
            hpx::execution::experimental::default_parameters;
#if defined(HPX_TENSIX_HAVE_DATAPAR_BACKEND)
        // the vectorized chunks of HPX's algorithms run on the tiles
        using datapar_backend = tile_backend;
#endif
        /// \endcond

        /// For all targets that exist when the executor is used, see
        /// get_local_targets
        tensix_executor() = default;

        explicit tensix_executor(target const& t)
          : tensix_executor(std::vector<target>(1, t))
        {
        }
        explicit tensix_executor(tensix_core& core)
          : tensix_executor(target(core))
        {
        }

        /// \param targets  at least one
        explicit tensix_executor(std::vector<target> targets)
          : targets_(
                std::make_shared<std::vector<target> const>(HPX_MOVE(targets)))
        {
            HPX_ASSERT(!targets_->empty());
        }

        /// The same, and keeps \a owner as long as the executor or a copy of
        /// it exists: what owns the cores of the targets, for instance, so
        /// that they exist as long as the executor can use them.
        ///
        /// \param targets  at least one
        tensix_executor(
            std::vector<target> targets, std::shared_ptr<void const> owner)
        {
            std::shared_ptr<detail::owned_targets const> const o(
                new detail::owned_targets{HPX_MOVE(owner), HPX_MOVE(targets)},
                [](detail::owned_targets const* p) { detail::release(p); });

            // shares the ownership of o, and points to its targets
            targets_ =
                std::shared_ptr<std::vector<target> const>(o, &o->targets);
            HPX_ASSERT(!targets_->empty());
        }

        /// The cores that a core_pool has handed out: they go back to the pool
        /// when the executor and all its copies are gone.
        ///
        /// \param t  not empty
        explicit tensix_executor(leased_targets t)
          : tensix_executor(HPX_MOVE(t.targets), HPX_MOVE(t.owner))
        {
        }

        /// The targets on which kernels run, at least one. Throws if there is
        /// none.
        std::vector<target> targets() const
        {
            auto targets =
                targets_ ? *targets_ : detail::get_existing_targets();
            if (count_ != 0 && count_ < targets.size())
                targets.erase(
                    targets.begin() + static_cast<std::ptrdiff_t>(count_),
                    targets.end());
            return targets;
        }

        /// \cond NOINTERNAL
        // f(targets()), mostly without a copy of them
        template <typename F>
        decltype(auto) with_targets(F&& f) const
        {
            if (targets_ && (count_ == 0 || count_ >= targets_->size()))
                return HPX_FORWARD(F, f)(*targets_);

            std::vector<target> const targets = this->targets();
            return HPX_FORWARD(F, f)(targets);
        }

        friend bool operator==(
            tensix_executor const& lhs, tensix_executor const& rhs) noexcept
        {
            return lhs.count_ == rhs.count_ &&
                (lhs.targets_ == rhs.targets_ ||
                    (lhs.targets_ && rhs.targets_ &&
                        *lhs.targets_ == *rhs.targets_));
        }
        friend bool operator!=(
            tensix_executor const& lhs, tensix_executor const& rhs) noexcept
        {
            return !(lhs == rhs);
        }
        tensix_executor const& context() const noexcept
        {
            return *this;
        }

        // The parallel algorithms ask for the number of cores, which parameters
        // objects like num_cores can reduce, ...
        template <typename Parameters>
            requires(hpx::executor_parameters<Parameters>)
        [[nodiscard]] std::size_t query(
            hpx::execution::experimental::processing_units_count_t,
            Parameters&& params,
            hpx::chrono::steady_duration const& duration =
                hpx::chrono::null_duration,
            std::size_t const tasks = 0) const
        {
            if constexpr (requires {
                              params.processing_units_count(
                                  *this, duration, tasks);
                          })
            {
                return params.processing_units_count(*this, duration, tasks);
            }
            else
            {
                return targets().size();
            }
        }

        // ... with what more cores cost on these (see
        // get_tensix_chunking_costs), ...
        [[nodiscard]] hpx::execution::experimental::chunking_costs query(
            hpx::execution::experimental::get_chunking_costs_t) const noexcept
        {
            return detail::get_tensix_chunking_costs(number_of_cores());
        }

        // ... then for an executor with this number of cores, ...
        [[nodiscard]] tensix_executor query(
            hpx::execution::experimental::with_processing_units_count_t,
            std::size_t const count) const
        {
            tensix_executor exec(*this);
            exec.count_ = count;
            return exec;
        }

        // ... and run one chunk on each. block_allocator has the same chunks.
        template <typename Parameters>
        static constexpr std::size_t maximal_number_of_chunks(
            Parameters&&, std::size_t const cores, std::size_t const) noexcept
        {
            return cores;
        }
        template <typename Parameters>
        static constexpr std::size_t get_chunk_size(Parameters&&,
            hpx::chrono::steady_duration const&, std::size_t const cores,
            std::size_t const count) noexcept
        {
            return (count + cores - 1) / cores;
        }
        /// \endcond

        /// Run a kernel on the first core, without a future. Errors are lost.
        template <typename Kernel, typename... Ts>
        void post(Kernel const& k, Ts&&... ts) const
        {
            // a lambda of a kernel list, see async_execute
            if constexpr (is_listed_call_v<Kernel, Ts...>)
                post_kernel(bind_kernel(k, HPX_FORWARD(Ts, ts)...));
            else
                post_kernel(k, HPX_FORWARD(Ts, ts)...);
        }

        /// Run a kernel on the first core.
        ///
        /// For a lambda in the kernel list of its namespace (an entry
        /// call<f, Args...> of HPX_TENSIX_KERNELS), the arguments are those
        /// of the lambda: hpx::async(exec, app::twice, 5u).
        ///
        /// \returns a future for the result of the kernel
        template <typename Kernel, typename... Ts>
        auto async_execute(Kernel const& k, Ts&&... ts) const
        {
            if constexpr (is_listed_call_v<Kernel, Ts...>)
                return async_kernel(bind_kernel(k, HPX_FORWARD(Ts, ts)...));
            else
                return async_kernel(k, HPX_FORWARD(Ts, ts)...);
        }

        /// Run a kernel on the first core, and wait for it. Other HPX threads
        /// run in the meantime. Cheaper than async_execute(...).get(), as it
        /// needs no future. Lambdas as for async_execute.
        ///
        /// \returns the result of the kernel
        template <typename Kernel, typename... Ts>
        auto sync_execute(Kernel const& k, Ts&&... ts) const
        {
            if constexpr (is_listed_call_v<Kernel, Ts...>)
                return sync_kernel(bind_kernel(k, HPX_FORWARD(Ts, ts)...));
            else
                return sync_kernel(k, HPX_FORWARD(Ts, ts)...);
        }

    private:
        template <typename Kernel, typename... Ts>
        void post_kernel(Kernel const& k, Ts&&... ts) const
        {
            with_targets([&](std::vector<target> const& targets) {
                auto const kernel = detail::as_kernel(k, targets);
                core_of(targets.front())
                    .submit({kernel.make_command(HPX_FORWARD(Ts, ts)...),
                        [](std::exception_ptr const&, std::uint32_t const*) {},
                        0});
            });
        }

        template <typename Kernel, typename... Ts>
        auto async_kernel(Kernel const& k, Ts&&... ts) const
        {
            using kernel_type = std::decay_t<decltype(detail::as_kernel(
                k, std::declval<std::vector<target> const&>()))>;
            using result_type = typename kernel_type::result_type;

            return hpx::detail::try_catch_exception_ptr(
                [&]() {
                    return with_targets(
                        [&](std::vector<target> const& targets) {
                            kernel_type const kernel =
                                detail::as_kernel(k, targets);
                            hpx::future<result_type> f;
                            core_of(targets.front())
                                .submit(make_invocation(
                                    kernel, f, HPX_FORWARD(Ts, ts)...));
                            return f;
                        });
                },
                [](std::exception_ptr&& ep) {
                    return hpx::make_exceptional_future<result_type>(
                        HPX_MOVE(ep));
                });
        }

        template <typename Kernel, typename... Ts>
        auto sync_kernel(Kernel const& k, Ts&&... ts) const
        {
            return with_targets([&](std::vector<target> const& targets) {
                auto const kernel = detail::as_kernel(k, targets);
                using kernel_type = std::decay_t<decltype(kernel)>;
                command const c = kernel.make_command(HPX_FORWARD(Ts, ts)...);

                // on the stack: see command_waiter for when the callback may
                // use it
                kernel_end end;
                detail::command_waiter waiter(1);
                core_of(targets.front())
                    .submit({c, make_callback(end, waiter),
                        result_words<kernel_type>()});
                waiter.wait();

                return end.template get<kernel_type>();
            });
        }

    public:
        /// Run a kernel once for each element of \a shape, like
        /// bulk_async_execute, and wait for all of them. Needs no futures.
        ///
        /// \returns a vector with the results, or nothing for kernels that
        ///          return void
        template <typename Kernel, typename Shape, typename... Ts>
        auto bulk_sync_execute(
            Kernel const& k, Shape const& shape, Ts const&... ts) const
        {
            auto const targets = this->targets();
            auto const kernel = detail::as_kernel(k, targets);
            using kernel_type = std::decay_t<decltype(kernel)>;
            using result_type = typename kernel_type::result_type;

            // all commands before the first one starts, as this may throw
            std::vector<command> commands;
            for (auto const& element : shape)
                commands.push_back(kernel.make_command(element, ts...));

            std::vector<kernel_end> ends(commands.size());
            if (!commands.empty())
            {
                detail::command_waiter waiter(commands.size());
                for (std::size_t i = 0; i != commands.size(); ++i)
                {
                    core_of(targets[i % targets.size()])
                        .submit({commands[i], make_callback(ends[i], waiter),
                            result_words<kernel_type>()});
                }
                waiter.wait();
            }

            if constexpr (std::is_void_v<result_type>)
            {
                for (kernel_end& end : ends)
                    end.template get<kernel_type>();
            }
            else
            {
                std::vector<result_type> results;
                results.reserve(ends.size());
                for (kernel_end& end : ends)
                    results.push_back(end.template get<kernel_type>());
                return results;
            }
        }

        /// Run a kernel once for each element of \a shape, with the element as
        /// its first argument. Element i runs on core i modulo the number of
        /// cores, so kernels on different cores run concurrently. The
        /// invocations for a core are submitted together.
        ///
        /// \returns a vector with a future for the result of each invocation,
        ///          in the order of the elements
        template <typename Kernel, typename Shape, typename... Ts>
        auto bulk_async_execute(
            Kernel const& k, Shape const& shape, Ts const&... ts) const
        {
            auto const targets = this->targets();
            auto const kernel = detail::as_kernel(k, targets);
            std::vector<hpx::future<
                typename std::decay_t<decltype(kernel)>::result_type>>
                results;
            std::vector<std::vector<tensix_core::invocation>> work(
                targets.size());

            std::size_t i = 0;
            for (auto const& element : shape)
            {
                results.emplace_back();
                work[i++ % targets.size()].push_back(
                    make_invocation(kernel, results.back(), element, ts...));
            }

            for (std::size_t c = 0; c != targets.size(); ++c)
            {
                if (!work[c].empty())
                    core_of(targets[c]).submit(HPX_MOVE(work[c]));
            }
            return results;
        }

    private:
        static tensix_core& core_of(target const& t) noexcept
        {
            return t.native_handle().get_device();
        }

        // what the application has to read from the Tensix core
        template <typename Kernel>
        static constexpr std::size_t result_words() noexcept
        {
            using result_type = typename Kernel::result_type;
            if constexpr (std::is_void_v<result_type>)
                return 0;
            else
                return sizeof(result_type) / sizeof(std::uint32_t);
        }

        // how a kernel has ended
        struct kernel_end
        {
            std::exception_ptr error;
            std::uint32_t results[command::max_results] = {};

            template <typename Kernel>
            auto get()
            {
                if (error)
                    std::rethrow_exception(HPX_MOVE(error));
                return Kernel::get_result(results);
            }
        };

        static auto make_callback(
            kernel_end& end, detail::command_waiter& waiter)
        {
            return [&end, &waiter](
                       std::exception_ptr e, std::uint32_t const* words) {
                if (e)
                    end.error = HPX_MOVE(e);
                else
                    std::copy_n(words, command::max_results, end.results);
                waiter.command_ended();
            };
        }

        template <typename Kernel, typename R, typename... Ts>
        static tensix_core::invocation make_invocation(
            Kernel const& k, hpx::future<R>& f, Ts&&... ts)
        {
            hpx::promise<R> p;
            f = p.get_future();
            return {k.make_command(HPX_FORWARD(Ts, ts)...),
                [p = HPX_MOVE(p)](std::exception_ptr e,
                    [[maybe_unused]] std::uint32_t const* words) mutable {
                    if (e)
                    {
                        p.set_exception(HPX_MOVE(e));
                    }
                    else if constexpr (std::is_void_v<R>)
                    {
                        p.set_value();
                    }
                    else
                    {
                        p.set_value(Kernel::get_result(words));
                    }
                },
                result_words<Kernel>()};
        }

        // the number of cores of targets(), 0 if there are none or they
        // can't be listed
        std::size_t number_of_cores() const noexcept
        {
            std::size_t cores = 0;
            if (targets_)
            {
                cores = targets_->size();
            }
            else
            {
                try
                {
                    cores = detail::get_existing_targets().size();
                }
                catch (...)
                {
                    return 0;
                }
            }
            return count_ != 0 ? (std::min) (count_, cores) : cores;
        }

        std::shared_ptr<std::vector<target> const> targets_;
        std::size_t count_ = 0;    // use only so many, 0: all
    };

    /// \brief The executor for all Tensix cores that exist when it is used.
    ///
    /// With it, hpx::for_each and hpx::for_each_n run function objects on the
    /// cores, for the elements of a vector in their memory:
    /// \code
    ///     using hpx::execution::experimental::num_cores;
    ///     auto const policy =
    ///         hpx::execution::par.on(tensix_device).with(num_cores(4));
    ///
    ///     using allocator = block_allocator<float>;
    ///     hpx::compute::vector<float, allocator> v(n, allocator(policy));
    ///     hpx::for_each(policy, v.begin(), v.end(), scale{2.0f});
    /// \endcode
    /// or for indices (hpx::util::counting_iterator). Then the function object
    /// reaches its data through members of the type device_ptr, see
    /// target_ptr::device_ptr.
    ///
    /// Each core runs the function object for one chunk of the elements or
    /// indices. A vector whose allocator has the same policy is divided in the
    /// same way. On several cores, an algorithm has to run for all elements.
    ///
    /// The program on the Tensix cores has to contain the same function objects
    /// (see function_program and for_each_element), with block_ptr<T> instead of
    /// device_ptr<T>. They are found by the name of their type.
    HPX_CXX_CORE_EXPORT inline tensix_executor const tensix_device{};
}    // namespace hpx::tensix::experimental

namespace hpx::execution::experimental {

    /// \cond NOINTERNAL
    template <>
    struct is_one_way_executor<hpx::tensix::experimental::tensix_executor>
      : std::true_type
    {
    };

    template <>
    struct is_never_blocking_one_way_executor<
        hpx::tensix::experimental::tensix_executor> : std::true_type
    {
    };

    template <>
    struct is_two_way_executor<hpx::tensix::experimental::tensix_executor>
      : std::true_type
    {
    };

    template <>
    struct is_bulk_one_way_executor<hpx::tensix::experimental::tensix_executor>
      : std::true_type
    {
    };

    template <>
    struct is_bulk_two_way_executor<hpx::tensix::experimental::tensix_executor>
      : std::true_type
    {
    };
    /// \endcond
}    // namespace hpx::execution::experimental
