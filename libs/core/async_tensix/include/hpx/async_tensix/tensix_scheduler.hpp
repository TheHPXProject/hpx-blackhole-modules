//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/tensix_scheduler.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/range_command.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/async_tensix/tensix_core.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/execution.hpp>
#include <hpx/modules/execution_base.hpp>
#include <hpx/modules/executors.hpp>
#include <hpx/modules/functional.hpp>
#include <hpx/modules/timing.hpp>

#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <algorithm>
#include <atomic>
#include <exception>
#include <iterator>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace hpx::tensix::experimental {

    HPX_CXX_CORE_EXPORT class tensix_scheduler;

    namespace detail {

        // A kernel with a number and its arguments, see bind_kernel
        HPX_CXX_CORE_EXPORT template <typename Kernel>
        struct bound_kernel
        {
            using result_type = typename Kernel::result_type;

            // only its type is used: the application can't run the kernel
            result_type operator()() const;

            constexpr command const& make_command() const noexcept
            {
                return cmd;
            }
            static constexpr result_type get_result(std::uint32_t const* words)
            {
                return Kernel::get_result(words);
            }

            command cmd;
        };

        template <typename Kernel>
        struct kernel_of<bound_kernel<Kernel>>
        {
            static constexpr auto call(bound_kernel<Kernel> const& k,
                std::vector<target> const&) noexcept
            {
                return k;
            }
        };

        // what hpx::execution::experimental::explicit_scheduler_executor makes
        // of a function and its arguments
        template <typename F, typename Is, typename... Ts>
        struct kernel_of<hpx::util::detail::deferred<F, Is, Ts...>>
        {
            static_assert(sizeof(F) == 0,
                "bind the arguments to the kernel: async_execute("
                "bind_kernel(f, args...)) instead of async_execute(f, "
                "args...)");
        };

        // how many words the application has to read for the result of a kernel
        HPX_CXX_CORE_EXPORT template <typename R>
        inline constexpr std::size_t sender_result_words =
            sizeof(R) / sizeof(std::uint32_t);

        template <>
        inline constexpr std::size_t sender_result_words<void> = 0;

        // what a sender completes with for a value of type R
        HPX_CXX_CORE_EXPORT template <typename R>
        struct sender_completions
        {
            using type = hpx::execution::experimental::completion_signatures<
                hpx::execution::experimental::set_value_t(R),
                hpx::execution::experimental::set_error_t(std::exception_ptr)>;
        };

        template <>
        struct sender_completions<void>
        {
            using type = hpx::execution::experimental::completion_signatures<
                hpx::execution::experimental::set_value_t(),
                hpx::execution::experimental::set_error_t(std::exception_ptr)>;
        };

        ///////////////////////////////////////////////////////////////////////
        // One kernel. The command refers to this object, which lives until the
        // receiver is called.
        HPX_CXX_CORE_EXPORT template <typename Kernel, typename Receiver>
        class kernel_operation
        {
            using result_type = typename Kernel::result_type;

        public:
            template <typename Receiver_>
            kernel_operation(tensix_executor exec, target const& on,
                command const& cmd, Receiver_&& receiver)
              : exec_(HPX_MOVE(exec))
              , core_(on.native_handle().get_device())
              , cmd_(cmd)
              , receiver_(HPX_FORWARD(Receiver_, receiver))
            {
            }

            kernel_operation(kernel_operation const&) = delete;
            kernel_operation(kernel_operation&&) = delete;
            kernel_operation& operator=(kernel_operation const&) = delete;
            kernel_operation& operator=(kernel_operation&&) = delete;
            ~kernel_operation() = default;

            void start() & noexcept
            {
                hpx::detail::try_catch_exception_ptr(
                    [&] {
                        // this object may be gone when submit returns
                        core_.submit({cmd_,
                            [this](std::exception_ptr e,
                                std::uint32_t const* words) {
                                ended(HPX_MOVE(e), words);
                            },
                            sender_result_words<result_type>});
                    },
                    [&](std::exception_ptr e) {
                        hpx::execution::experimental::set_error(
                            HPX_MOVE(receiver_), HPX_MOVE(e));
                    });
            }

        private:
            void ended(std::exception_ptr e,
                [[maybe_unused]] std::uint32_t const* words) noexcept
            {
                if (e)
                {
                    hpx::execution::experimental::set_error(
                        HPX_MOVE(receiver_), HPX_MOVE(e));
                }
                else if constexpr (std::is_void_v<result_type>)
                {
                    hpx::execution::experimental::set_value(
                        HPX_MOVE(receiver_));
                }
                else
                {
                    hpx::execution::experimental::set_value(
                        HPX_MOVE(receiver_), Kernel::get_result(words));
                }
            }

            tensix_executor exec_;    // keeps the owner of the core
            tensix_core& core_;
            command cmd_;
            HPX_NO_UNIQUE_ADDRESS Receiver receiver_;
        };

        HPX_CXX_CORE_EXPORT template <typename Kernel>
        struct kernel_sender
        {
            using sender_concept = hpx::execution::experimental::sender_t;
            using completion_signatures =
                typename sender_completions<typename Kernel::result_type>::type;

            template <typename Self, typename... Env>
            static consteval auto get_completion_signatures() noexcept
                -> completion_signatures
            {
                return {};
            }

            template <typename Receiver>
            auto connect(Receiver&& receiver) &&
            {
                return kernel_operation<Kernel, std::decay_t<Receiver>>(
                    HPX_MOVE(exec), on, cmd, HPX_FORWARD(Receiver, receiver));
            }

            template <typename Receiver>
            auto connect(Receiver&& receiver) const&
            {
                return kernel_operation<Kernel, std::decay_t<Receiver>>(
                    exec, on, cmd, HPX_FORWARD(Receiver, receiver));
            }

            tensix_executor exec;
            target on;
            command cmd;
        };

        ///////////////////////////////////////////////////////////////////////
        // One command for each core. The last one to end calls the receiver.
        HPX_CXX_CORE_EXPORT template <typename Receiver>
        class bulk_operation
        {
        public:
            template <typename Receiver_>
            bulk_operation(tensix_executor exec, std::vector<target> targets,
                std::vector<command> commands, Receiver_&& receiver)
              : exec_(HPX_MOVE(exec))
              , targets_(HPX_MOVE(targets))
              , commands_(HPX_MOVE(commands))
              , open_(commands_.size() + 1)
              , receiver_(HPX_FORWARD(Receiver_, receiver))
            {
            }

            bulk_operation(bulk_operation const&) = delete;
            bulk_operation(bulk_operation&&) = delete;
            bulk_operation& operator=(bulk_operation const&) = delete;
            bulk_operation& operator=(bulk_operation&&) = delete;
            ~bulk_operation() = default;

            void start() & noexcept
            {
                // one more than there are commands, for this function: it uses
                // this object until all of them are submitted
                std::size_t left = commands_.size() + 1;
                hpx::detail::try_catch_exception_ptr(
                    [&] {
                        for (std::size_t i = 0; i != commands_.size(); ++i)
                        {
                            targets_[i].native_handle().get_device().submit(
                                {commands_[i],
                                    [this](std::exception_ptr e,
                                        std::uint32_t const*) {
                                        if (e)
                                            failed(HPX_MOVE(e));
                                        ended(1);
                                    },
                                    0});
                            --left;
                        }
                    },
                    [&](std::exception_ptr e) { failed(HPX_MOVE(e)); });

                // with those that weren't submitted because of an error
                ended(left);
            }

        private:
            // the first error is the one that the receiver gets
            void failed(std::exception_ptr e) noexcept
            {
                if (!has_error_.exchange(true, std::memory_order_relaxed))
                    error_ = HPX_MOVE(e);
            }

            void ended(std::size_t const count) noexcept
            {
                if (open_.fetch_sub(count, std::memory_order_acq_rel) != count)
                    return;

                if (error_)
                {
                    hpx::execution::experimental::set_error(
                        HPX_MOVE(receiver_), HPX_MOVE(error_));
                }
                else
                {
                    hpx::execution::experimental::set_value(
                        HPX_MOVE(receiver_));
                }
            }

            tensix_executor exec_;    // keeps the owner of the cores
            std::vector<target> targets_;
            std::vector<command> commands_;
            std::exception_ptr error_;
            std::atomic<std::size_t> open_;
            std::atomic<bool> has_error_{false};
            HPX_NO_UNIQUE_ADDRESS Receiver receiver_;
        };

        HPX_CXX_CORE_EXPORT struct bulk_sender
        {
            using sender_concept = hpx::execution::experimental::sender_t;
            using completion_signatures = sender_completions<void>::type;

            template <typename Self, typename... Env>
            static consteval auto get_completion_signatures() noexcept
                -> completion_signatures
            {
                return {};
            }

            template <typename Receiver>
            auto connect(Receiver&& receiver) &&
            {
                return bulk_operation<std::decay_t<Receiver>>(HPX_MOVE(exec),
                    HPX_MOVE(targets), HPX_MOVE(commands),
                    HPX_FORWARD(Receiver, receiver));
            }

            template <typename Receiver>
            auto connect(Receiver&& receiver) const&
            {
                return bulk_operation<std::decay_t<Receiver>>(
                    exec, targets, commands, HPX_FORWARD(Receiver, receiver));
            }

            tensix_executor exec;
            std::vector<target> targets;
            std::vector<command> commands;
        };

        // f for the indices 0 to count, in the same blocks as the algorithms
        // and block_allocator
        HPX_CXX_CORE_EXPORT template <typename F>
        bulk_sender make_bulk_sender(
            tensix_executor const& exec, std::size_t const count, F const& f)
        {
            static_assert(!has_kernel_list_v<F> ||
                    in_kernel_list_v<algorithm<F>, kernel_list_of_t<F>>,
                "this function isn't in the kernel list of its namespace (add "
                "algorithm<...> to HPX_TENSIX_KERNELS(...))");

            auto targets = exec.targets();
            std::size_t const size =
                count / targets.size() + (count % targets.size() != 0 ? 1 : 0);

            std::vector<command> commands;
            commands.reserve(targets.size());
            for (std::size_t first = 0; first < count; first += size)
            {
                commands.push_back(make_range_command(
                    f, first, (std::min) (size, count - first), first));
            }
            return {exec, HPX_MOVE(targets), HPX_MOVE(commands)};
        }

        // Whether then runs a function in the application, after the kernels:
        // the one that makes the result of a parallel algorithm
        HPX_CXX_CORE_EXPORT template <typename F>
        inline constexpr bool makes_algorithm_result_v = false;

        // The commands for bulk with the indices 0 to count
        HPX_CXX_CORE_EXPORT template <typename F>
        struct bulk_sender_of
        {
            static bulk_sender call(tensix_executor const& exec,
                std::size_t const count, F const& f)
            {
                return make_bulk_sender(exec, count, f);
            }
        };

        // The chunks of a parallel algorithm, from HPX's
        // explicit_scheduler_executor: one for each core at most
        template <typename Shape, typename F>
        struct bulk_sender_of<
            hpx::execution::experimental::detail::shape_function<Shape, F>>
        {
            template <typename Function>
            static bulk_sender call(
                tensix_executor const& exec, std::size_t, Function const& f)
            {
                auto targets = exec.targets();
                std::vector<command> commands;
                auto const kernel = as_kernel(f.f, targets);
                std::transform(std::ranges::begin(f.shape),
                    std::ranges::end(f.shape), std::back_inserter(commands),
                    [&](auto const& chunk) {
                        return kernel.make_command(chunk);
                    });
                if (commands.size() > targets.size())
                {
                    HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                        "tensix_scheduler",
                        "a parallel algorithm can have one chunk for each "
                        "Tensix core at most");
                }
                return {exec, HPX_MOVE(targets), HPX_MOVE(commands)};
            }
        };

        ///////////////////////////////////////////////////////////////////////
        // The beginning of the work for a scheduler. It runs nothing itself.
        HPX_CXX_CORE_EXPORT struct schedule_sender
        {
            using sender_concept = hpx::execution::experimental::sender_t;
            using completion_signatures = sender_completions<void>::type;

            template <typename Self, typename... Env>
            static consteval auto get_completion_signatures() noexcept
                -> completion_signatures
            {
                return {};
            }

            // Alone it has nothing to run on a core, for instance when
            // continues_on goes to the cores before the next kernel is known:
            // it ends at once, where it was started.
            template <typename Receiver>
            auto connect(Receiver&& receiver) const
            {
                return hpx::execution::experimental::connect(
                    hpx::execution::experimental::just(),
                    HPX_FORWARD(Receiver, receiver));
            }

            struct env;
            inline env get_env() const noexcept;

            tensix_executor exec;
        };

        // What then and bulk mean on a tensix_scheduler
        HPX_CXX_CORE_EXPORT struct tensix_domain
          : hpx::execution::experimental::detail::sync_wait_domain
        {
            template <typename Sender, typename Env>
                requires(
                    hpx::execution::experimental::sender_invokes_algorithm_v<
                        Sender, hpx::execution::experimental::then_t>)
            auto transform_sender(hpx::execution::experimental::set_value_t,
                Sender&& sender, Env const&) const
            {
                auto&& [tag, f, child] = sender;
                if constexpr (makes_algorithm_result_v<
                                  std::decay_t<decltype(f)>>)
                {
                    return std::decay_t<Sender>(HPX_FORWARD(Sender, sender));
                }
                else if constexpr (is_first<decltype(child)>())
                {
                    return child.exec.with_targets([&](std::vector<
                                                       target> const& targets) {
                        auto const kernel = as_kernel(f, targets);
                        return kernel_sender<std::decay_t<decltype(kernel)>>{
                            child.exec, targets.front(), kernel.make_command()};
                    });
                }
                else
                {
                    return hpx::execution::experimental::just();
                }
            }

            template <typename Sender, typename Env>
                requires(
                    hpx::execution::experimental::sender_invokes_algorithm_v<
                        Sender, hpx::execution::experimental::bulk_unchunked_t>)
            auto transform_sender(hpx::execution::experimental::set_value_t,
                Sender&& sender, Env const&) const
            {
                auto&& [tag, data, child] = sender;
                if constexpr (is_first<decltype(child)>())
                {
                    auto&& [policy, count, f] = data;
                    return bulk_sender_of<std::decay_t<decltype(f)>>::call(
                        child.exec, static_cast<std::size_t>(count), f);
                }
                else
                {
                    return hpx::execution::experimental::just();
                }
            }

            // for a function of the application, which would get ranges
            template <typename Sender, typename Env>
                requires(
                    hpx::execution::experimental::sender_invokes_algorithm_v<
                        Sender, hpx::execution::experimental::bulk_chunked_t>)
            auto transform_sender(hpx::execution::experimental::set_value_t,
                Sender&&, Env const&) const
            {
                static_assert(sizeof(Sender) == 0,
                    "a tensix_scheduler calls a function with one index: use "
                    "bulk_unchunked instead of bulk_chunked");
                return hpx::execution::experimental::just();
            }

        private:
            template <typename Child>
            static consteval bool is_first() noexcept
            {
                constexpr bool first =
                    std::is_same_v<std::decay_t<Child>, schedule_sender>;
                static_assert(first,
                    "on a tensix_scheduler, then and bulk have to follow "
                    "schedule() directly: start the next kernel with "
                    "let_value, and run functions of the application after "
                    "continues_on(another scheduler)");
                return first;
            }
        };
    }    // namespace detail

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A scheduler whose work runs on Tensix cores.
    ///
    /// A kernel written as a function object (see call_kernel) runs on the
    /// first core with then, and its result is the value of the sender. With
    /// bulk or bulk_unchunked, a function object that is called with an index
    /// runs on all cores of the scheduler, each of which has one block of the
    /// indices, as for the parallel algorithms:
    /// \code
    ///     namespace ex = hpx::execution::experimental;
    ///     tensix_scheduler const sched(tensix_device);
    ///
    ///     auto s = ex::schedule(sched) | ex::then(scale{2.0f, 3.0f});
    ///     hpx::future<float> f = ex::make_future(std::move(s));
    /// \endcode
    /// The executor of HPX that returns senders uses it as well:
    /// \code
    ///     ex::explicit_scheduler_executor const exec(sched);
    ///     auto s = exec.async_execute(scale{2.0f, 3.0f});
    /// \endcode
    /// bind_kernel makes such a function object of a lambda in a kernel list,
    /// or of a kernel with a number, and the arguments.
    ///
    /// Nothing is allocated for a future, and no HPX thread waits for the
    /// kernel. What follows a kernel has to go to another scheduler with
    /// continues_on first. Only let_value, which starts the next kernel, and
    /// the functions that handle errors can follow directly. They run on the
    /// worker thread that has seen the end of the kernel, between two HPX
    /// threads, so they must be short and must not wait for anything.
    ///
    /// The cores have to exist until the kernels have ended, as for
    /// tensix_executor. A sender keeps the owner of the executor's cores.
    HPX_CXX_CORE_EXPORT class tensix_scheduler
    {
    public:
        /// \cond NOINTERNAL
        using execution_category = tensix_executor::execution_category;
        /// \endcond

        /// For all targets that exist when the scheduler is used
        tensix_scheduler() = default;

        /// For the targets of \a exec
        explicit tensix_scheduler(tensix_executor exec) noexcept
          : exec_(HPX_MOVE(exec))
        {
        }

        detail::schedule_sender schedule() const
        {
            return {exec_};
        }

        friend bool operator==(
            tensix_scheduler const& lhs, tensix_scheduler const& rhs) noexcept
        {
            return lhs.exec_ == rhs.exec_;
        }
        friend bool operator!=(
            tensix_scheduler const& lhs, tensix_scheduler const& rhs) noexcept
        {
            return !(lhs == rhs);
        }

        /// \cond NOINTERNAL
        static detail::tensix_domain query(
            hpx::execution::experimental::get_domain_t) noexcept
        {
            return {};
        }
        template <typename CPO>
        static detail::tensix_domain query(
            hpx::execution::experimental::get_completion_domain_t<CPO>) noexcept
        {
            return {};
        }
        tensix_scheduler query(
            hpx::execution::experimental::get_completion_scheduler_t<
                hpx::execution::experimental::set_value_t>) const noexcept
        {
            return *this;
        }
        static constexpr hpx::execution::experimental::
            forward_progress_guarantee
            query(hpx::execution::experimental::
                    get_forward_progress_guarantee_t) noexcept
        {
            return hpx::execution::experimental::forward_progress_guarantee::
                weakly_parallel;
        }

        // bulk of HPX asks the scheduler, and would run a loop in the
        // application otherwise
        template <typename Sender, typename Shape, typename F>
        auto query(hpx::execution::experimental::bulk_t, Sender&& sender,
            Shape const& shape, F&& f) const
        {
            static_assert(std::is_integral_v<Shape>,
                "bulk on a tensix_scheduler needs the number of indices");
            return hpx::execution::experimental::bulk_unchunked(
                HPX_FORWARD(Sender, sender), hpx::execution::experimental::par,
                shape, HPX_FORWARD(F, f));
        }

        template <typename Parameters>
            requires(hpx::executor_parameters<Parameters>)
        [[nodiscard]] std::size_t query(
            hpx::execution::experimental::processing_units_count_t tag,
            Parameters&& params,
            hpx::chrono::steady_duration const& duration =
                hpx::chrono::null_duration,
            std::size_t const tasks = 0) const
        {
            return exec_.query(
                tag, HPX_FORWARD(Parameters, params), duration, tasks);
        }
        [[nodiscard]] tensix_scheduler query(
            hpx::execution::experimental::with_processing_units_count_t tag,
            std::size_t const count) const
        {
            return tensix_scheduler(exec_.query(tag, count));
        }

        // the chunks of the parallel algorithms, as for tensix_executor
        template <typename Parameters>
        static constexpr std::size_t maximal_number_of_chunks(
            Parameters&& params, std::size_t const cores,
            std::size_t const count) noexcept
        {
            return tensix_executor::maximal_number_of_chunks(
                HPX_FORWARD(Parameters, params), cores, count);
        }
        template <typename Parameters>
        static constexpr std::size_t get_chunk_size(Parameters&& params,
            hpx::chrono::steady_duration const& duration,
            std::size_t const cores, std::size_t const count) noexcept
        {
            return tensix_executor::get_chunk_size(
                HPX_FORWARD(Parameters, params), duration, cores, count);
        }
        /// \endcond

    private:
        tensix_executor exec_;
    };

    namespace detail {

        struct schedule_sender::env
        {
            static tensix_domain query(
                hpx::execution::experimental::get_domain_t) noexcept
            {
                return {};
            }
            template <typename CPO>
            static tensix_domain query(
                hpx::execution::experimental::get_completion_domain_t<
                    CPO>) noexcept
            {
                return {};
            }
            tensix_scheduler query(
                hpx::execution::experimental::get_completion_scheduler_t<
                    hpx::execution::experimental::set_value_t>) const noexcept
            {
                return tensix_scheduler(sender.exec);
            }

            schedule_sender const& sender;
        };

        inline schedule_sender::env schedule_sender::get_env() const noexcept
        {
            return {*this};
        }
    }    // namespace detail

    /// The function object that runs a kernel with a number and these
    /// arguments, for tensix_scheduler and tensix_executor. It can't be called
    /// in the application.
    HPX_CXX_CORE_EXPORT template <typename R, typename... Args, typename... Ts>
    constexpr auto bind_kernel(kernel<R(Args...)> const& k, Ts&&... ts)
    {
        return detail::bound_kernel<kernel<R(Args...)>>{
            k.make_command(HPX_FORWARD(Ts, ts)...)};
    }
}    // namespace hpx::tensix::experimental
