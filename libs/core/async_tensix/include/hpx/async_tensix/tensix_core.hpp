//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/tensix_core.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/device_memory.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/modules/functional.hpp>
#include <hpx/modules/synchronization.hpp>

#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <chrono>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <vector>
#endif

#include <hpx/config/warnings_prefix.hpp>

namespace hpx::tensix::experimental {

    HPX_CXX_CORE_EXPORT class tensix_core;
    HPX_CXX_CORE_EXPORT struct target;

    namespace detail {

        struct core_registry;

        // Tells which parts of the memory of a core are in use.
        HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT core_memory
        {
        public:
            explicit core_memory(tensix_core& core) noexcept
              : core_(core)
            {
            }

            // reserves the same addresses on all of the targets
            static std::uint32_t allocate(
                std::vector<target> const& targets, std::size_t bytes);
            static void deallocate(std::vector<target> const& targets,
                std::uint32_t address) noexcept;

            tensix_core& core() const noexcept
            {
                return core_;
            }

        private:
            std::map<std::uint32_t, std::uint32_t> used_;    // begin and end
            tensix_core& core_;
        };
    }    // namespace detail

    /// \brief A Tensix core whose program runs commands.
    ///
    /// HPX's scheduler polls for the end of the commands: every worker thread
    /// of the first thread pool looks for them between two tasks, and all the
    /// time while it has none. It does so as long as a tensix_core exists.
    ///
    /// Create and destroy it on an HPX thread. The destructor waits for all
    /// commands and stops the program.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT tensix_core
    {
    public:
        /// Called when a command has ended, with its results or an error.
        using callback_type = hpx::move_only_function<void(
            std::exception_ptr, std::uint32_t const*)>;

        struct invocation
        {
            command cmd;
            callback_type callback;

            /// How many words of the result the callback needs. The others are
            /// 0. Each one takes time, as it is read from the Tensix core.
            std::size_t results = command::max_results;
        };

        /// Starts the program.
        ///
        /// \param timeout  All commands fail if the Tensix core hasn't finished
        ///                 any for (at least) this time.
        explicit tensix_core(std::unique_ptr<device_memory> memory,
            std::chrono::milliseconds timeout = std::chrono::seconds(30));

        tensix_core(tensix_core const&) = delete;
        tensix_core(tensix_core&&) = delete;
        tensix_core& operator=(tensix_core const&) = delete;
        tensix_core& operator=(tensix_core&&) = delete;
        ~tensix_core();

        /// Runs commands one after the other, in the order in which they were
        /// submitted. Doesn't wait, however many there are.
        void submit(invocation&& i);
        void submit(std::vector<invocation>&& v);

        /// Commands for one Tensix core, see submit(std::vector<batch>&&).
        struct batch
        {
            tensix_core* core;
            std::vector<invocation> invocations;
        };

        /// Submit commands to several Tensix cores at once, like submit for
        /// each of them, but cheaper: on the card, the commands of all of them
        /// arrive with one wait for the network instead of one for each core
        /// (see device_memory::order). A core may appear more than once.
        static void submit(std::vector<batch>&& batches);

        /// Copy words to or from the memory of the Tensix core.
        void write(
            std::uint32_t address, std::uint32_t const* from, std::size_t n);
        void read(std::uint32_t address, std::uint32_t* to, std::size_t n);

        /// The end of the memory for the application, see
        /// device_memory::data_end.
        std::uint32_t data_end() const noexcept;

        /// Where the other cores find this one, see halo_copies.
        std::uint32_t position() const noexcept;

        /// Whether the two cores can copy to each other.
        bool can_reach(tensix_core const& other) const noexcept;

        /// The time spent in kernels so far, in clock cycles. Wraps around.
        std::uint32_t cycles();

        /// For target. Memory from block_allocator must not be used in other
        /// ways at the same time.
        std::shared_ptr<detail::core_memory> const& memory() const noexcept
        {
            return used_;
        }

    private:
        friend struct detail::core_registry;

        struct finished
        {
            callback_type callback;
            std::exception_ptr error;
            std::uint32_t results[command::max_results];
        };

        struct running
        {
            callback_type callback;
            std::size_t results;
            std::uint64_t written = 0;    // MEASUREMENT ONLY
        };

        std::uint32_t read_word(std::size_t offset);
        void accept(std::vector<invocation>&& v);
        bool stage();
        void publish();
        void send();
        void poll(std::vector<finished>& done);
        void fail_all(std::vector<finished>& done);

        std::unique_ptr<device_memory> memory_;
        std::shared_ptr<detail::core_memory> used_;
        std::chrono::milliseconds const timeout_;

        hpx::spinlock mtx_;
        std::uint32_t submitted_ = 0;
        std::uint32_t completed_ = 0;
        std::deque<running> active_;        // in the ring
        std::deque<invocation> waiting_;    // for room in the ring
        std::exception_ptr error_;

        // for the timeout, see poll
        std::uint32_t idle_polls_ = 0;
        bool progress_ = true;
        std::chrono::steady_clock::time_point last_progress_;
    };
}    // namespace hpx::tensix::experimental

#include <hpx/config/warnings_suffix.hpp>
