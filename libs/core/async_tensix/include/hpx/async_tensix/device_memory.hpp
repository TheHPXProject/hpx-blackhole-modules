//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/device_memory.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/device_ptr.hpp>
#include <hpx/async_tensix/kernel/program.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/modules/type_support.hpp>

#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#endif

#include <hpx/config/warnings_prefix.hpp>

namespace hpx::tensix::experimental {

    namespace detail {

        // Let the calling thread run on all CPUs.
        HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT void use_all_cpus() noexcept;

        // The memory of the threads that stand in for Tensix cores. A position
        // is used again after its removal.
        HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT std::uint32_t add_simulated_core(
            std::uint32_t* words);
        HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT void remove_simulated_core(
            std::uint32_t position) noexcept;
        HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT std::uint32_t* find_simulated_core(
            std::uint32_t position);
    }    // namespace detail

    ///////////////////////////////////////////////////////////////////////////
    /// \brief Where a Tensix core reports the end of its commands, see
    ///        completion_report.
    HPX_CXX_CORE_EXPORT struct completion_slot
    {
        /// for the program on the core
        completion_report target = {};

        /// where the reports appear in this process, nullptr without reports
        std::uint32_t const volatile* word = nullptr;
    };

    ///////////////////////////////////////////////////////////////////////////
    /// \brief The memory of a Tensix core, and a way to start its program.
    HPX_CXX_CORE_EXPORT struct HPX_CORE_EXPORT device_memory
    {
        device_memory() = default;
        device_memory(device_memory const&) = delete;
        device_memory(device_memory&&) = delete;
        device_memory& operator=(device_memory const&) = delete;
        device_memory& operator=(device_memory&&) = delete;
        virtual ~device_memory();

        /// Copy \a n words to the memory of the Tensix core. They are there
        /// before those of a later call.
        virtual void write(std::uint32_t address, std::uint32_t const* from,
            std::size_t n) = 0;

        /// Copy \a n words from the memory of the Tensix core, before those of
        /// a later call.
        virtual void read(
            std::uint32_t address, std::uint32_t* to, std::size_t n) = 0;

        /// Start the program. It then waits for commands.
        virtual void start() = 0;

        /// The end of the memory that belongs to the application, which begins
        /// at data_address: the programs for the compute processors are behind
        /// it, if there are any.
        virtual std::uint32_t data_end() const noexcept;

        /// Called after the program has executed stop_operation.
        virtual void stop() = 0;

        /// Where the other Tensix cores find this one, see halo_copies. Only
        /// those whose memory has the same type can reach it.
        virtual std::uint32_t position() const noexcept = 0;

        /// Where the core can report the end of its commands, for a word that
        /// is faster to read than the mailbox. The word is 0 until the first
        /// report. Called before start(); by default there are no reports.
        virtual completion_slot completion_reports();
    };

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A Tensix core of the Blackhole card this Linux runs on.
    ///
    /// For programs on the RISC-V CPUs (L2CPUs) of the card, not on its host.
    /// Needs access to /dev/mem, as it reaches the Tensix core through 2 MB
    /// windows of the L2CPU: 16, which all cores share for their registers,
    /// and one of 17 to 136 for the memory of each core. Nothing else on this
    /// node may use them.
    ///
    /// Only one card_memory of this node can use a Tensix core at a time,
    /// also across processes: the constructor throws hpx::error::lock_error if
    /// the core is in use. A core whose process has ended, however it ended,
    /// is free again. Other nodes of the card aren't checked; they have to use
    /// other cores.
    ///
    /// The constructor throws unless this is an L2CPU of a Blackhole card and
    /// the Tensix core exists and has a clock: an access to a core without one
    /// is never answered, and can block the node until the card is reset.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT card_memory final
      : public device_memory
    {
    public:
        /// \param x, y     the position of the core, in translated coordinates:
        ///                 1 to 7 or 10 to 14, and 2 to 11
        /// \param program  the file with the program, a plain memory image
        card_memory(unsigned x, unsigned y, std::string const& program);

        /// The same with the program itself, for instance one that came with
        /// a component from another locality
        card_memory(unsigned x, unsigned y, std::vector<std::uint32_t> program);
        ~card_memory() override;

        void write(std::uint32_t address, std::uint32_t const* from,
            std::size_t n) override;
        void read(
            std::uint32_t address, std::uint32_t* to, std::size_t n) override;
        void start() override;
        void stop() override;
        std::uint32_t data_end() const noexcept override;
        std::uint32_t position() const noexcept override;

        /// A word in the last 64 KB of the node's block of memory (see the
        /// Blackhole parcelport), which the core writes through the block's
        /// uncached alias. None unless the block is reserved for the nodes
        /// as the parcelport expects.
        completion_slot completion_reports() override;

    private:
        struct data;
        std::unique_ptr<data> data_;
    };

    /// \brief The node of the Blackhole card this program runs on: 0 to 3,
    ///        the L2CPUs in the order of the card's Linux (tt-bh-linux).
    ///
    /// A program on the card can tell from it which Tensix cores are its
    /// node's to use, without being told: the nodes of a card have to use
    /// different cores, as card_memory locks a core only on its own node.
    /// The node is read from the position of the L2CPU on the chip's network,
    /// which needs access to /dev/mem, as card_memory does.
    ///
    /// Throws unless this is an L2CPU of a Blackhole card.
    HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT unsigned card_node();

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A Tensix core of a Blackhole card that is simulated by ttsim,
    ///        Tenstorrent's simulator (https://github.com/tenstorrent/ttsim).
    ///
    /// Runs the same program as card_memory, without a card. Its results are
    /// those of the hardware, its times aren't. All cores of the process are on
    /// one simulated card, whose time only advances while the application reads
    /// from one of them.
    ///
    /// \note ttsim ends the process if the program does something that isn't
    ///       allowed, or that ttsim doesn't support.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT ttsim_memory final
      : public device_memory
    {
    public:
        /// \param library  the file libttsim_bh.so. The first one is used for
        ///                 all cores
        /// \param x, y     the position of the core, see card_memory
        /// \param program  the file with the program, a plain memory image
        ttsim_memory(std::string const& library, unsigned x, unsigned y,
            std::string const& program);

        /// The same with the program itself, see card_memory
        ttsim_memory(std::string const& library, unsigned x, unsigned y,
            std::vector<std::uint32_t> program);
        ~ttsim_memory() override;

        void write(std::uint32_t address, std::uint32_t const* from,
            std::size_t n) override;
        void read(
            std::uint32_t address, std::uint32_t* to, std::size_t n) override;
        void start() override;
        void stop() override;
        std::uint32_t data_end() const noexcept override;
        std::uint32_t position() const noexcept override;

    private:
        struct data;
        std::unique_ptr<data> data_;
    };

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A thread that stands in for a Tensix core, for tests without a
    ///        card.
    ///
    /// \tparam Handler see serve_commands
    HPX_CXX_CORE_EXPORT template <typename Handler>
    class simulated_memory final : public device_memory
    {
    public:
        explicit simulated_memory(Handler handler)
          : handler_(HPX_MOVE(handler))
          , words_(l1_size / sizeof(std::uint32_t))
          , position_(detail::add_simulated_core(words_.data()))
        {
        }

        ~simulated_memory() override
        {
            stop();
            detail::remove_simulated_core(position_);
        }

        void write(std::uint32_t const address, std::uint32_t const* from,
            std::size_t const n) override
        {
            std::copy_n(from, n, at(address));
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
        }

        void read(std::uint32_t const address, std::uint32_t* to,
            std::size_t const n) override
        {
            std::copy_n(at(address), n, to);
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
        }

        void start() override
        {
            thread_ = std::thread([this] {
                // not only on the CPU of the worker thread that started it
                detail::use_all_cpus();
                detail::simulated_l1 =
                    reinterpret_cast<unsigned char*>(words_.data());
                serve_commands(environment{words_.data()}, handler_);
            });
        }

        void stop() override
        {
            if (thread_.joinable())
                thread_.join();
        }

        std::uint32_t position() const noexcept override
        {
            return position_;
        }

        // The thread writes its reports to a word of this object, whose
        // address it gets in place of a target on the network.
        completion_slot completion_reports() override
        {
            report_ = 0;
            auto const address = reinterpret_cast<std::uintptr_t>(&report_);
            return {{1, static_cast<std::uint32_t>(address),
                        static_cast<std::uint32_t>(
                            static_cast<std::uint64_t>(address) >> 32)},
                &report_};
        }

    private:
        std::uint32_t volatile* at(std::uint32_t const address)
        {
            return words_.data() + address / sizeof(std::uint32_t);
        }

        struct environment
        {
            std::uint32_t* words;

            static void fence()
            {
                hpx::atomic_thread_fence(std::memory_order_seq_cst);
                std::this_thread::yield();
            }
            static std::uint32_t cycles()
            {
                return 0;
            }
            static std::uint32_t& origin()
            {
                return detail::simulated_origin;
            }
            template <typename T>
            T* pointer(std::uint32_t const address) const
            {
                return reinterpret_cast<T*>(
                    words + address / sizeof(std::uint32_t));
            }
            void copy_to_core(std::uint32_t const position,
                std::uint32_t const to, std::uint32_t const from,
                std::uint32_t const bytes) const
            {
                std::copy_n(words + from / sizeof(std::uint32_t),
                    bytes / sizeof(std::uint32_t),
                    detail::find_simulated_core(position) +
                        to / sizeof(std::uint32_t));
            }

            static void begin_reports() noexcept {}
            static void report(
                completion_report const& to, std::uint32_t const value) noexcept
            {
                *reinterpret_cast<std::uint32_t volatile*>(
                    static_cast<std::uintptr_t>(
                        static_cast<std::uint64_t>(to.high) << 32 | to.low)) =
                    value;
            }
            static void wait_for_report() noexcept {}
        };

        Handler handler_;
        std::vector<std::uint32_t> words_;
        std::uint32_t position_;
        std::uint32_t volatile report_ = 0;
        std::thread thread_;
    };
}    // namespace hpx::tensix::experimental

#include <hpx/config/warnings_suffix.hpp>
