//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file
/// Replaying tt-metal's command lists on a Blackhole card (HPX built with
/// HPX_TENSIX_WITH_REPLAY). tt-metal on the host opens the device, saves a
/// command list (CommandList::save()) and hands a command queue over
/// (replay::hand_over(), save_handover()); a program on an L2CPU of the card
/// replays the list through that queue with these classes, and gives the
/// queue back with the handover it ends with (replay::take_back() on the
/// host). Done by tt_metal_replay of TheHPXProject/tt-metal, whose headers
/// aren't needed here.

#pragma once

#include <hpx/config.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <hpx/config/warnings_prefix.hpp>

namespace hpx::tensix::experimental {

    ///////////////////////////////////////////////////////////////////////////
    /// \brief New values of a command list's parameters, by the names the
    ///        list was built with.
    HPX_CXX_CORE_EXPORT struct command_list_args
    {
        /// the words of a tensor parameter, as many as the list holds for it
        std::map<std::string, std::vector<std::uint32_t>> tensors;
        std::map<std::string, std::uint32_t> runtime_args;
        std::map<std::string, std::uint32_t> common_runtime_args;
    };

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A command queue of the card's chip, taken over from tt-metal on
    ///        the host.
    ///
    /// Reaches the chip through the 2 MB windows \a first_window to
    /// \a first_window + \a num_windows - 1 of the L2CPU this program runs on
    /// (160 to 191 are reserved for this by the kernel module bh_nodes);
    /// needs access to /dev/mem. Writes only to the DRAM banks and the cores
    /// of the dispatcher that the handover names. Not for use by several
    /// threads at once.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT replay_queue
    {
    public:
        /// \param handover  the file of save_handover() on the host
        explicit replay_queue(std::vector<std::byte> const& handover,
            unsigned first_window = 160, unsigned num_windows = 32);
        ~replay_queue();

        replay_queue(replay_queue const&) = delete;
        replay_queue(replay_queue&&) = delete;
        replay_queue& operator=(replay_queue const&) = delete;
        replay_queue& operator=(replay_queue&&) = delete;

        /// The handover with where the queue and the workers are now, for
        /// replay::take_back() on the host. The queue mustn't be used after
        /// the host has taken it back.
        std::vector<std::byte> handover() const;

        /// Waits until the Tensix cores have run all replays queued so far:
        /// their results are in the card's memory then. The dispatcher of the
        /// chip writes a number to a word next to the queue, which this reads
        /// again and again, letting other HPX threads run in between. Has no
        /// timeout. Throws if the host's tt-metal is too old to have handed
        /// over such a word.
        void wait();

    private:
        friend class replayed_command_list;

        struct data;
        std::unique_ptr<data> data_;
    };

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A command list saved by tt-metal, replayed through a
    ///        replay_queue.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT replayed_command_list
    {
    public:
        /// \param image  the file of CommandList::save(). Throws unless it was
        ///               saved for the queue's command queue and a device like
        ///               the queue's.
        replayed_command_list(
            replay_queue& queue, std::vector<std::byte> image);
        ~replayed_command_list();

        replayed_command_list(replayed_command_list const&) = delete;
        replayed_command_list(replayed_command_list&&) = delete;
        replayed_command_list& operator=(replayed_command_list const&) = delete;
        replayed_command_list& operator=(replayed_command_list&&) = delete;

        /// Writes the list's kernel binaries and commands into the DRAM
        /// banks, where tt-metal would have: once, before the first replay
        /// on this device.
        void write_to_device();

        /// Replays the list, after patching the parameters in \a args.
        /// Returns once the commands are in the queue, not when they have
        /// run: see replay_queue::wait(). Replays run in the order they were
        /// queued in, one after the other.
        void replay(command_list_args const& args = {});

        /// The command queue the list was saved for
        std::uint8_t cq_id() const;

    private:
        struct data;
        std::unique_ptr<data> data_;
    };
}    // namespace hpx::tensix::experimental

#include <hpx/config/warnings_suffix.hpp>
