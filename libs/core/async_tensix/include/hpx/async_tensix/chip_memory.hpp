//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file
/// The DeviceMemory of tt_metal_replay over the windows of an L2CPU (HPX built
/// with HPX_TENSIX_WITH_REPLAY). For programs that use tt_metal_replay
/// themselves, for instance because they read and write tensors in the card's
/// DRAM between the replays: they need its headers, and link with
/// TT::Metalium::Replay. That is why the header of all of the module doesn't
/// include this one. To only replay command lists, use
/// hpx/async_tensix/replay.hpp, which doesn't need tt-metal's headers.

#pragma once

#include <hpx/config.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

// tt_metal_replay of TheHPXProject/tt-metal (HPX_TENSIX_WITH_REPLAY)
#include <tt_metal/replay/device_memory.hpp>

#include <hpx/config/warnings_prefix.hpp>

namespace hpx::tensix::experimental {

    ///////////////////////////////////////////////////////////////////////////
    /// \brief The memory of the Blackhole chip this Linux runs on, as
    ///        tt_metal_replay reads and writes it to replay tt-metal's command
    ///        lists on the card.
    ///
    /// tt_metal_replay (TheHPXProject/tt-metal, tt_metal/replay) replays
    /// command lists that tt-metal saved on the host, through a command queue
    /// the host's tt-metal handed over (replay::load_handover). This is its
    /// access to the device: any tile of the chip, DRAM banks and the cores of
    /// the dispatcher included, in translated coordinates.
    ///
    /// For programs on the RISC-V CPUs (L2CPUs) of the card, not on its host.
    /// Needs access to /dev/mem, and reaches the tiles through the 2 MB windows
    /// \a first_window to \a first_window + \a num_windows - 1 of the L2CPU,
    /// each pointed at the 2 MB of a tile it was used for last. The kernel
    /// module bh_nodes reserves the windows 160 to 191 for this; card_memory
    /// uses 16 to 136.
    ///
    /// Only for the tiles a handover names: an access to a tile without a
    /// clock is never answered, and can block the node until the card is
    /// reset. Not for use by several threads at once. Call fence() before the
    /// HPX thread is suspended in any other way than by yield(): it may continue
    /// on another core, whose fences don't wait for the writes of this one.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT chip_memory final
      : public tt::tt_metal::replay::DeviceMemory
    {
    public:
        static constexpr unsigned default_first_window = 160;
        static constexpr unsigned default_num_windows = 32;

        /// Throws unless this is an L2CPU of a Blackhole card. Takes the
        /// windows only when they are used first. Taking one waits for the
        /// stores that an earlier program has left behind on any core of this
        /// node, and throws if it can't run on all of them.
        explicit chip_memory(unsigned first_window = default_first_window,
            unsigned num_windows = default_num_windows);
        ~chip_memory() override;

        chip_memory(chip_memory const&) = delete;
        chip_memory(chip_memory&&) = delete;
        chip_memory& operator=(chip_memory const&) = delete;
        chip_memory& operator=(chip_memory&&) = delete;

        /// \a address and \a size_B are multiples of 4. Writes of 64 bytes or
        /// more are only for memory: they use vector stores, and their words
        /// may arrive in any order. Write registers in calls of less than 64
        /// bytes. What has to arrive before something else needs a call of its
        /// own and fence() between the two.
        void write(std::uint32_t noc_x, std::uint32_t noc_y,
            std::uint64_t address, void const* src,
            std::size_t size_B) override;
        /// The same for reads: 64 bytes or more are read with vector loads, in
        /// any order.
        void read(std::uint32_t noc_x, std::uint32_t noc_y,
            std::uint64_t address, void* dst, std::size_t size_B) override;

        /// The writes before arrive before those after.
        void fence() override;

        /// Lets other HPX threads run while the replay waits for the device.
        void yield() override;

    private:
        struct data;
        std::unique_ptr<data> data_;
    };
}    // namespace hpx::tensix::experimental

#include <hpx/config/warnings_suffix.hpp>
