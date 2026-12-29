//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Reading and writing single words in the blocks that the peers of the
// Blackhole parcelport share, for the control areas. Only used by the sources
// of this module.

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/type_support.hpp>

#include <atomic>
#include <cstdint>

namespace hpx::parcelset::policies::blackhole {

    inline std::uint64_t get(std::uint64_t& value) noexcept
    {
        return hpx::atomic_ref<std::uint64_t>(value).load(
            std::memory_order_acquire);
    }

    // Everything written before arrives before this word: the fence also
    // empties the write-combining buffers of the host's windows.
    inline void put(std::uint64_t& to, std::uint64_t value) noexcept
    {
        hpx::atomic_thread_fence(std::memory_order_seq_cst);
        hpx::atomic_ref<std::uint64_t>(to).store(
            value, std::memory_order_relaxed);
    }

    // In place of the host's heartbeat in the block of a node: the host has
    // ended, and its block was given back (see host_keeper.hpp). Nothing may
    // be written into it anymore, not even a last heartbeat.
    inline constexpr std::uint64_t host_block_given_back = ~std::uint64_t(0);

    // The same, written by the card's driver, which can write 32 bits only:
    // into the upper half of the host's heartbeat, which is 0 otherwise. This
    // is what is left if the host's keeper was killed as well. The mark names
    // the run of the host (1 to 0xfff, see run_bits in node_memory.cpp), as the
    // driver may write it when the next host runs already.
    inline constexpr std::uint32_t closed_mark = 0x80000000;

    inline constexpr std::uint32_t closed_mark_of(
        std::uint64_t const run) noexcept
    {
        return closed_mark | static_cast<std::uint32_t>(run);
    }

    // Where the driver writes it in the block of a node: the upper half (both
    // sides are little-endian) of the heartbeat in the control area of the peer
    // with the given rank. watch_for_end compares this with the layout.
    inline constexpr std::uint64_t closed_mark_offset(
        std::uint64_t const rank) noexcept
    {
        return 64 * (rank + 1) + 5 * sizeof(std::uint64_t) +
            sizeof(std::uint32_t);
    }

    // What a heartbeat read says about the given run of the host. With the mark
    // of an earlier run, the lower half is still that of the host that runs,
    // which overwrites the mark with its next heartbeat.
    inline constexpr std::uint64_t without_closed_mark(
        std::uint64_t const beat, std::uint64_t const run) noexcept
    {
        auto const upper = static_cast<std::uint32_t>(beat >> 32);
        if ((upper & 0xfffff000) != closed_mark)
            return beat;
        return upper == closed_mark_of(run) ? host_block_given_back :
                                              beat & 0xffffffff;
    }
}    // namespace hpx::parcelset::policies::blackhole

#endif
