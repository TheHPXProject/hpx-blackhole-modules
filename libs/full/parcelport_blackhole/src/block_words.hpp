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
}    // namespace hpx::parcelset::policies::blackhole

#endif
