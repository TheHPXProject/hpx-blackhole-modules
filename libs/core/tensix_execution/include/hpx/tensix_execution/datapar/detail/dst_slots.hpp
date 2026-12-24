//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The allocation of tile slots in Dst, shared by all backends.
//
// Dst holds 8 tiles of 32-bit values. With DstSync::SyncHalf the math thread
// fills one half (4 tiles) while the packer empties the other, so a loop step
// has 4 slots. A *dest section* opens when the first pack of a loop step is
// created and closes when the last one is destroyed: in a loop step that is
// the end of each iteration, when its packs go out of scope. Stores are
// deferred to the close of the section, and a slot that has a pending store
// isn't reused before that.

#pragma once

#include <cstdint>

namespace tensix::experimental::detail {

// The state of a core: on the host, where a thread stands in for each core
// (simulated_memory), one per thread
#if defined(TENSIX_SIMD_DEVICE)
#define TENSIX_SIMD_CORE_LOCAL
#else
#define TENSIX_SIMD_CORE_LOCAL thread_local
#endif

#if !defined(TENSIX_SIMD_DST_SLOTS)
#define TENSIX_SIMD_DST_SLOTS 4
#endif

    inline constexpr std::uint32_t dst_slots = TENSIX_SIMD_DST_SLOTS;
    inline constexpr std::uint32_t invalid_slot = 0xff;
    inline constexpr std::uint32_t max_pending = 2 * dst_slots;

    // count: the number of elements to store, 0 for the whole tile (see
    // add_store)
    struct pending_store
    {
        std::uint32_t slot;
        void* address;
        std::uint32_t count;
    };

    struct dst_slot_allocator
    {
        std::uint32_t free_mask = (1u << dst_slots) - 1;
        std::uint32_t stored_mask = 0;    // the slots with a pending store
        std::uint32_t live = 0;
        std::uint32_t num_pending = 0;
        std::uint32_t max_live = 0;    // statistics, for the tests
        std::uint32_t sections = 0;
        bool partial_pending = false;    // a store of part of a tile
        pending_store pending[max_pending] = {};
    };

    // constant-initialized: tt-llk builds with -ftt-no-dyninit
    inline constinit TENSIX_SIMD_CORE_LOCAL dst_slot_allocator allocator{};

    // returns the slot, and whether a section has to be opened
    inline std::uint32_t take_slot(bool& opens) noexcept
    {
        opens = allocator.live == 0 && allocator.num_pending == 0;
        if (allocator.free_mask == 0)
        {
            // out of slots: a spill to L1 would be needed (not implemented)
            __builtin_trap();
        }
        std::uint32_t const s =
            static_cast<std::uint32_t>(__builtin_ctz(allocator.free_mask));
        allocator.free_mask &= ~(1u << s);
        if (++allocator.live > allocator.max_live)
            allocator.max_live = allocator.live;
        return s;
    }

    // returns whether the section has to be closed
    inline bool give_slot(std::uint32_t s) noexcept
    {
        // a slot with a pending store stays taken until the packer has it
        allocator.free_mask |= (1u << s) & ~allocator.stored_mask;
        return --allocator.live == 0;
    }

    // A store of the first count elements of the slot (all of them for 0).
    // On the device the packer writes a whole tile, so a store of fewer goes
    // through a tile in L1 for that, of which there is one: at most one such
    // store in a section.
    inline void add_store(
        std::uint32_t s, void* p, std::uint32_t count = 0) noexcept
    {
        // a second store of the same slot in a section replaces nothing: both
        // are done
        if (allocator.num_pending == max_pending)
            __builtin_trap();
        if (count != 0 && allocator.partial_pending)
            __builtin_trap();
        allocator.pending[allocator.num_pending++] = pending_store{s, p, count};
        allocator.stored_mask |= 1u << s;
        allocator.partial_pending = allocator.partial_pending || count != 0;
    }

    inline void close_section() noexcept
    {
        allocator.free_mask = (1u << dst_slots) - 1;
        allocator.stored_mask = 0;
        allocator.num_pending = 0;
        allocator.partial_pending = false;
        ++allocator.sections;
    }
}    // namespace tensix::experimental::detail
