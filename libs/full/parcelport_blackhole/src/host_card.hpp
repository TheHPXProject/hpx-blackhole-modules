//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The host's side of the parcelport: how a process on the host reaches the
// memory of the card's nodes, and how the nodes reach its own. Only used by
// node_memory.cpp.

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hpx::parcelset::policies::blackhole::host_card {

    // Where the block of a node is: the position of its L2CPU on the network
    // of the chip, and the block's address there.
    struct node_block
    {
        std::uint32_t x;
        std::uint32_t y;
        std::uint64_t address;
    };

    // The blocks as the host reaches them, and the address of its own block
    // on the network of the chip, which the nodes need to write to it.
    struct mapped_blocks
    {
        std::vector<unsigned char*> blocks;
        std::uint64_t noc_address = 0;
    };

    // With the card's device open (fd, of the tenstorrent kernel driver,
    // /dev/tenstorrent/<n>), map the blocks: those of the nodes, of node_size
    // bytes each, through windows of the card, write-combined; the host's own
    // block, the last one, of host_size bytes, in memory that the driver
    // allocates for the card. The device has to stay open until the process
    // ends, as the windows and the memory belong to it. The host's keeper
    // holds it open for longer (see host_keeper.hpp).
    //
    // ordering is that of the windows: 0 relaxed, 1 strict, 2 posted.
    //
    // Opening the device makes the card's firmware set the clock of the
    // L2CPUs to 800 MHz; whoever starts the host's locality has to set it
    // again.
    mapped_blocks map(int fd, std::vector<node_block> const& nodes,
        std::size_t node_size, std::size_t host_size, int ordering);

    // Has the driver write value to an address on the network of the chip
    // (where.address, a multiple of 4) once nobody has the given open file of
    // the card's device anymore, however that comes about: also if its
    // processes crash or are killed. Each open file has room for one such
    // write, a second call replaces it, and enabled = false removes it.
    // Returns false if the driver refuses it, with the reason in errno.
    bool write_when_closed(int fd, node_block const& where, std::uint32_t value,
        bool enabled = true) noexcept;
}    // namespace hpx::parcelset::policies::blackhole::host_card

#endif
