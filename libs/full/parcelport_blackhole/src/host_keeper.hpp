//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Keeps the host's block after the host's process has ended, until no node
// writes into it anymore. Only used by node_memory.cpp.

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)

#include <chrono>
#include <cstdint>
#include <vector>

namespace hpx::parcelset::policies::blackhole::host_keeper {

    // The words of the control areas that the keeper uses for one node, all
    // of them as mapped by the host.
    struct watched_node
    {
        // in the block of the node
        std::uint64_t* ready;           // the node has reserved its block
        std::uint64_t ready_value;      // ... if it reads this
        std::uint64_t* host_address;    // where the host's block is
        std::uint64_t* host_heartbeat;

        // in the block of the host, 0 when the keeper starts
        std::uint64_t* heartbeat;
    };

    // The memory of the host's block belongs to the open device: the card's
    // driver frees it as soon as nobody has the device open or mapped anymore,
    // so also when the host crashes or is killed. The nodes don't notice, and
    // would go on writing (at least their heartbeats) into memory that the
    // kernel has given to somebody else by then.
    //
    // So this starts a second process, the keeper, which shares the mappings
    // of the host and does nothing while the host runs. Once the host has
    // ended, in whatever way, the keeper
    //
    //  1. tells the nodes, with a heartbeat of 0 in the name of the host;
    //  2. waits for each node to write a heartbeat of 0 into the host's
    //     block, which is the last it writes there. A node whose heartbeat
    //     has stood still for the given time is taken for dead;
    //  3. writes host_block_given_back for the nodes that come too late;
    //  4. ends, which gives the block back to the driver.
    //
    // It also keeps the lock of the host's device: the next host starts only
    // after that. And it keeps the given files (keep_open) open until it ends:
    // the card's driver tells the nodes once they are closed, for the case that
    // the keeper is killed as well (see watch_for_end in node_memory.cpp).
    //
    // Call this with all blocks mapped, and before any node can know where
    // the host's block is. Throws if the keeper can't be started.
    // The files must not be 0 to 2.
    void start(std::vector<watched_node> const& nodes,
        std::chrono::seconds silent_timeout, std::vector<int> const& keep_open);
}    // namespace hpx::parcelset::policies::blackhole::host_keeper

#endif
