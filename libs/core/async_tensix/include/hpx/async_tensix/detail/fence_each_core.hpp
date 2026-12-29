//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Waits for the stores that a program which has ended has left behind.

#pragma once

#include <hpx/config.hpp>

namespace hpx::tensix::experimental::detail {

    // Runs a fence on each core of this node, one after the other.
    //
    // Stores to device memory that a core has executed can still be under way
    // when their program has ended, and nobody waits for them if it was killed.
    // On an L2CPU, a fence appears to wait until the normal (not posted) writes
    // of its core are answered: with it, no flag overtook its data on the card.
    // RISC-V promises only an order. The core doesn't know which program its
    // writes came from, so this includes those of an earlier one, but not those
    // of the other cores. So once the old program has ended (its flock() is
    // free), its stores should have arrived when this returns.
    //
    // This blocks the calling thread for a moment, and leaves the cores it may
    // run on as they are. Returns the number of cores. Throws
    // hpx::error::kernel_error if a core can't be used (it is offline, or the
    // process is confined to others by a cpuset): stores may be under way then.
    // Throws std::system_error if it can't start a thread.
    HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT int fence_each_core();
}    // namespace hpx::tensix::experimental::detail
