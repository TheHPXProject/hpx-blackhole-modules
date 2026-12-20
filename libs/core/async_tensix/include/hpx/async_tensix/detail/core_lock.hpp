//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Which process of a node uses a Tensix core. card_memory takes this lock
// before it touches the core. Its windows have locks of their own, but a
// window lock doesn't say which core the window reaches: two processes with
// different windows could otherwise use the same core.

#pragma once

#include <hpx/config.hpp>

#include <string>

namespace hpx::tensix::experimental::detail {

    // An exclusive flock() of the file <directory>/hpx-tensix-core-<x>-<y>,
    // held as long as this object exists.
    //
    // Linux releases the lock when the process ends, however it ends. So the
    // core of a process that was killed can be taken again at once, by a
    // process that then resets it (tensix_core's constructor does).
    //
    // The lock holds only on this Linux: each node of the card has its own
    // /run. The nodes have to use different cores in other ways.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT core_lock
    {
    public:
        // Throws hpx::error::lock_error if the core is in use, by another
        // process or by another core_lock of this one, and
        // hpx::error::kernel_error if the file can't be opened.
        //
        // x and y aren't checked here: card_memory checks them before.
        core_lock(
            unsigned x, unsigned y, std::string const& directory = "/run");

        core_lock(core_lock const&) = delete;
        core_lock& operator=(core_lock const&) = delete;

        // Releases the lock. The file stays: removing it could let two
        // processes lock two different files of the same name.
        ~core_lock();

    private:
        int fd_;
    };
}    // namespace hpx::tensix::experimental::detail
