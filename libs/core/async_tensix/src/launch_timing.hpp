//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// MEASUREMENT ONLY, not for merging: where the time of a bulk call goes on
// the X280, starting the cores (tensix_core::submit) and collecting their
// completions (tensix_core::poll). Printed to stderr at exit if the
// environment variable HPX_TENSIX_TIMING is set.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace hpx::tensix::experimental::detail {

    struct launch_timing
    {
        struct stat
        {
            std::atomic<std::uint64_t> sum{0}, count{0}, max{0};

            void add(std::uint64_t const ns) noexcept
            {
                sum.fetch_add(ns, std::memory_order_relaxed);
                count.fetch_add(1, std::memory_order_relaxed);
                std::uint64_t m = max.load(std::memory_order_relaxed);
                while (m < ns &&
                    !max.compare_exchange_weak(m, ns, std::memory_order_relaxed))
                {
                }
            }

            void print(char const* name) const
            {
                std::uint64_t const n = count.load();
                std::fprintf(stderr,
                    "tensix timing: %-28s count %10llu  mean %10.3f us  max "
                    "%10.3f us  total %12.3f ms\n",
                    name, static_cast<unsigned long long>(n),
                    n != 0 ? double(sum.load()) / double(n) / 1e3 : 0.0,
                    double(max.load()) / 1e3, double(sum.load()) / 1e6);
            }
        };

        // one call of tensix_core::submit, the locks included
        stat submit;
        // the commands of one call of submit
        stat submit_commands;
        // waiting for the locks of all cores (batch submit only)
        stat lock_wait;
        // a command from being written to the ring until it is collected
        stat latency;
        // one call of tensix_core::poll that read the counter
        stat poll_read;
        // counters read without a completion, and polls that found the core
        // locked
        std::atomic<std::uint64_t> empty_reads{0}, core_busy{0};

        bool const enabled = std::getenv("HPX_TENSIX_TIMING") != nullptr;

        ~launch_timing()
        {
            if (!enabled)
                return;
            submit.print("submit");
            submit_commands.print("submit: commands (x1000)");
            lock_wait.print("submit: lock wait");
            latency.print("command written->collected");
            poll_read.print("poll that read the counter");
            std::fprintf(stderr,
                "tensix timing: empty reads %llu, polls of a locked core "
                "%llu\n",
                static_cast<unsigned long long>(empty_reads.load()),
                static_cast<unsigned long long>(core_busy.load()));
        }

        static launch_timing& get() noexcept
        {
            static launch_timing t;
            return t;
        }

        static std::uint64_t now() noexcept
        {
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
        }

        // adds the time from construction to destruction to s
        struct scope
        {
            stat& s;
            std::uint64_t const start = now();
            ~scope()
            {
                s.add(now() - start);
            }
        };
    };
}    // namespace hpx::tensix::experimental::detail
