//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the measurement blackhole_abort_detection and its worker share, in
// addition to blackhole_come_and_go.hpp: the actions the host calls on the
// nodes to find out when each part of HPX notices that a node has aborted.
// All localities run on one machine (the Blackhole parcelport on files), so
// the steady clock of each is the same clock (CLOCK_MONOTONIC on Linux), and
// the times taken on different localities can be compared.

#pragma once

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <hpx/modules/supervision.hpp>
#include <hpx/supervision_dispatch.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

// now, in nanoseconds of the steady clock, comparable between the localities
inline std::int64_t abort_detection_now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The calls that have arrived on this locality and wait (see
// abort_detection_wait_forever). Only a count, it orders nothing: relaxed.
inline std::atomic<std::int64_t> abort_detection_calls_waiting{0};

// A call that never returns: its reply is lost once the locality it runs on
// has aborted, so only HPX's handling of a lost locality completes it at the
// caller (with an error).
inline int abort_detection_wait_forever()
{
    abort_detection_calls_waiting.fetch_add(1, std::memory_order_relaxed);
    hpx::promise<void> never;
    never.get_future().wait();
    return 0;
}
HPX_PLAIN_ACTION(
    abort_detection_wait_forever, abort_detection_wait_forever_action)

inline std::int64_t abort_detection_waiting()
{
    return abort_detection_calls_waiting.load(std::memory_order_relaxed);
}
HPX_PLAIN_ACTION(abort_detection_waiting, abort_detection_waiting_action)

// Whether this locality's supervision runs (see the worker).
inline bool abort_detection_supervised()
{
    return hpx::supervision::is_initialized();
}
HPX_PLAIN_ACTION(abort_detection_supervised, abort_detection_supervised_action)

// A call from this locality to another one that never returns, and when it
// completed: the time (abort_detection_now) and the error, or 0 while it
// hasn't. Guarded by the mutex.
struct abort_detection_pending
{
    std::mutex mtx;
    hpx::future<void> done;
    std::int64_t completed = 0;
    int error = 0;
};

inline abort_detection_pending& abort_detection_get_pending()
{
    static abort_detection_pending pending;
    return pending;
}

// Starts a call from this locality to the given one that never returns.
inline void abort_detection_start_pending(hpx::id_type target)
{
    abort_detection_pending& p = abort_detection_get_pending();
    std::lock_guard<std::mutex> l(p.mtx);
    p.done = hpx::async(abort_detection_wait_forever_action(), target)
                 .then(hpx::launch::sync, [&p](hpx::future<int>&& f) {
                     int error = 0;
                     try
                     {
                         f.get();
                     }
                     catch (hpx::exception const& e)
                     {
                         error = static_cast<int>(e.get_error());
                     }
                     catch (...)
                     {
                         error = -1;
                     }
                     std::lock_guard<std::mutex> l(p.mtx);
                     p.completed = abort_detection_now();
                     p.error = error;
                 });
}
HPX_PLAIN_ACTION(
    abort_detection_start_pending, abort_detection_start_pending_action)

// When the call started by abort_detection_start_pending completed, and its
// error: (0, 0) while it hasn't.
inline std::vector<std::int64_t> abort_detection_pending_result()
{
    abort_detection_pending& p = abort_detection_get_pending();
    std::lock_guard<std::mutex> l(p.mtx);
    return {p.completed, static_cast<std::int64_t>(p.error)};
}
HPX_PLAIN_ACTION(
    abort_detection_pending_result, abort_detection_pending_result_action)
