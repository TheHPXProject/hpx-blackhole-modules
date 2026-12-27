//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// How fast HPX notices that a node has aborted, with the Blackhole parcelport
// on files (no card needed) and supervision set up as AccretiX does: the host
// (the hub) joins each node, each node watches the host only. A measurement,
// which prints when each part notices; it checks only that each does within
// its bound.
//
// This program is the host (peer 2). It launches two nodes as localities
// that connect to it (blackhole_abort_detection_worker), then:
//
//  1. starts calls that never return: from the host to node 1, and from node
//     0 to node 1, and waits until both have arrived;
//  2. kills node 1 (SIGKILL), and right after it makes a call from the host
//     to node 1 that would return at once;
//  3. watches, every 10 ms, until each has happened (times from the kill):
//      - the Blackhole parcelport of the host, and of node 0, doesn't reach
//        node 1 anymore (its heartbeat has stood still for peer_timeout);
//      - the host's supervision has fenced node 1 (await_terminal);
//      - the calls from the host to node 1 have completed (with an error);
//      - whether the call from node 0 to node 1 has completed meanwhile (it
//        doesn't: node 0's supervision doesn't watch node 1);
//  4. removes node 1 with hpx::force_disconnect, as AccretiX's hub does with
//     a locality that is lost, and watches the call from node 0 again;
//  5. node 0 leaves.
//
// The Blackhole parcelport's peer_timeout comes from the environment
// (HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT), the failure-detection timeout of
// supervision from --detect (milliseconds), which the nodes get as well.

#include <hpx/config.hpp>

#include "blackhole_abort_detection.hpp"

#include <hpx/include/process.hpp>
#include <hpx/modules/filesystem.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <signal.h>
#include <sys/types.h>

namespace process = hpx::components::process;
namespace fs = hpx::filesystem;

namespace {

    struct node
    {
        process::child worker;
        hpx::id_type locality;
    };

    // the host's number among the peers: it comes after the two nodes
    constexpr std::size_t host = 2;

    fs::path worker_exe;
    std::string detect_setting;

    node launch(std::size_t const rank)
    {
        std::vector<std::string> args = come_and_go_worker_arguments(rank);
        args.push_back(detect_setting);
        node n;
        n.worker = process::launch_connecting_locality(
            fs::to_string(worker_exe), args);
        n.locality = n.worker.locality(hpx::launch::sync);
        HPX_TEST(n.locality);
        HPX_TEST_EQ(hpx::async(come_and_go_node_action(), n.locality).get(),
            static_cast<int>(rank));
        return n;
    }

    bool reaches(hpx::id_type const& locality, std::size_t const peer)
    {
        return hpx::async(come_and_go_reaches_action(), locality, peer).get();
    }

    template <typename F>
    bool wait_until(F&& f, std::chrono::seconds const within)
    {
        auto const deadline = std::chrono::steady_clock::now() + within;
        while (!f())
        {
            if (std::chrono::steady_clock::now() > deadline)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return true;
    }

    // a time taken, in seconds since the kill, or "-" if it hasn't happened
    struct moment
    {
        std::optional<std::int64_t> at;
        int error = 0;

        void set(std::int64_t const now, int const e = 0)
        {
            if (!at)
            {
                at = now;
                error = e;
            }
        }
    };

    std::string show(moment const& m, std::int64_t const killed)
    {
        if (!m.at)
            return "-";
        std::ostringstream s;
        s << std::fixed << std::setprecision(2)
          << static_cast<double>(*m.at - killed) / 1e9 << " s";
        if (m.error != 0)
            s << " (" << hpx::get_error_name(static_cast<hpx::error>(m.error))
              << ")";
        return s.str();
    }

    // the error of a call that has completed, 0 if it returned
    template <typename T>
    int error_of(hpx::future<T>& f)
    {
        try
        {
            f.get();
        }
        catch (hpx::exception const& e)
        {
            return static_cast<int>(e.get_error());
        }
        catch (...)
        {
            return -1;
        }
        return 0;
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    hpx::get_config().tolerate_node_faults(true);

    worker_exe = fs::path(hpx::util::find_prefix()) / "bin" /
        "blackhole_abort_detection_worker" HPX_EXECUTABLE_EXTENSION;
    if (vm.contains("launch"))
        worker_exe = vm["launch"].as<std::string>();
    int const detect = vm["detect"].as<int>();
    detect_setting = "--hpx:ini=hpx.supervision.failure_detection_timeout=" +
        std::to_string(detect);
    int const peer_timeout = std::stoi(
        hpx::get_config_entry("hpx.parcel.blackhole.peer_timeout", "30"));
    HPX_TEST_EQ(hpx::get_config_entry("hpx.parcel.blackhole.nodes", ""), "2");

    // the nodes get it on their command line, see launch
    hpx::supervision::set_failure_detection_timeout(
        std::chrono::milliseconds(detect));
    hpx::supervision::registry const registry =
        hpx::supervision::init(hpx::launch::sync);
    std::cout << "peer_timeout " << peer_timeout
              << " s, failure_detection_timeout " << detect << " ms"
              << std::endl;

    std::map<std::size_t, node> running;
    running[0] = launch(0);
    running[1] = launch(1);
    hpx::id_type const here = hpx::find_here();
    hpx::id_type const victim = running[1].locality;

    // the host joins the nodes once their supervision runs
    for (auto const& [rank, n] : running)
    {
        hpx::id_type const locality = n.locality;
        HPX_TEST(wait_until(
            [&] {
                return hpx::async(abort_detection_supervised_action(), locality)
                    .get();
            },
            std::chrono::seconds(30)));
    }
    auto const peers =
        hpx::supervision::discover_and_join(registry, std::chrono::seconds(30));
    auto const joined = std::ranges::find(
        peers, victim, &hpx::supervision::discovered_peer::locality);
    HPX_TEST(joined != peers.end());
    if (joined == peers.end())
        return hpx::finalize();
    hpx::future<hpx::supervision::lifecycle_state> fenced =
        hpx::supervision::await_terminal(
            victim, joined->join_epoch, std::chrono::hours(1));

    // When the host's supervision first suspects node 1 (losing_locality on
    // the state it mirrors for it), as an observer such as AccretiX's hub
    // learns it. Recorded by the observer, which runs on a thread of its
    // own: 0 until then. Relaxed: only the value itself is read.
    std::atomic<std::int64_t> suspected_at{0};
    hpx::id_type const observer = hpx::supervision::register_observer(
        victim, [&](hpx::supervision::lifecycle_event_notification const& n) {
            std::int64_t expected = 0;
            if (n.event == hpx::supervision::event::losing_locality)
            {
                suspected_at.compare_exchange_strong(
                    expected, abort_detection_now(), std::memory_order_relaxed);
            }
            return true;
        });

    // the nodes may become members of each other only a moment after the
    // second one has started (see late_greeting in node_memory.cpp)
    HPX_TEST(wait_until(
        [&] { return reaches(here, 1) && reaches(running[0].locality, 1); },
        std::chrono::seconds(10)));

    // 1. calls that never return, from the host and from node 0
    hpx::future<int> pending =
        hpx::async(abort_detection_wait_forever_action(), victim);
    hpx::async(
        abort_detection_start_pending_action(), running[0].locality, victim)
        .get();
    HPX_TEST(wait_until(
        [&] {
            return hpx::async(abort_detection_waiting_action(), victim).get() ==
                2;
        },
        std::chrono::seconds(10)));

    // 2. kill node 1, then call it
    auto const pid =
        static_cast<pid_t>(hpx::async(come_and_go_pid_action(), victim).get());
    HPX_TEST_EQ(::kill(pid, SIGKILL), 0);
    std::int64_t const killed = abort_detection_now();
    hpx::future<int> late = hpx::async(come_and_go_node_action(), victim);

    // 3. watch
    moment host_lost, node0_lost, suspicion, fence, host_call, late_call,
        node0_call;
    auto const watch = [&] {
        // each time is taken after the look at what it is for: the calls to
        // the nodes in here may take a while
        if (std::int64_t const at =
                suspected_at.load(std::memory_order_relaxed))
        {
            suspicion.set(at);
        }
        if (!host_lost.at && !reaches(here, 1))
            host_lost.set(abort_detection_now());
        if (!node0_lost.at && !reaches(running[0].locality, 1))
            node0_lost.set(abort_detection_now());
        if (!fence.at && fenced.is_ready())
            fence.set(abort_detection_now());
        if (!host_call.at && pending.is_ready())
            host_call.set(abort_detection_now(), error_of(pending));
        if (!late_call.at && late.is_ready())
            late_call.set(abort_detection_now(), error_of(late));
        if (!node0_call.at)
        {
            auto const r = hpx::async(
                abort_detection_pending_result_action(), running[0].locality)
                               .get();
            if (r[0] != 0)
                node0_call.set(r[0], static_cast<int>(r[1]));
        }
        // Node 0's call isn't waited for: its supervision doesn't watch node
        // 1, so nothing completes the call before step 4.
        return host_lost.at && node0_lost.at && fence.at && host_call.at &&
            late_call.at;
    };
    // the bound: the later of the two detections, with room to spare
    auto const bound = std::chrono::seconds(
        (std::max) (peer_timeout, 3 * detect / 1000 + 1) + 30);
    wait_until(watch, bound);

    // 4. remove node 1, as AccretiX's hub does, and look at node 0's call
    // once more
    std::int64_t const removing = abort_detection_now();
    bool const removed = hpx::force_disconnect(victim) == 0;
    std::int64_t const removed_at = abort_detection_now();
    moment node0_call_after = node0_call;
    wait_until(
        [&] {
            auto const r = hpx::async(
                abort_detection_pending_result_action(), running[0].locality)
                               .get();
            if (r[0] != 0)
                node0_call_after.set(r[0], static_cast<int>(r[1]));
            return node0_call_after.at.has_value();
        },
        std::chrono::seconds(10));

    std::cout << "after the kill:\n"
              << "  Blackhole parcelport of the host doesn't reach node 1: "
              << show(host_lost, killed) << "\n"
              << "  Blackhole parcelport of node 0 doesn't reach node 1:   "
              << show(node0_lost, killed) << "\n"
              << "  the host's supervision suspects node 1:                "
              << show(suspicion, killed) << "\n"
              << "  the host's supervision has fenced node 1:              "
              << show(fence, killed) << "\n"
              << "  call host -> node 1 sent before, completed:            "
              << show(host_call, killed) << "\n"
              << "  call host -> node 1 sent after, completed:             "
              << show(late_call, killed) << "\n"
              << "  call node 0 -> node 1 sent before, completed:          "
              << show(node0_call, killed) << "\n"
              << "  hpx::force_disconnect(node 1) from "
              << show(moment{removing}, killed) << " to "
              << show(moment{removed_at}, killed)
              << (removed ? "" : " (failed)") << "\n"
              << "  call node 0 -> node 1, completed after it:             "
              << show(node0_call_after, killed) << std::endl;

    HPX_TEST(host_lost.at && node0_lost.at);
    HPX_TEST(fence.at && host_call.at && late_call.at);
    hpx::supervision::unregister_observer(observer);

    running.erase(1);
    hpx::post<come_and_go_leave_action>(running[0].locality);
    HPX_TEST_EQ(running[0].worker.wait_for_exit(hpx::launch::sync), 0);

    hpx::supervision::finalize();
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::init_params params;
    hpx::program_options::options_description desc;
    come_and_go_configure(argc, argv, params, desc);
    // clang-format off
    desc.add_options()
        ("detect", hpx::program_options::value<int>()->default_value(2000),
         "the failure-detection timeout of supervision, in milliseconds");
    // clang-format on
    params.desc_cmdline = desc;
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
