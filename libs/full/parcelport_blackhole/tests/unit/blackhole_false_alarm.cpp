//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A node that the others take for dead, but that runs on: a false alarm, with
// the Blackhole parcelport on files (no card needed). A peer whose heartbeat
// stands still for hpx.parcel.blackhole.peer_timeout (2 s here) is taken for
// dead, and its peers drop it. If it runs on (it was stopped, e.g. in a
// debugger), it has to learn that it was dropped: the peers don't admit that
// run again, and don't give it credits back, so its sends through the
// Blackhole parcelport would stall. Once it has learned it, the parcel handler
// sends its parcels through TCP, as those of the others to it.
//
// This program is the host (peer 2). It launches the nodes as localities that
// connect to it (the worker of blackhole_come_and_go):
//
//  1. nodes 0 and 1 join;
//  2. node 1 is stopped (SIGSTOP) until the host and node 0 have dropped it;
//  3. node 1 goes on (SIGCONT), and learns that the host and node 0 have
//     dropped it: it doesn't exchange messages with them through the
//     Blackhole parcelport anymore;
//  4. the calls between node 1 and the others go through TCP, both ways, and
//     none stalls;
//  5. both nodes leave in order.

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <hpx/include/process.hpp>
#include <hpx/modules/filesystem.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>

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

    // Launches a worker, which becomes the given node: it is the first one
    // that is free, or the test tells it so.
    node launch(std::size_t const rank)
    {
        node n;
        n.worker = process::launch_connecting_locality(
            fs::to_string(worker_exe), come_and_go_worker_arguments(rank));
        n.locality = n.worker.locality(hpx::launch::sync);
        HPX_TEST(n.locality);
        HPX_TEST_EQ(hpx::async(come_and_go_node_action(), n.locality).get(),
            static_cast<int>(rank));
        return n;
    }

    // Whether the given locality's Blackhole parcelport exchanges messages
    // with the given peer.
    bool reaches(hpx::id_type const& locality, std::size_t const peer)
    {
        return hpx::async(come_and_go_reaches_action(), locality, peer).get();
    }

    // Waits until the given locality reaches the given peer: true if it does
    // within 10 seconds. Two nodes may become members of each other only a
    // moment after the second one has started (see late_greeting in
    // node_memory.cpp).
    bool joined(hpx::id_type const& locality, std::size_t const peer)
    {
        auto const deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!reaches(locality, peer))
        {
            if (std::chrono::steady_clock::now() > deadline)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return true;
    }

    // Waits until the given locality doesn't reach the given peers anymore:
    // true if that is so within the given time.
    bool lost_within(hpx::id_type const& locality, std::size_t const a,
        std::size_t const b, std::chrono::seconds const within)
    {
        auto const deadline = std::chrono::steady_clock::now() + within;
        while (reaches(locality, a) || reaches(locality, b))
        {
            if (std::chrono::steady_clock::now() > deadline)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return true;
    }

    void leave(node& n)
    {
        hpx::post<come_and_go_leave_action>(n.locality);
        HPX_TEST_EQ(n.worker.wait_for_exit(hpx::launch::sync), 0);
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    worker_exe = fs::path(hpx::util::find_prefix()) / "bin" /
        "blackhole_come_and_go_worker" HPX_EXECUTABLE_EXTENSION;
    if (vm.contains("launch"))
        worker_exe = vm["launch"].as<std::string>();
    HPX_TEST_EQ(hpx::get_config_entry("hpx.parcel.blackhole.nodes", ""), "2");
    HPX_TEST_EQ(
        hpx::get_config_entry("hpx.parcel.blackhole.peer_timeout", ""), "2");

    std::map<std::size_t, node> running;
    hpx::id_type const here = hpx::find_here();

    // 1. nodes 0 and 1 join
    running[0] = launch(0);
    running[1] = launch(1);
    HPX_TEST(joined(here, 1));
    HPX_TEST(joined(running[0].locality, 1));
    HPX_TEST(joined(running[1].locality, 0));
    HPX_TEST(joined(running[1].locality, host));

    // 2. node 1 is stopped until the host and node 0 have dropped it: its
    // heartbeat stands still for peer_timeout there, then the mailbox resets
    // the pair (a few seconds at most)
    auto const pid = static_cast<pid_t>(
        hpx::async(come_and_go_pid_action(), running[1].locality).get());
    HPX_TEST_EQ(::kill(pid, SIGSTOP), 0);
    auto const dropped_by = [&](hpx::id_type const& locality) {
        auto const deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (reaches(locality, 1))
        {
            if (std::chrono::steady_clock::now() > deadline)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return true;
    };
    HPX_TEST(dropped_by(here));
    HPX_TEST(dropped_by(running[0].locality));

    // 3. node 1 goes on. Its control thread runs every millisecond and finds
    // at once that the others have dropped it; nothing is sent to it before
    // (a reply of node 1 sent through the Blackhole parcelport before would
    // be failed, and the call would never return).
    HPX_TEST_EQ(::kill(pid, SIGCONT), 0);
    hpx::this_thread::sleep_for(std::chrono::milliseconds(500));
    bool const learned =
        lost_within(running[1].locality, 0, host, std::chrono::seconds(10));
    HPX_TEST(learned);
    std::cout << "3. node 1 " << (learned ? "has learned" : "hasn't learned")
              << " that the others dropped it" << std::endl;

    // 4. the calls between node 1 and the others go through TCP, and return:
    // most are counted as sent with TCP. TCP counts a parcel once its write
    // has completed (see the sender of parcelport_tcp), which may be after
    // the reply has arrived, so the last call may not be counted yet. Through
    // the Blackhole parcelport, none would return.
    int const calls = 20;
    std::int64_t const one_zero =
        hpx::async(come_and_go_sent_with_tcp_to_action(), running[1].locality,
            running[0].locality, calls)
            .get();
    std::int64_t const zero_one =
        hpx::async(come_and_go_sent_with_tcp_to_action(), running[0].locality,
            running[1].locality, calls)
            .get();
    std::int64_t const one_host = hpx::async(
        come_and_go_sent_with_tcp_to_action(), running[1].locality, here, calls)
                                      .get();
    std::cout << "4. " << calls << " calls each: node 1 to node 0 " << one_zero
              << ", node 0 to node 1 " << zero_one << ", node 1 to the host "
              << one_host << " parcels sent with TCP" << std::endl;
#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    HPX_TEST_LT(std::int64_t(calls / 2), one_zero);
    HPX_TEST_LT(std::int64_t(calls / 2), zero_one);
    HPX_TEST_LT(std::int64_t(calls / 2), one_host);
#endif

    // the link stays down: node 1's run isn't admitted again
    hpx::this_thread::sleep_for(std::chrono::seconds(1));
    HPX_TEST(!reaches(here, 1));
    HPX_TEST(!reaches(running[1].locality, 0));

    // 5. both nodes leave in order
    for (auto& [rank, n] : running)
        leave(n);

    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::init_params params;
    hpx::program_options::options_description desc;
    come_and_go_configure(argc, argv, params, desc);
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
