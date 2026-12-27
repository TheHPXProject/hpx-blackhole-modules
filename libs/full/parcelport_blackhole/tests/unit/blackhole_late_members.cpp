//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Two nodes that become peers of the Blackhole parcelport only after they
// have called each other, with the Blackhole parcelport on files (no card
// needed). The parcel handler chooses the parcelport for a locality once and
// keeps the choice: the first call between the two goes through TCP, the
// calls after it have to go through the Blackhole parcelport once the two
// are members of each other (the parcelport tells the parcel handler, see
// parcelhandler::reachability_changed).
//
// This program is the host. It launches the nodes as localities that connect
// to it (the worker of blackhole_come_and_go):
//
//  1. nodes 0 and 1 join;
//  2. node 1 is stopped (SIGSTOP), so that its heartbeat stands still, and
//     node 2 joins meanwhile: it doesn't greet a peer that doesn't run;
//  3. node 1 goes on (SIGCONT) and calls node 2 at once, through TCP: the
//     two aren't members of each other yet;
//  4. the control threads greet each other once they see the other's
//     heartbeat count up (late_greeting), and the two become members;
//  5. node 1 calls node 2, and node 2 node 1: through the Blackhole
//     parcelport now;
//  6. all nodes leave.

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
    // with the given node.
    bool reaches(hpx::id_type const& locality, std::size_t const node)
    {
        return hpx::async(come_and_go_reaches_action(), locality, node).get();
    }

    // Waits until the two nodes are members of each other: true if they are
    // within 10 seconds (late_greeting is 200 ms).
    bool members_of_each_other(node const& a, std::size_t const rank_a,
        node const& b, std::size_t const rank_b)
    {
        auto const deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!reaches(a.locality, rank_b) || !reaches(b.locality, rank_a))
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
    HPX_TEST_EQ(hpx::get_config_entry("hpx.parcel.blackhole.nodes", ""), "3");

    std::map<std::size_t, node> running;

    // 1. nodes 0 and 1 join
    running[0] = launch(0);
    running[1] = launch(1);

    // 2. node 1 is stopped, node 2 joins meanwhile. Its heartbeat has to
    // stand still for longer than a peer that joins watches it
    // (liveness_window, 50 ms), and shorter than peer_timeout (30 s, 2 s with
    // --files): node 1 stays a member of the host and node 0.
    auto const pid = static_cast<pid_t>(
        hpx::async(come_and_go_pid_action(), running[1].locality).get());
    HPX_TEST_EQ(::kill(pid, SIGSTOP), 0);
    hpx::this_thread::sleep_for(std::chrono::milliseconds(200));
    running[2] = launch(2);

    // 3. node 1 goes on, and calls node 2 at once: they aren't members of
    // each other yet, so the calls go through TCP, and the parcel handler of
    // node 1 chooses TCP for node 2. That is so only if the calls are made
    // before late_greeting (200 ms) has passed, which nothing guarantees on
    // a busy machine: it is checked only if they still aren't members after
    // the calls, the rest of the test holds either way. Several calls, as TCP
    // may count the last parcel only after the answer has arrived.
    HPX_TEST_EQ(::kill(pid, SIGCONT), 0);
    std::int64_t const first = hpx::async(come_and_go_sent_with_tcp_to_action(),
        running[1].locality, running[2].locality, 5)
                                   .get();
    bool const late = !reaches(running[1].locality, 2);
    std::cout << "3. node 1 called node 2 "
              << (late ? "before they were members of each other" :
                         "too late, they are members of each other already")
              << " (" << first << " parcels sent with TCP)" << std::endl;
#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    if (late)
        HPX_TEST_LTE(std::int64_t(1), first);
#endif

    // 4. they become members of each other
    HPX_TEST(members_of_each_other(running[1], 1, running[2], 2));

    // 5. the calls go through the Blackhole parcelport now, both ways: fewer
    // parcels than calls are sent with TCP (some go to AGAS)
#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    int const calls = 20;
    std::int64_t const one_two =
        hpx::async(come_and_go_sent_with_tcp_to_action(), running[1].locality,
            running[2].locality, calls)
            .get();
    std::int64_t const two_one =
        hpx::async(come_and_go_sent_with_tcp_to_action(), running[2].locality,
            running[1].locality, calls)
            .get();
    std::cout << "5. " << calls << " calls each way: " << one_two << " and "
              << two_one << " parcels sent with TCP" << std::endl;
    HPX_TEST_LT(one_two, calls);
    HPX_TEST_LT(two_one, calls);
#endif

    // 6. all nodes leave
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
