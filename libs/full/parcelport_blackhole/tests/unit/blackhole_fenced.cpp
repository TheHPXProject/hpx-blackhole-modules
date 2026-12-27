//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Failure detection has fenced a node (see parcelport::locality_fenced), with
// the Blackhole parcelport on files (no card needed). The parcelport gives the
// node up at once only if its heartbeat stands still as well: a node that
// runs wouldn't learn that it was dropped, and its replies would be lost.
//
// This program is the host (peer 2). It launches the nodes as localities that
// connect to it (the worker of blackhole_come_and_go), and stands in for
// failure detection: it records a node as lost, as a fence does. The timeout
// for the heartbeat (peer_timeout) is 30 s.
//
//  1. nodes 0 and 1 join;
//  2. node 0 is fenced while it runs: the link stays, and the calls to it go
//     through the Blackhole parcelport as before;
//  3. node 1 is stopped (SIGSTOP) and fenced: the host drops it long before
//     peer_timeout has passed;
//  4. node 1 goes on (SIGCONT), and learns that the host has dropped it: the
//     calls between the two go through TCP, both ways, and none stalls;
//  5. both nodes leave in order.

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <hpx/include/process.hpp>
#include <hpx/modules/filesystem.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/parcelset_base.hpp>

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
namespace detail = hpx::parcelset::detail;

namespace {

    struct node
    {
        process::child worker;
        hpx::id_type locality;
    };

    // the host's number among the peers: it comes after the two nodes
    constexpr std::size_t host = 2;

    fs::path worker_exe;

    // Launches a worker, which becomes the first node that is free.
    node launch(std::size_t const rank)
    {
        node n;
        n.worker = process::launch_connecting_locality(
            fs::to_string(worker_exe), {"--hpx:threads=2"});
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

    // Waits until the given locality doesn't reach the given peer anymore,
    // returns whether that is so within the given time.
    bool lost_within(hpx::id_type const& locality, std::size_t const peer,
        std::chrono::seconds const within)
    {
        auto const deadline = std::chrono::steady_clock::now() + within;
        while (reaches(locality, peer))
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
        hpx::get_config_entry("hpx.parcel.blackhole.peer_timeout", ""), "30");

    std::map<std::size_t, node> running;
    hpx::id_type const here = hpx::find_here();

    // 1. nodes 0 and 1 join
    running[0] = launch(0);
    running[1] = launch(1);
    HPX_TEST(reaches(here, 0));
    HPX_TEST(reaches(here, 1));
    std::uint32_t const id0 =
        hpx::naming::get_locality_id_from_id(running[0].locality);
    std::uint32_t const id1 =
        hpx::naming::get_locality_id_from_id(running[1].locality);

    // 2. node 0 runs: the fence doesn't cut the link, even after the second
    // for which a fenced node may be silent
    HPX_TEST(detail::locality_lost(id0, 1));
    hpx::this_thread::sleep_for(std::chrono::milliseconds(2500));
    HPX_TEST(reaches(here, 0));
    HPX_TEST(reaches(running[0].locality, host));
    detail::locality_rejoined(id0, 2);
    HPX_TEST_LT(std::int64_t(0),
        come_and_go_call_peers(std::vector<hpx::id_type>{running[0].locality}));
    HPX_TEST_LT(std::int64_t(0),
        hpx::async(come_and_go_call_peers_action(), running[0].locality,
            std::vector<hpx::id_type>{here})
            .get());

    // 3. node 1 is silent
    auto const pid = static_cast<pid_t>(
        hpx::async(come_and_go_pid_action(), running[1].locality).get());
    HPX_TEST_EQ(::kill(pid, SIGSTOP), 0);
    auto const stopped = std::chrono::steady_clock::now();
    // the host has read the last heartbeat then: one that arrives after the
    // fence would mean that the node runs
    hpx::this_thread::sleep_for(std::chrono::milliseconds(200));
    HPX_TEST(detail::locality_lost(id1, 1));
    HPX_TEST(lost_within(here, 1, std::chrono::seconds(15)));
    std::cout << "3. the host dropped node 1 after "
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - stopped)
                     .count()
              << " ms" << std::endl;

    // 4. node 1 goes on. Its control thread finds at once that the host has
    // dropped it; nothing is sent to it before (see blackhole_false_alarm).
    HPX_TEST_EQ(::kill(pid, SIGCONT), 0);
    hpx::this_thread::sleep_for(std::chrono::milliseconds(500));
    detail::locality_rejoined(id1, 2);
    HPX_TEST(lost_within(running[1].locality, host, std::chrono::seconds(10)));

    int const calls = 20;
    std::int64_t const to_host = hpx::async(
        come_and_go_sent_with_tcp_to_action(), running[1].locality, here, calls)
                                     .get();
    std::int64_t const from_host =
        come_and_go_sent_with_tcp_to(running[1].locality, calls);
    std::cout << "4. " << calls << " calls each: node 1 to the host " << to_host
              << ", the host to node 1 " << from_host
              << " parcels sent with TCP" << std::endl;
#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    // the last call may not be counted yet, see blackhole_false_alarm
    HPX_TEST_LT(std::int64_t(calls / 2), to_host);
    HPX_TEST_LT(std::int64_t(calls / 2), from_host);
#endif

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
