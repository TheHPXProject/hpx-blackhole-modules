//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Nodes that come and go while the application runs, with the Blackhole
// parcelport on files (no card needed, see the module's documentation). This
// program is the host, the peer after the nodes; it starts alone and
// launches the nodes as localities that connect to it (the worker
// blackhole_come_and_go_worker), each on its node number:
//
//  1. the nodes join one after the other;
//  2. node 1 leaves (hpx::disconnect);
//  3. node 2 is killed, and hpx::force_disconnect removes it;
//  4. nodes 1 and 2 start again: new localities on the same node numbers,
//     whose counters the others have to start over;
//  5. node 2 is killed, and the others take it for dead once its heartbeat
//     has stood still (2 s here) before hpx::force_disconnect removes it,
//     then it starts again;
//  6. all nodes leave at the same time, and the host ends alone.
//
// After each step all peers that run call each other through the Blackhole
// parcelport (see come_and_go_call_peers): the host checks the answers of the
// calls it makes, the workers check theirs and report them with their exit
// code.
//
// The workers are launched as AccretiX launches localities: without any
// setting of the Blackhole parcelport, which they take from the environment
// they inherit, and each finds its node number itself (the first node no
// other program uses, with files). The test checks that each got the number
// that was free. With --files and --nodes the test gives the settings and
// each worker its number on the command line instead.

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

namespace fs = hpx::filesystem;
namespace process = hpx::components::process;

namespace {

    // a node that runs: the worker's process and its locality
    struct node
    {
        process::child worker;
        hpx::id_type locality;
    };

    fs::path worker_exe;
    std::string files, nodes;    // empty: from the environment

    // Launches a worker, which becomes the given node: it is the first one
    // that is free, or the test tells it so.
    node launch(std::size_t const rank)
    {
        std::vector<std::string> args = {"--hpx:threads=2"};
        if (!files.empty())
        {
            args.push_back("--files=" + files);
            args.push_back("--nodes=" + nodes);
            args.push_back("--rank=" + std::to_string(rank));
        }
        node n;
        n.worker = process::launch_connecting_locality(
            fs::to_string(worker_exe), args);
        n.locality = n.worker.locality(hpx::launch::sync);
        HPX_TEST(n.locality);
        HPX_TEST_EQ(hpx::async(come_and_go_node_action(), n.locality).get(),
            static_cast<int>(rank));
        std::cout << "node " << rank << " runs as locality "
                  << hpx::naming::get_locality_id_from_id(n.locality)
                  << std::endl;
        return n;
    }

    bool is_registered(hpx::id_type const& locality)
    {
        for (hpx::id_type const& id : hpx::find_all_localities())
        {
            if (id == locality)
                return true;
        }
        return false;
    }

    // Every peer that runs (the host and the given nodes) calls all others.
    // All at the same time: the nodes also call each other meanwhile.
    void call_all(
        std::map<std::size_t, node> const& running, char const* const step)
    {
        std::vector<hpx::id_type> peers = {hpx::find_here()};
        for (auto const& [rank, n] : running)
            peers.push_back(n.locality);

        std::vector<hpx::future<std::int64_t>> calls;
        for (hpx::id_type const& caller : peers)
        {
            std::vector<hpx::id_type> others;
            for (hpx::id_type const& id : peers)
            {
                if (id != caller)
                    others.push_back(id);
            }
            calls.push_back(
                hpx::async(come_and_go_call_peers_action(), caller, others));
        }

        std::int64_t const expected =
            4 * 5 * static_cast<std::int64_t>(peers.size() - 1);
        for (auto& f : calls)
            HPX_TEST_EQ(f.get(), expected);
        std::cout << step << ": " << peers.size()
                  << " peers have called each other" << std::endl;
    }

    // Asks a node to leave, and waits until it has, here as well.
    void leave(node& n)
    {
        hpx::post<come_and_go_leave_action>(n.locality);
    }

    // Waits until the host and all running nodes have stopped exchanging
    // messages with the given node, by its heartbeat alone (nobody has
    // disconnected it): true if they have within 30 seconds, much more than
    // peer_timeout.
    bool taken_for_dead(
        std::map<std::size_t, node> const& running, std::size_t const rank)
    {
        std::vector<hpx::id_type> peers = {hpx::find_here()};
        for (auto const& [r, n] : running)
            peers.push_back(n.locality);

        auto const deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (;;)
        {
            bool reached = false;
            for (hpx::id_type const& id : peers)
            {
                reached = reached ||
                    hpx::async(come_and_go_reaches_action(), id, rank).get();
            }
            if (!reached)
                return true;
            if (std::chrono::steady_clock::now() > deadline)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void wait_until_left(node& n)
    {
        HPX_TEST_EQ(n.worker.wait_for_exit(hpx::launch::sync), 0);
        auto const deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (is_registered(n.locality) &&
            std::chrono::steady_clock::now() < deadline)
        {
            hpx::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        HPX_TEST(!is_registered(n.locality));
    }

    // Kills a node: it says nothing to anybody.
    void kill(node& n)
    {
        n.worker.terminate(hpx::launch::sync);
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    worker_exe = fs::path(hpx::util::find_prefix()) / "bin" /
        "blackhole_come_and_go_worker" HPX_EXECUTABLE_EXTENSION;
    if (vm.contains("launch"))
        worker_exe = vm["launch"].as<std::string>();
    if (vm.contains("files"))
    {
        files = vm["files"].as<std::string>();
        nodes = vm["nodes"].as<std::string>();
    }
    HPX_TEST_EQ(hpx::get_config_entry("hpx.parcel.blackhole.nodes", ""), "3");
    HPX_TEST_EQ(hpx::get_config_entry("hpx.parcel.blackhole.host", ""), "1");

    // the console is the host, the peer after the nodes
    HPX_TEST_EQ(come_and_go_node(), 3);

    std::map<std::size_t, node> running;

    // 1. the nodes join one after the other
    for (std::size_t rank = 0; rank != 3; ++rank)
    {
        running[rank] = launch(rank);
        call_all(running, "1. joined");
    }

    // 2. node 1 leaves, the others go on
    leave(running[1]);
    wait_until_left(running[1]);
    running.erase(1);
    call_all(running, "2. node 1 left");

    // 3. node 2 is killed, and removed right away
    hpx::id_type killed = running[2].locality;
    kill(running[2]);
    hpx::force_disconnect(killed);
    running.erase(2);
    call_all(running, "3. node 2 killed and removed");

    // 4. nodes 1 and 2 start again: new localities on the same node numbers
    for (std::size_t const rank : {std::size_t(1), std::size_t(2)})
    {
        running[rank] = launch(rank);
        HPX_TEST(running[rank].locality != killed);
    }
    call_all(running, "4. nodes 1 and 2 started again");

    // 5. node 2 is killed, the others take it for dead by its heartbeat
    // (peer_timeout is 2 s), before anybody disconnects it
    killed = running[2].locality;
    kill(running[2]);
    running.erase(2);
    HPX_TEST(taken_for_dead(running, 2));
    call_all(running, "5. node 2 killed, taken for dead");
    hpx::force_disconnect(killed);
    running[2] = launch(2);
    call_all(running, "5. node 2 started again");

    // 6. all nodes leave at the same time, the host ends alone
    for (auto& [rank, n] : running)
        leave(n);
    for (auto& [rank, n] : running)
        wait_until_left(n);
    running.clear();
    std::cout << "6. all nodes left" << std::endl;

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
