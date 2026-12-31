//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A node that leaves gives up on a message halfway, with the Blackhole
// parcelport on files (no card needed). The receiver is stopped (SIGSTOP) at
// that time, and goes on before anybody takes it for dead. It has got only
// the first pages of the message, and has to learn that the rest never comes
// (see mailbox_array::close in HPX's parcelport_mailbox). It used to wait for
// the rest, and the node that left waited for it in its final barrier: both
// forever.
//
// This program is the host (peer 2). It launches the nodes as localities that
// connect to it (the worker of blackhole_come_and_go):
//
//  1. nodes 0 and 1 join;
//  2. node 1 leaves, and gives up on a message to node 0 (see the worker);
//  3. node 1 ends soon after node 0 goes on, node 0 still answers, and the
//     message hasn't arrived;
//  4. a new run of node 1 joins and exchanges messages with both: nothing is
//     left of the earlier run;
//  5. to 7. the same with the host as the receiver: node 1 stops this process
//     and lets it go on;
//  8. all nodes leave.

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <hpx/include/process.hpp>
#include <hpx/modules/filesystem.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <signal.h>
#include <sys/types.h>

namespace process = hpx::components::process;
namespace fs = hpx::filesystem;

namespace {

    // the host's number among the peers: it comes after the nodes
    constexpr std::size_t host = 2;

    struct node
    {
        process::child worker;
        hpx::id_type locality;
        std::int64_t pid = 0;
        bool ended = false;
    };

    fs::path worker_exe;

    // Launches a worker, which becomes the given node: the first one that is
    // free. One that is to give up on a message does so after half a second
    // instead of 30.
    node launch(std::size_t const rank, bool const gives_up)
    {
        std::vector<std::string> args = come_and_go_worker_arguments(rank);
        if (gives_up)
        {
            args.emplace_back(
                "--hpx:ini=hpx.parcel.blackhole.flush_timeout!=500");
        }

        node n;
        n.worker = process::launch_connecting_locality(
            fs::to_string(worker_exe), args);
        n.locality = n.worker.locality(hpx::launch::sync);
        HPX_TEST(n.locality);
        HPX_TEST_EQ(hpx::async(come_and_go_node_action(), n.locality).get(),
            static_cast<int>(rank));
        n.pid = hpx::async(come_and_go_pid_action(), n.locality).get();
        return n;
    }

    // Node 1 leaves and gives up on a message to the given peer. Returns false
    // if it doesn't end in time, or has failed: the peer may be stopped still.
    bool leave_giving_up(
        node& leaving, hpx::id_type const& peer, std::int64_t const pid)
    {
        auto const start = std::chrono::steady_clock::now();
        hpx::post<come_and_go_leave_giving_up_action>(
            leaving.locality, peer, pid);

        // Usually this takes about a second. A node whose peer waits for the
        // rest of the message never ends. The limit is shorter than
        // peer_timeout: a peer that was taken for dead isn't what is tested.
        hpx::future<int> exit = leaving.worker.wait_for_exit();
        leaving.ended = exit.wait_until(start + std::chrono::seconds(25)) ==
            hpx::future_status::ready;
        HPX_TEST(leaving.ended);
        if (!leaving.ended)
            return false;

        // the node has checked that the message was given up
        int const result = exit.get();
        HPX_TEST_EQ(result, 0);
        std::cout << "node 1 has ended after "
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start)
                         .count()
                  << " s" << std::endl;
        return result == 0;
    }

    // Everybody calls everybody, through the Blackhole parcelport.
    void exchange(node const& a, node const& b)
    {
        constexpr std::chrono::seconds soon(10);
        HPX_TEST(wait_for_link(a.locality, 1, true, soon));
        HPX_TEST(wait_for_link(b.locality, 0, true, soon));
        HPX_TEST(wait_for_link(b.locality, host, true, soon));
        HPX_TEST(wait_for_link(hpx::find_here(), 1, true, soon));

        std::vector<hpx::id_type> const all = {
            a.locality, b.locality, hpx::find_here()};
        for (hpx::id_type const& from : all)
        {
            std::vector<hpx::id_type> others;
            for (hpx::id_type const& to : all)
            {
                if (to != from)
                    others.push_back(to);
            }
            HPX_TEST_LT(std::int64_t(0),
                hpx::async(come_and_go_call_peers_action(), from, others)
                    .get());
        }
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

    // 1. both nodes join
    node first = launch(0, false);
    node second = launch(1, true);
    exchange(first, second);

    // If a node doesn't end or answer, the test has failed: end the nodes,
    // they would keep their files locked for the next run, and this process.
    // hpx::finalize doesn't return without them. This also ends a process that
    // is stopped.
    auto const give_up = [&] {
        if (!second.ended)
            ::kill(static_cast<pid_t>(second.pid), SIGKILL);
        ::kill(static_cast<pid_t>(first.pid), SIGKILL);
        std::_Exit(hpx::util::report_errors());
    };

    // the first receiver is node 0, the second one the host
    for (bool const to_host : {false, true})
    {
        hpx::id_type const peer = to_host ? hpx::find_here() : first.locality;
        std::cout << "node 1 gives up on a message to "
                  << (to_host ? "the host" : "node 0") << std::endl;

        // 2. and 5.
        if (!leave_giving_up(
                second, peer, to_host ? come_and_go_pid() : first.pid))
        {
            give_up();
        }

        // 3. and 6. the receiver goes on running, without the message
        hpx::future<std::vector<int>> marks =
            hpx::async(come_and_go_marks_action(), peer);
        bool const answers = marks.wait_for(std::chrono::seconds(10)) ==
            hpx::future_status::ready;
        HPX_TEST(answers);
        if (!answers)
            give_up();
        HPX_TEST_EQ(marks.get().at(0), 0);

        // 4. and 7. a new run of the node that has left; the last one leaves
        // in order
        second = launch(1, !to_host);
        exchange(first, second);
    }

    // 8. all nodes leave
    leave(second);
    leave(first);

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
