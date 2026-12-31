//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the test blackhole_come_and_go and its worker share: the actions that
// each of them calls on the other, and the settings of the Blackhole
// parcelport. Both programs include this, so both register the same actions.
//
// The settings come from the environment (HPX_PARCELPORT_BLACKHOLE_NODES,
// ..._HOST, ..._DEVICE, ..._PEER_TIMEOUT), which the workers the test
// launches inherit, and every peer finds its number itself, as AccretiX
// starts localities. With --files and --nodes they come from the command line
// instead, and the test gives each worker its number (--rank).

#pragma once

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/parcelset.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/parcelport_blackhole/node_memory.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

inline std::vector<std::uint32_t> come_and_go_increment(
    std::vector<std::uint32_t> values)
{
    for (std::uint32_t& value : values)
        ++value;
    return values;
}
HPX_PLAIN_ACTION(come_and_go_increment, come_and_go_increment_action)

// needs HPX_WITH_PARCELPORT_COUNTERS=ON, 0 otherwise
inline std::int64_t come_and_go_sent_with_tcp()
{
#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    return hpx::get_runtime_distributed()
        .get_parcel_handler()
        .get_parcel_send_count("tcp", false);
#else
    return 0;
#endif
}

// Calls each of the given localities with messages of several sizes (less
// and more than a page of a mailbox, and more than all its pages), checks the
// answers, and returns the number of calls. The calls go through the
// Blackhole parcelport, not through TCP, which started the localities: fewer
// parcels than calls are sent with TCP (some go to AGAS while the calls
// run). The checks are reported by the locality this runs on, and -1 is
// returned if one fails: a worker that is killed later never reports them.
inline std::int64_t come_and_go_call_peers(std::vector<hpx::id_type> peers)
{
    std::int64_t const tcp = come_and_go_sent_with_tcp();
    std::int64_t calls = 0;
    bool passed = true;

    for (std::size_t const n : {0, 1000, 20000, 1000000})
    {
        std::vector<std::uint32_t> values(n);
        std::iota(values.begin(), values.end(), hpx::get_locality_id());

        std::vector<hpx::future<std::vector<std::uint32_t>>> results;
        for (hpx::id_type const& id : peers)
        {
            for (int i = 0; i != 5; ++i)
            {
                results.push_back(
                    hpx::async(come_and_go_increment_action(), id, values));
            }
        }
        calls += static_cast<std::int64_t>(results.size());

        std::vector<std::uint32_t> const expected =
            come_and_go_increment(values);
        for (auto& result : results)
        {
            bool const right = result.get() == expected;
            HPX_TEST(right);
            passed = passed && right;
        }
    }

#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    if (calls != 0)
    {
        std::int64_t const with_tcp = come_and_go_sent_with_tcp() - tcp;
        HPX_TEST_LT(with_tcp, calls);
        passed = passed && with_tcp < calls;
    }
#else
    (void) tcp;
#endif
    return passed ? calls : -1;
}
HPX_PLAIN_ACTION(come_and_go_call_peers, come_and_go_call_peers_action)

// The number of the peer of the Blackhole parcelport this runs on: the node's
// number on a node, the number of nodes on the host.
inline int come_and_go_node()
{
    return hpx::parcelset::policies::blackhole::node_memory::rank();
}
HPX_PLAIN_ACTION(come_and_go_node, come_and_go_node_action)

// Whether the Blackhole parcelport this runs on exchanges messages with the
// given node: not once the node has left, or has been taken for dead.
inline bool come_and_go_reaches(std::size_t node)
{
    return hpx::parcelset::policies::blackhole::node_memory::reachable(node);
}
HPX_PLAIN_ACTION(come_and_go_reaches, come_and_go_reaches_action)

// Waits until the given locality's Blackhole parcelport exchanges messages
// with the given peer (or doesn't anymore, if 'reached' is false): true
// if that is so within the given time. Two nodes may become members of
// each other only a moment after the second one has started (see
// late_greeting in node_memory.cpp). An answer that doesn't arrive in
// time (it was sent through a link that is down) counts as not in time.
inline bool wait_for_link(hpx::id_type const& locality, std::size_t const peer,
    bool const reached, std::chrono::seconds const within)
{
    auto const deadline = std::chrono::steady_clock::now() + within;
    for (;;)
    {
        hpx::future<bool> answer =
            hpx::async(come_and_go_reaches_action(), locality, peer);
        // a future that is ready says so after the deadline as well
        if (answer.wait_until(deadline) != hpx::future_status::ready ||
            std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        if (answer.get() == reached)
            return true;
        hpx::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

// Calls the given locality n times with a small message, and returns how
// many parcels this locality sent with TCP meanwhile (the calls, if they
// don't go through the Blackhole parcelport, and the few that go to AGAS).
// Needs HPX_WITH_PARCELPORT_COUNTERS=ON, 0 otherwise.
inline std::int64_t come_and_go_sent_with_tcp_to(hpx::id_type peer, int n)
{
    std::int64_t const tcp = come_and_go_sent_with_tcp();
    std::vector<std::uint32_t> const values(16, 1);
    for (int i = 0; i != n; ++i)
    {
        HPX_TEST(
            hpx::async(come_and_go_increment_action(), peer, values).get() ==
            come_and_go_increment(values));
    }
    return come_and_go_sent_with_tcp() - tcp;
}
HPX_PLAIN_ACTION(
    come_and_go_sent_with_tcp_to, come_and_go_sent_with_tcp_to_action)

// The id of the process this runs in, which a test can stop and continue
// (blackhole_late_members): all localities run on one machine with files.
inline std::int64_t come_and_go_pid()
{
    return static_cast<std::int64_t>(::getpid());
}
HPX_PLAIN_ACTION(come_and_go_pid, come_and_go_pid_action)

// Counts how often the parcel with number i has arrived here
// (blackhole_resend_queued). The counts publish no other data.
inline std::array<std::atomic<int>, 64> come_and_go_num_marks{};

inline void come_and_go_mark(
    std::size_t const i, std::vector<std::uint32_t> const&)
{
    come_and_go_num_marks.at(i).fetch_add(1, std::memory_order_relaxed);
}
HPX_PLAIN_ACTION(come_and_go_mark, come_and_go_mark_action)

inline std::vector<int> come_and_go_marks()
{
    std::vector<int> marks;
    for (std::atomic<int> const& n : come_and_go_num_marks)
        marks.push_back(n.load(std::memory_order_relaxed));
    return marks;
}
HPX_PLAIN_ACTION(come_and_go_marks, come_and_go_marks_action)

// Asks a worker to leave (hpx::disconnect), see the worker. A flag that
// publishes no other data: relaxed accesses suffice.
inline std::atomic<bool> come_and_go_leave_requested{false};

inline void come_and_go_leave()
{
    come_and_go_leave_requested.store(true, std::memory_order_relaxed);
}
HPX_PLAIN_ACTION(come_and_go_leave, come_and_go_leave_action)

// Asks a worker to leave as well, and to give up on a message halfway while
// it does (blackhole_message_given_up): the message goes to the given peer,
// whose process is stopped (SIGSTOP) for a while, see the worker. Both are set
// before the flag, which publishes them.
inline hpx::id_type come_and_go_given_up_peer;
inline std::int64_t come_and_go_given_up_pid = 0;
inline std::atomic<bool> come_and_go_give_up_requested{false};

inline void come_and_go_leave_giving_up(
    hpx::id_type const& peer, std::int64_t const pid)
{
    come_and_go_given_up_peer = peer;
    come_and_go_given_up_pid = pid;
    come_and_go_give_up_requested.store(true, std::memory_order_release);
}
HPX_PLAIN_ACTION(
    come_and_go_leave_giving_up, come_and_go_leave_giving_up_action)

// --files and --nodes as given to this program, kept for the workers that it
// launches (see come_and_go_worker_arguments); empty if they aren't given.
inline std::string come_and_go_files, come_and_go_nodes;

// The settings of the Blackhole parcelport from the command line, if they
// are given there: the files that take the place of the memory of the nodes
// (--files), the number of nodes (--nodes) and the number of this peer
// (--rank, the nodes' numbers on the workers, the number of nodes on the
// console, which is the host). The heartbeat of a peer that has died stands
// still for 2 seconds before the others take it for dead (instead of 30),
// to keep the test short. The options are the caller's: params refers to
// them (desc_cmdline is a reference), so they have to live until hpx::init
// returns.
inline void come_and_go_configure(int argc, char* argv[],
    hpx::init_params& params, hpx::program_options::options_description& desc)
{
    auto const add = [&](char const* name, std::string_view const value) {
        params.cfg.push_back(std::string("hpx.parcel.blackhole.") + name +
            "!=" + std::string(value));
    };

    std::string_view files, rank, nodes;
    for (int i = 1; i != argc; ++i)
    {
        std::string_view const arg = argv[i];
        auto const get = [&](std::string_view const option,
                             std::string_view& value) {
            if (arg.substr(0, option.size()) == option)
                value = arg.substr(option.size());
        };
        get("--files=", files);
        get("--rank=", rank);
        get("--nodes=", nodes);
    }

    if (!files.empty())
    {
        add("device", files);
        add("nodes", nodes);
        add("rank", rank.empty() ? nodes : rank);
        add("host", "1");
        add("peer_timeout", "2");
        come_and_go_files = files;
        come_and_go_nodes = nodes;
    }

    // only the worker's locality connects to a running application
    params.cfg.emplace_back("hpx.expect_connecting_localities!=1");

    // clang-format off
    desc.add_options()
        ("files", hpx::program_options::value<std::string>(),
         "use these files instead of the memory of the nodes")
        ("nodes", hpx::program_options::value<std::string>(),
         "the number of nodes")
        ("rank", hpx::program_options::value<std::string>(),
         "the number of this peer, the number of nodes for the host")
        ("launch", hpx::program_options::value<std::string>(),
         "the worker that the test launches");
    // clang-format on
    params.desc_cmdline = desc;
}

// The arguments for a worker that becomes the given node. Without --files it
// inherits the settings from the environment, as this program got them, and
// becomes the first node that is free.
inline std::vector<std::string> come_and_go_worker_arguments(
    std::size_t const rank)
{
    std::vector<std::string> args = {"--hpx:threads=2"};
    if (!come_and_go_files.empty())
    {
        args.push_back("--files=" + come_and_go_files);
        args.push_back("--nodes=" + come_and_go_nodes);
        args.push_back("--rank=" + std::to_string(rank));
    }
    return args;
}
