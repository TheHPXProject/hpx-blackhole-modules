//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// How a peer takes in the runs of another one, step by step: the test is the
// host (HPX runs here with the Blackhole parcelport), and plays the only node
// itself, by writing what a node writes (see node_memory.cpp) into the files
// that take the place of the memory. So it can write at a moment that a real
// node hits only by chance:
//
//  - what a run of the node has sent before the host has admitted it stays,
//    if the greeting of the host has reached that run (not an earlier one);
//  - a run that ends without leaving is dropped at once: the heartbeat
//    timeout is switched off for this test;
//  - what the earlier run wrote after the host had dropped it, and what the
//    host wrote into the block of the new run before it had seen it, is
//    cleared before the new run is a member: a message would be lost, or read
//    where there is none, otherwise;
//  - a program of another version isn't admitted.

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <hpx/modules/synchronization.hpp>
#include <hpx/modules/threading.hpp>
#include <hpx/modules/type_support.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <thread>

using hpx::parcelset::policies::blackhole::node_memory;

namespace {

    // the two peers
    constexpr std::size_t node = 0;
    constexpr std::size_t host = 1;

    // What a peer writes into the block of another one, as in
    // node_memory.cpp: 64 bytes for each peer, after 64 bytes that begin
    // with the ready mark.
    struct alignas(64) control
    {
        std::uint64_t token;
        std::uint64_t echo;
        std::uint64_t barrier;
        std::uint64_t settings;
        std::uint64_t address;
        std::uint64_t heartbeat;
        std::uint64_t dropped;
    };
    constexpr std::uint64_t ready = 0x656c6f686b63616c;

    // what 'writer' has written into the block of 'owner'
    control& control_at(std::size_t const owner, std::size_t const writer)
    {
        void* const controls = node_memory::block(owner);
        return static_cast<control*>(controls)[writer + 1];
    }

    // The counters of the mailboxes: the pages 'from' has produced for 'to'
    // are counted in the block of 'to', those 'to' has consumed in the block
    // of 'from' (see mailbox_array in parcelport_mailbox).
    std::uint32_t& produced(std::size_t const from, std::size_t const to)
    {
        auto const& layout = node_memory::layout();
        void* const counters =
            node_memory::block(to) + layout.produced_offset();
        return static_cast<std::uint32_t*>(
            counters)[from * layout.num_pes + to];
    }
    std::uint32_t& consumed(std::size_t const from, std::size_t const to)
    {
        auto const& layout = node_memory::layout();
        void* const counters =
            node_memory::block(from) + layout.consumed_offset();
        return static_cast<std::uint32_t*>(
            counters)[from * layout.num_pes + to];
    }

    // The host's control thread reads and writes these at the same time.
    template <typename T>
    T get(T& value)
    {
        return hpx::atomic_ref<T>(value).load(std::memory_order_acquire);
    }
    template <typename T>
    void put(T& to, T const value)
    {
        hpx::atomic_ref<T>(to).store(value, std::memory_order_release);
    }

    // true if f() is true within 10 seconds
    template <typename F>
    bool wait_until(F&& f)
    {
        auto const deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!f())
        {
            if (std::chrono::steady_clock::now() > deadline)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }

    // The node's control thread, as far as the host needs it: counts the
    // heartbeat up. It ends with the node's run, and writes the 0 then. The
    // first beat is there when the constructor returns: a node greets nobody
    // before, as a heartbeat of 0 says that its run is over.
    class heartbeat
    {
    public:
        heartbeat()
        {
            put(control_at(host, node).heartbeat, std::uint64_t(1));
            thread_ = std::thread([this] {
                std::uint64_t beat = 1;
                while (!stop_.load(std::memory_order_relaxed))
                {
                    put(control_at(host, node).heartbeat, ++beat);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                put(control_at(host, node).heartbeat, std::uint64_t(0));
            });
        }

        void end()
        {
            stop_.store(true, std::memory_order_relaxed);
            thread_.join();
        }

    private:
        std::atomic<bool> stop_{false};
        std::thread thread_;
    };

    // What a node does first: forget what was written here for earlier runs.
    void start_node()
    {
        control& from_host = control_at(node, host);
        put(from_host.token, std::uint64_t(0));
        put(from_host.echo, std::uint64_t(0));
        put(from_host.settings, std::uint64_t(0));
        put(from_host.dropped, std::uint64_t(0));

        void* const mark = node_memory::block(node);
        put(*static_cast<std::uint64_t*>(mark), ready + node);
    }

    void greet_host(std::uint64_t const token, std::uint64_t const settings)
    {
        put(control_at(host, node).settings, settings);
        put(control_at(host, node).token, token);
    }

    // Whether the host takes the given run for a member.
    bool admitted(std::uint64_t const token)
    {
        return get(control_at(node, host).echo) == token &&
            node_memory::reachable(node);
    }

    // Whether the host has dropped the given run, and has reset the pair.
    bool dropped(std::uint64_t const token)
    {
        return get(control_at(node, host).dropped) == token &&
            !node_memory::reachable(node);
    }

    // Nothing is counted between the host and the node.
    void check_cleared()
    {
        HPX_TEST_EQ(get(produced(node, host)), std::uint32_t(0));
        HPX_TEST_EQ(get(consumed(host, node)), std::uint32_t(0));
        HPX_TEST_EQ(get(produced(host, node)), std::uint32_t(0));
        HPX_TEST_EQ(get(consumed(node, host)), std::uint32_t(0));
    }
}    // namespace

int hpx_main()
{
    HPX_TEST_EQ(node_memory::num_peers(), 2);
    HPX_TEST_EQ(static_cast<std::size_t>(node_memory::rank()), host);

    // 1. A node that hasn't greeted the host: the host greets it, once. This
    // run ends without having answered. An earlier one has written into the
    // host's block after the host had started: the host clears that before it
    // greets.
    start_node();
    put(produced(node, host), std::uint32_t(6));
    put(consumed(host, node), std::uint32_t(8));
    heartbeat unanswered;
    HPX_TEST(wait_until([] { return get(control_at(node, host).token) != 0; }));
    std::uint64_t const host_token = get(control_at(node, host).token);
    std::uint64_t const settings = get(control_at(node, host).settings);
    HPX_TEST_EQ(get(produced(node, host)), std::uint32_t(0));
    HPX_TEST_EQ(get(consumed(host, node)), std::uint32_t(0));
    unanswered.end();

    // It has left something in the host's block, which the next run finds:
    // that one hasn't been greeted.
    put(produced(node, host), std::uint32_t(2));
    put(consumed(host, node), std::uint32_t(4));
    start_node();
    heartbeat first;
    constexpr std::uint64_t first_token = 11;
    greet_host(first_token, settings);
    HPX_TEST(wait_until([] { return admitted(first_token); }));
    check_cleared();
    std::cout << "1. the first run has joined" << std::endl;

    // 2. the node ends without leaving
    first.end();
    HPX_TEST(wait_until([] { return dropped(first_token); }));
    std::cout << "2. the first run was dropped" << std::endl;

    // 3. The earlier run writes once more, after it was dropped, and the
    // host writes into the block that the new run has just cleared. The
    // counters of the host differ from these, so any that is left would be
    // taken for pages sent, or read.
    put(produced(node, host), std::uint32_t(3));
    put(consumed(host, node), std::uint32_t(5));
    start_node();
    put(produced(host, node), std::uint32_t(7));
    put(consumed(node, host), std::uint32_t(9));
    heartbeat second;
    constexpr std::uint64_t second_token = 22;
    greet_host(second_token, settings);
    HPX_TEST(wait_until([] { return admitted(second_token); }));
    check_cleared();
    std::cout << "3. the second run has joined, with cleared counters"
              << std::endl;
    second.end();
    HPX_TEST(wait_until([] { return dropped(second_token); }));

    // 4. A run that a greeting of the host has reached before it greets the
    // host, as when both start at once: it takes the host for a member then,
    // and may have sent something. A counter that says it has read a page
    // tells whether the host leaves that alone. (No page was sent, but the
    // host doesn't mind.)
    start_node();
    put(control_at(node, host).token, host_token);
    put(consumed(host, node), std::uint32_t(1));
    heartbeat third;
    constexpr std::uint64_t third_token = 33;
    greet_host(third_token, settings);
    HPX_TEST(wait_until([] { return admitted(third_token); }));
    HPX_TEST_EQ(get(consumed(host, node)), std::uint32_t(1));
    std::cout << "4. the third run has joined, what it sent is left alone"
              << std::endl;

    // 5. A program of another version takes the place of the third run: the
    // host drops that one, and greets the new one without admitting it. It
    // would do so right after the greeting, so give it time for that.
    start_node();
    constexpr std::uint64_t other_token = 44;
    greet_host(other_token, settings ^ (std::uint64_t(1) << 32));
    HPX_TEST(wait_until([] { return get(control_at(node, host).token) != 0; }));
    hpx::this_thread::sleep_for(std::chrono::milliseconds(100));
    HPX_TEST(!node_memory::reachable(node));
    HPX_TEST_NEQ(get(control_at(node, host).echo), other_token);
    std::cout << "5. another version wasn't admitted" << std::endl;

    third.end();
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
