//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Parcels that are queued for a node when the Blackhole parcelport drops it,
// though it lives: they have to arrive through TCP (see
// parcelhandler::resend_parcels in HPX), with the Blackhole parcelport on files
// (no card needed). They used to be lost, e.g. with the result of a call whose
// caller waits forever then.
//
// This program is the host (peer 1). It launches one node, a locality that
// connects to it (the worker of blackhole_come_and_go):
//
//  1. the node joins;
//  2. it is stopped (SIGSTOP). The host sends it messages that don't fit into
//     the pages of its mailbox until the next one stays in the queue, and more
//     small ones after that;
//  3. the heartbeat of the node stands still for peer_timeout (5 s here), and
//     the host drops it;
//  4. the node goes on (SIGCONT). Each parcel that was queued arrives, once.
//     The messages that were being written have failed: part of them is in the
//     mailbox already, they aren't sent again;
//  5. the node leaves in order.
//
// It runs twice: the parcels are sent right away while nothing else is being
// sent to the node (the default), or always queued first (sendimm = 0).
//
// Nothing here waits for a reply of the node before it has learned that it was
// dropped: until then it would send that through the Blackhole parcelport.

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <hpx/include/process.hpp>
#include <hpx/modules/filesystem.hpp>
#include <hpx/modules/parcelset_base.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <signal.h>
#include <sys/types.h>

namespace process = hpx::components::process;
namespace fs = hpx::filesystem;

namespace {

    // the host's number among the peers: it comes after the node
    constexpr std::size_t host = 1;

    // How often the write handler of a parcel was called: without an error,
    // and with one. It runs on any thread; the test only waits for the counts,
    // they publish no other data.
    struct outcome
    {
        std::atomic<int> sent = 0;
        std::atomic<int> failed = 0;
    };

    // Sends parcel number i with n values to the node. No reply is expected.
    std::shared_ptr<outcome> send_mark(
        hpx::id_type const& node, std::size_t const i, std::size_t const n)
    {
        auto result = std::make_shared<outcome>();
        hpx::post_cb<come_and_go_mark_action>(
            node,
            [result](std::error_code const& ec, hpx::parcelset::parcel const&) {
                (ec ? result->failed : result->sent)
                    .fetch_add(1, std::memory_order_relaxed);
            },
            i, std::vector<std::uint32_t>(n, 1));
        return result;
    }

    std::int64_t num_queued()
    {
        return hpx::get_runtime_distributed()
            .get_parcel_handler()
            .get_outgoing_queue_length(false);
    }

    template <typename Pred>
    bool wait_until(Pred&& pred, std::chrono::seconds const within)
    {
        auto const deadline = std::chrono::steady_clock::now() + within;
        while (!pred())
        {
            if (std::chrono::steady_clock::now() > deadline)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return true;
    }

    // How often each parcel has arrived at the node: empty if it doesn't
    // answer in time.
    std::vector<int> get_marks(
        hpx::id_type const& node, std::chrono::seconds const within)
    {
        hpx::future<std::vector<int>> marks =
            hpx::async(come_and_go_marks_action(), node);
        if (marks.wait_for(within) != hpx::future_status::ready)
            return {};
        return marks.get();
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    fs::path worker_exe = fs::path(hpx::util::find_prefix()) / "bin" /
        "blackhole_come_and_go_worker" HPX_EXECUTABLE_EXTENSION;
    if (vm.contains("launch"))
        worker_exe = vm["launch"].as<std::string>();
    HPX_TEST_EQ(hpx::get_config_entry("hpx.parcel.blackhole.nodes", ""), "1");
    HPX_TEST_EQ(
        hpx::get_config_entry("hpx.parcel.blackhole.peer_timeout", ""), "5");

    constexpr std::chrono::seconds soon(10);
    constexpr std::chrono::seconds drop(30);

    // 1. the node joins
    process::child worker = process::launch_connecting_locality(
        fs::to_string(worker_exe), come_and_go_worker_arguments(0));
    hpx::id_type const node = worker.locality(hpx::launch::sync);
    HPX_TEST(node);
    HPX_TEST(wait_for_link(hpx::find_here(), 0, true, soon));
    HPX_TEST(wait_for_link(node, host, true, soon));

    // 2. the node is stopped. How many messages the parcelport takes before the
    // next one stays queued depends on its settings: one, or one for each
    // connection.
    auto const pid =
        static_cast<pid_t>(hpx::async(come_and_go_pid_action(), node).get());
    HPX_TEST_EQ(::kill(pid, SIGSTOP), 0);
    // it has really stopped then, and doesn't read the first message anymore
    hpx::this_thread::sleep_for(std::chrono::milliseconds(200));

    constexpr std::size_t large = 1000000;    // more than all pages
    constexpr std::size_t num_small = 20;
    std::vector<std::shared_ptr<outcome>> parcels;
    bool taken = true;
    while (taken && parcels.size() != 10)
    {
        parcels.push_back(send_mark(node, parcels.size(), large));
        hpx::this_thread::sleep_for(std::chrono::milliseconds(100));

        // Each parcel may be in the queue for a moment. The first one is always
        // taken, a later one that is still there after a second is stuck.
        // Usually, all of this takes less than two seconds. If it takes longer
        // than peer_timeout, the check of come_and_go_reaches below fails.
        taken = wait_until([] { return num_queued() == 0; },
            std::chrono::seconds(parcels.size() == 1 ? 3 : 1));
    }

    // the last one is queued, those before are being written
    std::size_t const first_queued = parcels.size() - 1;
    HPX_TEST_LT(std::size_t(0), first_queued);
    for (std::size_t i = 0; i != num_small; ++i)
        parcels.push_back(send_mark(node, parcels.size(), 16));

    std::size_t const queued = parcels.size() - first_queued;
    HPX_TEST_LTE(static_cast<std::int64_t>(queued), num_queued());
    HPX_TEST(come_and_go_reaches(0));    // not dropped yet

    // 3. the host drops the node
    HPX_TEST(wait_for_link(hpx::find_here(), 0, false, drop));

    // 4. the node goes on, and learns that it was dropped (see
    // blackhole_false_alarm)
    HPX_TEST_EQ(::kill(pid, SIGCONT), 0);
    hpx::this_thread::sleep_for(std::chrono::milliseconds(500));
    bool const learned = wait_for_link(node, host, false, soon);
    HPX_TEST(learned);

    // If the node doesn't answer, the test has failed: end the node, it would
    // keep its file locked for the next run, and this process. hpx::finalize
    // doesn't return without the node.
    auto const give_up = [&worker] {
        worker.terminate(hpx::launch::sync);
        std::_Exit(hpx::util::report_errors());
    };
    if (!learned)
        give_up();

    // each parcel has been sent or has failed
    HPX_TEST(wait_until(
        [&] {
            for (auto const& p : parcels)
            {
                if (p->sent.load(std::memory_order_relaxed) +
                        p->failed.load(std::memory_order_relaxed) ==
                    0)
                {
                    return false;
                }
            }
            return true;
        },
        drop));

    // The actions of all parcels that were sent run at the node at some point.
    // Wait a little longer then: none may run twice.
    HPX_TEST(wait_until(
        [&] {
            std::vector<int> const marks = get_marks(node, soon);
            if (marks.empty())
                return false;
            for (std::size_t i = first_queued; i != parcels.size(); ++i)
            {
                if (marks[i] == 0)
                    return false;
            }
            return true;
        },
        soon));
    hpx::this_thread::sleep_for(std::chrono::milliseconds(500));

    std::vector<int> const marks = get_marks(node, soon);
    HPX_TEST(!marks.empty());
    if (marks.empty())
        give_up();

    for (std::size_t i = 0; i != parcels.size(); ++i)
    {
        int const arrives = i < first_queued ? 0 : 1;
        HPX_TEST_EQ(marks[i], arrives);
        HPX_TEST_EQ(parcels[i]->sent.load(std::memory_order_relaxed), arrives);
        HPX_TEST_EQ(
            parcels[i]->failed.load(std::memory_order_relaxed), 1 - arrives);
    }
    std::cout << "4. " << first_queued << " messages were being written, "
              << queued << " parcels were queued" << std::endl;

    // 5. the node leaves in order
    hpx::post<come_and_go_leave_action>(node);
    HPX_TEST_EQ(worker.wait_for_exit(hpx::launch::sync), 0);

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
