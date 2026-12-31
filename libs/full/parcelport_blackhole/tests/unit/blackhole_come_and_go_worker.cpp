//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A node of the test blackhole_come_and_go: a locality that connects to the
// running test (the host), joins the other peers of the Blackhole parcelport
// on its node number (--rank), answers their calls and calls them as the test
// says, and leaves (hpx::disconnect) once the test asks it to. The test may
// also kill it instead, or have it give up on a message while it leaves.

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <system_error>
#include <thread>
#include <vector>

#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

    // What the write handler of the message that is given up was called with:
    // the parcelport reports timed_out for one that it gave up on while it
    // stopped (see parcelport_impl::flush_parcels_for_shutdown in HPX).
    // Relaxed accesses suffice: this publishes no other data.
    enum class outcome
    {
        pending,
        sent,
        given_up,
        other_error
    };
    std::atomic<outcome> message{outcome::pending};

    // lets the stopped peer go on, joined in main
    std::thread continue_peer;

    // Starts a process that lets the given one go on after 15 seconds, in case
    // this one ends before it does so itself: nobody else could, if the
    // stopped process is the test. The other threads don't exist in the new
    // process, so it calls only functions that are safe after a fork.
    pid_t start_helper(pid_t const pid)
    {
        pid_t const helper = ::fork();
        if (helper == 0)
        {
            ::sleep(15);
            ::kill(pid, SIGCONT);
            ::_exit(0);
        }
        HPX_TEST_LT(0, helper);
        return helper;
    }

    // Stops the process of the peer, and sends it a message that doesn't fit
    // into the pages of its mailbox: the parcelport gives up on it halfway
    // once flush_timeout is over. The peer goes on right after that, long
    // before its heartbeat has stood still for peer_timeout.
    //
    // That a part of the message was sent can't be seen here. The test shows
    // it: without the message's end being told (mailbox_array::close), this
    // process doesn't end.
    //
    // This is an exit function of the runtime: this locality has told all
    // others that it leaves by then (which needs the peer if that is the AGAS
    // locality), and its parcelports haven't been stopped yet.
    void send_and_give_up()
    {
        auto const pid = static_cast<pid_t>(come_and_go_given_up_pid);
        pid_t const helper = start_helper(pid);
        HPX_TEST_EQ(::kill(pid, SIGSTOP), 0);

        // not after a fixed time: on a busy machine, the peer could go on
        // before the message is given up, and read all of it
        continue_peer = std::thread([pid, helper] {
            for (int i = 0; i != 1000 &&
                message.load(std::memory_order_relaxed) == outcome::pending;
                ++i)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            HPX_TEST_EQ(::kill(pid, SIGCONT), 0);

            // It has inherited the lock of this node's file: the next run of
            // the node needs that.
            if (helper > 0)
            {
                ::kill(helper, SIGKILL);
                ::waitpid(helper, nullptr, 0);
            }
        });

        // the peer has really stopped then, and doesn't read the message
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        hpx::post_cb<come_and_go_mark_action>(
            come_and_go_given_up_peer,
            [](std::error_code const& ec, hpx::parcelset::parcel const&) {
                message.store(!ec                  ? outcome::sent :
                        ec == std::errc::timed_out ? outcome::given_up :
                                                     outcome::other_error,
                    std::memory_order_relaxed);
            },
            0, std::vector<std::uint32_t>(1000000, 1));
    }
}    // namespace

int hpx_main()
{
    bool give_up = false;
    while (!give_up &&
        !come_and_go_leave_requested.load(std::memory_order_relaxed))
    {
        hpx::this_thread::sleep_for(std::chrono::milliseconds(10));
        give_up = come_and_go_give_up_requested.load(std::memory_order_acquire);
    }

    if (give_up)
        hpx::get_runtime().on_exit(&send_and_give_up);

    hpx::disconnect();
    return 0;
}

int main(int argc, char* argv[])
{
    hpx::init_params params;
    hpx::program_options::options_description desc;
    come_and_go_configure(argc, argv, params, desc);

    // hpx_main runs on this locality as well, though it isn't the console
    params.cfg.emplace_back("hpx.run_hpx_main!=1");

    // connect to the running application
    params.mode = hpx::runtime_mode::connect;

    // the checks of the calls the test had this one make, see call_peers
    int const result = hpx::init(argc, argv, params);

    if (continue_peer.joinable())
    {
        continue_peer.join();
        HPX_TEST(message.load(std::memory_order_relaxed) == outcome::given_up);
    }
    return result != 0 ? result : hpx::util::report_errors();
}
