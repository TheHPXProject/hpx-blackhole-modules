//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A node of the test blackhole_come_and_go: a locality that connects to the
// running test (the host), joins the other peers of the Blackhole parcelport
// on its node number (--rank), answers their calls and calls them as the test
// says, and leaves (hpx::disconnect) once the test asks it to. The test may
// also kill it instead.

#include <hpx/config.hpp>

#include "blackhole_come_and_go.hpp"

#include <chrono>

int hpx_main()
{
    while (!come_and_go_leave_requested.load(std::memory_order_relaxed))
    {
        hpx::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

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
    return result != 0 ? result : hpx::util::report_errors();
}
