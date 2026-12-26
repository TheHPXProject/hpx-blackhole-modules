//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The worker of blackhole_abort_detection: a node that connects to the host,
// starts its supervision as a locality started by AccretiX does (it watches
// the host only, the host joins it in turn), and waits until it is asked to
// leave, or is killed.

#include <hpx/config.hpp>

#include "blackhole_abort_detection.hpp"

#include <chrono>
#include <cstdint>

int hpx_main()
{
    // A node that loses another node mustn't end for it.
    hpx::get_config().tolerate_node_faults(true);

    hpx::supervision::registry const registry =
        hpx::supervision::init(hpx::launch::sync,
            hpx::supervision::init_params{
                .discovery = hpx::supervision::discovery_policy::only(
                    {hpx::find_root_locality()})});
    std::uint64_t const epoch =
        hpx::supervision::query_state(hpx::launch::sync, registry).epoch;
    hpx::supervision::publish_event(
        hpx::launch::sync, registry, hpx::supervision::event::running, epoch);

    while (!come_and_go_leave_requested.load(std::memory_order_relaxed))
    {
        hpx::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    hpx::supervision::finalize();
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

    return hpx::init(argc, argv, params);
}
