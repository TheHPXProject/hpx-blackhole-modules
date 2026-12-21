//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The number of the card's node this runs on. Without an argument, this has to
// be a machine that isn't a node of a card, as in CI: card_node() throws there.
// On a node, as root, the argument is the expected number:
//
//   tensix_card_node_test <0 to 3>

#include <hpx/async_tensix/device_memory.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/testing.hpp>

#include <string>

namespace tensix = hpx::tensix::experimental;

int main(int argc, char* argv[])
{
    if (argc == 2 &&
        std::string(argv[1]).find_first_not_of("0123") == std::string::npos)
    {
        HPX_TEST_EQ(std::to_string(tensix::card_node()), std::string(argv[1]));
        return hpx::util::report_errors();
    }

    // Refused without opening /dev/mem, so also for root
    hpx::error error = hpx::error::success;
    try
    {
        tensix::card_node();
    }
    catch (hpx::exception const& e)
    {
        error = e.get_error();
    }
    HPX_TEST_EQ(error, hpx::error::kernel_error);

    return hpx::util::report_errors();
}
