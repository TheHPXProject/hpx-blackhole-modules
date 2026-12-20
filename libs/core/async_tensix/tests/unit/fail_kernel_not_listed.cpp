//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Must not compile: the namespace listed has a kernel list, and not_listed
// isn't in it, so its program can't run it

#include <hpx/modules/async_tensix.hpp>

#include "../common/test_kernel_list.hpp"

int main()
{
    hpx::tensix::experimental::tensix_device.sync_execute(
        listed::not_listed{1});
    return 0;
}
