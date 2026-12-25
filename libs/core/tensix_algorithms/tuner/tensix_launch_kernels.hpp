//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The chunk kernel of tensix_launch_costs, for the compute processors of the
// Tensix cores: the loop it times is hpx::copy.

#pragma once

#include <hpx/async_tensix/kernel/kernel_list.hpp>
#include <hpx/tensix_algorithms/datapar/chunks.hpp>

namespace tensix_launch {

    namespace datapar = ::tensix::experimental::datapar;

    HPX_TENSIX_KERNELS(datapar::copy_chunk<float>);
}    // namespace tensix_launch
