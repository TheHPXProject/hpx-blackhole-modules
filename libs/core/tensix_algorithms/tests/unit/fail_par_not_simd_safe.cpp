//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Must not compile: hpx::transform with par on the tiles, with a function
// object that isn't marked as taking packs (hpx::traits::is_simd_safe)

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/tensix_algorithms.hpp>
#include <hpx/tensix_algorithms/datapar_algorithms.hpp>

#include "datapar_algorithms.hpp"

namespace ht = hpx::tensix::experimental;

int main()
{
    using vector = hpx::compute::vector<float, ht::block_allocator<float>>;
    auto const policy = hpx::execution::par.on(ht::tensix_device);
    vector in(10, ht::block_allocator<float>(policy));
    vector out(10, ht::block_allocator<float>(policy));
    hpx::transform(policy, in.begin(), in.end(), out.begin(),
        app::scale_shift{2.0f, 1.0f});
    return 0;
}
