//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The function objects of datapar_algorithms.cpp and the chunk kernels that
// run them on the compute processors of a Tensix core

#pragma once

#include <hpx/async_tensix/kernel/kernel_list.hpp>
#include <hpx/tensix_algorithms/datapar/chunks.hpp>

#include <cstdint>
#include <functional>

namespace app {

    // x * scale + shift, on elements and on tile packs
    struct scale_shift
    {
        float scale, shift;

        template <typename V>
        V operator()(V const& v) const
        {
            return v * scale + shift;
        }
    };

    // x * y + shift
    struct multiply_add
    {
        float shift;

        template <typename V>
        V operator()(V const& x, V const& y) const
        {
            return x * y + shift;
        }
    };

    // x = x * factor + 1, in place
    struct scale_in_place
    {
        float factor;

        template <typename V>
        void operator()(V& v) const
        {
            v = v * factor + 1.0f;
        }
    };

    // x > bound, on elements and on tile packs (a mask)
    struct larger_than
    {
        float bound;

        template <typename V>
        auto operator()(V const& v) const
        {
            return v > bound;
        }
    };

    namespace datapar = ::tensix::experimental::datapar;

    HPX_TENSIX_KERNELS(datapar::copy_chunk<float>, datapar::count_chunk<float>,
        datapar::count_if_chunk<float, larger_than>, datapar::fill_chunk<float>,
        datapar::for_each_chunk<float, scale_in_place>,
        datapar::transform_chunk<float, float, scale_shift>,
        datapar::reduce_chunk<float, std::plus<>>,
        datapar::transform_reduce_chunk<float, float, std::plus<>, scale_shift>,
        datapar::transform_reduce2_chunk<float, float, float, std::plus<>,
            std::multiplies<>>,
        datapar::transform2_chunk<float, float, float, multiply_add>,
        datapar::replace_chunk<float>,
        datapar::replace_if_chunk<float, larger_than>,
        datapar::replace_copy_chunk<float, float>,
        datapar::replace_copy_if_chunk<float, float, larger_than>);
}    // namespace app
