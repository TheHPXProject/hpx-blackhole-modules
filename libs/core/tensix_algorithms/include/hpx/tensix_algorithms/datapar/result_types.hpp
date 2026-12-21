//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/result_types.hpp
///
/// What the datapar loops for the Tensix cores return: ends of and positions in
/// their ranges, as hpx::parallel::util's result types of the same names hold
/// them.

#pragma once

namespace tensix::experimental::datapar {

    /// The end of the input and the end of the output
    template <typename I, typename O>
    struct in_out_result
    {
        I in;
        O out;
    };

    /// Positions in the two inputs
    template <typename I1, typename I2>
    struct in_in_result
    {
        I1 in1;
        I2 in2;
    };

    /// The ends of the two inputs and the end of the output
    template <typename I1, typename I2, typename O>
    struct in_in_out_result
    {
        I1 in1;
        I2 in2;
        O out;
    };

    /// The smallest and the largest
    template <typename T>
    struct min_max_result
    {
        T min;
        T max;
    };
}    // namespace tensix::experimental::datapar
