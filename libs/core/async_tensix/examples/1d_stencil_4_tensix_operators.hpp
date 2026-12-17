//  Copyright (c) 2014-2026 Hartmut Kaiser
//  Copyright (c) 2014 Patricia Grubel
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The operators of 1d_stencil_4_tensix, for the application and for the program
// on the Tensix cores. They are plain C++: the types of the pointers are template
// arguments.

#pragma once

#include <cstdint>

// Tensix cores have no double, and 32 bit addresses
using real = float;
using index_type = std::int32_t;

///////////////////////////////////////////////////////////////////////////////
// The initial values of a partition, run for each of its elements
template <typename Pointer>
struct initial_value_operator
{
    Pointer data;
    real base;

    void operator()(index_type i) const
    {
        data[i] = base + real(i);
    }
};

///////////////////////////////////////////////////////////////////////////////
// Our operator, run for each element of a partition. A partition has room for
// the last element of its left neighbor at the index -1, and for the first one
// of its right neighbor after its own elements.
template <typename ConstPointer, typename Pointer>
struct heat_operator
{
    ConstPointer middle;
    Pointer next;
    real factor;    // k * dt / (dx * dx)

    void operator()(index_type i) const
    {
        next[i] = middle[i] +
            factor * (middle[i - 1] - 2 * middle[i] + middle[i + 1]);
    }
};
