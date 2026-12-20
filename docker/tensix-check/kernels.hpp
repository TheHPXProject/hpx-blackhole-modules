//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A kernel for the CPU and the Tensix cores, from one source: plain C++,
// float without division, and no library

#pragma once

#include <cstdint>

namespace check {

    // a * x + b, n times
    struct scale
    {
        float a;
        float b;
        float x;
        std::uint32_t n;

        float operator()() const
        {
            float y = x;
            for (std::uint32_t i = 0; i != n; ++i)
                y = a * y + b;
            return y;
        }
    };
}    // namespace check
