//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Kernels with a kernel list (HPX_TENSIX_KERNELS): the program is made of the
// list with add_hpx_tensix_program(... NAMESPACE listed), and tensix_executor
// finds the same list for the kernels it is given. Plain C++, compiled for
// both sides.

#pragma once

#include <hpx/async_tensix/kernel/kernel_list.hpp>

#include <cstdint>

namespace listed {

    namespace tensix = hpx::tensix::experimental;

    struct two_values
    {
        float sum;
        std::uint32_t count;
    };

    // a kernel written as a function object: its members are the arguments
    struct sum_below
    {
        std::uint32_t n;

        std::uint32_t operator()() const
        {
            std::uint32_t sum = 0;
            for (std::uint32_t i = 0; i != n; ++i)
                sum += i;
            return sum;
        }
    };

    // the instances of a template are entries of their own
    template <std::uint32_t Factor>
    struct times
    {
        std::uint32_t value;

        std::uint32_t operator()() const
        {
            return value * Factor;
        }
    };

    // lambdas without captures, called with arguments through their entries
    // call<f, Args...>
    inline constexpr auto twice = [](std::uint32_t x) { return x + x; };

    inline constexpr auto weighted = [](std::uint32_t a, std::uint32_t b,
                                         float w) {
        return two_values{w * static_cast<float>(a + b), 2};
    };

    inline constexpr auto seven = [] { return std::uint32_t(7); };

    // a generic lambda with two entries: the argument types choose one
    inline constexpr auto doubled = [](auto x) { return x + x; };

    // for the parallel algorithms, with the pointers of the Tensix core
    template <typename Pointer>
    struct set_index
    {
        Pointer data;
        std::uint32_t base;

        void operator()(std::uint32_t i) const
        {
            data[i] = base + i;
        }
    };

    // not in the list: tensix_executor refuses it, see
    // fail_kernel_not_listed.cpp
    struct not_listed
    {
        std::uint32_t value;

        std::uint32_t operator()() const
        {
            return value;
        }
    };

    HPX_TENSIX_KERNELS(sum_below, times<2>, times<3>,
        tensix::call<twice, std::uint32_t>,
        tensix::call<weighted, std::uint32_t, std::uint32_t, float>,
        tensix::call<seven>, tensix::call<doubled, std::uint32_t>,
        tensix::call<doubled, float>,
        tensix::algorithm<set_index<tensix::block_ptr<std::uint32_t>>>);
}    // namespace listed
