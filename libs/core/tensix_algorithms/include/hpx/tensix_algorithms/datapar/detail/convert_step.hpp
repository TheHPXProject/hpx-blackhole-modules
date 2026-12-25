//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>

namespace tensix::experimental::datapar::detail {

    // f of the packs of the next elements of all ranges. The packs of the
    // inputs die here, before the caller goes on with the result.
    template <typename Abi, typename Flag, typename F, typename T>
    auto convert_step(Flag flag, F& f, T const*& first)
    {
        simd<T, Abi> const v(first, flag);
        first += v.size();
        return f(v);
    }

    template <typename Abi, typename Flag, typename F, typename T1, typename T2>
    auto convert_step(Flag flag, F& f, T1 const*& first1, T2 const*& first2)
    {
        simd<T1, Abi> const v1(first1, flag);
        simd<T2, Abi> const v2(first2, flag);
        first1 += v1.size();
        first2 += v2.size();
        return f(v1, v2);
    }

    // the same with the first n elements of each range, for the last tile:
    // the other lanes of the packs are unspecified (see valid_lanes)
    template <typename F, typename T>
    auto convert_step_n(std::size_t const n, F& f, T const*& first)
    {
        simd<T, simd_abi::tile> const v(first, n, vector_aligned_tag{});
        first += n;
        return f(v);
    }

    template <typename F, typename T1, typename T2>
    auto convert_step_n(
        std::size_t const n, F& f, T1 const*& first1, T2 const*& first2)
    {
        simd<T1, simd_abi::tile> const v1(first1, n, vector_aligned_tag{});
        simd<T2, simd_abi::tile> const v2(first2, n, vector_aligned_tag{});
        first1 += n;
        first2 += n;
        return f(v1, v2);
    }
}    // namespace tensix::experimental::datapar::detail
