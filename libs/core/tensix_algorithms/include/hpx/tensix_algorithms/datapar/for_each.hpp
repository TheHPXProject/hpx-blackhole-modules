//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/for_each.hpp
///
/// The datapar loop of hpx::for_each for the Tensix cores: plain C++ on the
/// tile pack, compiled into a Tensix program, with no header of HPX. HPX's
/// algorithm stays on the CPU and hands each core its chunk; this loop runs
/// the function object over the chunk, as HPX's own datapar loop does on the
/// CPU: f gets each pack as an lvalue, and the pack is stored back.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>

namespace tensix::experimental::datapar {

    namespace detail {

        // one element: a pack of one lane, stored by TRISC2 only
        template <typename T, typename F>
        void for_each_step1(T*& first, F& f)
        {
            simd<T, simd_abi::scalar> v(first, element_aligned_tag{});
            f(v);
            v.copy_to(first, element_aligned_tag{});
            ++first;
        }

        // one tile; the pack dies at the end, which closes the dest section
        template <typename T, typename F>
        void for_each_stepv(T*& first, F& f)
        {
            using tile = simd<T, simd_abi::tile>;
            tile v(first, vector_aligned_tag{});
            f(v);
            v.copy_to(first, vector_aligned_tag{});
            first += tile::size();
        }

        // the first n elements of a tile (the last ones of the range): only
        // they are stored back
        template <typename T, typename F>
        void for_each_stepn(T*& first, std::size_t const n, F& f)
        {
            simd<T, simd_abi::tile> v(first, n, vector_aligned_tag{});
            f(v);
            v.copy_to_n(first, n);
            first += n;
        }
    }    // namespace detail

    /// Calls f for every element of [first, first + count), as packs: single
    /// elements until first is aligned for a tile (at most 3 floats), whole
    /// tiles, then one tile of the rest, of which only the elements of the
    /// range are stored. f takes each pack by reference and may change it;
    /// the pack is stored back. Returns first + count, as HPX's loop does.
    template <typename T, typename F>
    T* for_each_n(T* first, std::size_t count, F&& f)
    {
        using tile = simd<T, simd_abi::tile>;
        constexpr std::size_t size = tile::size();

        for (/**/; count != 0 && !detail::is_tile_aligned(first); --count)
        {
            detail::for_each_step1(first, f);
        }

        for (/**/; count >= size; count -= size)
        {
            detail::for_each_stepv(first, f);
        }

        if (count != 0)
        {
            detail::for_each_stepn(first, count, f);
        }

        return first;
    }

    /// The same for [first, last)
    template <typename T, typename F>
    T* for_each(T* first, T* last, F&& f)
    {
        return datapar::for_each_n(
            first, static_cast<std::size_t>(last - first), f);
    }
}    // namespace tensix::experimental::datapar
