//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/transform.hpp
///
/// The datapar loops of hpx::transform for the Tensix cores, with one and with
/// two inputs: plain C++ on the tile pack, compiled into a Tensix program,
/// with no header of HPX. As HPX's own datapar loops do on the CPU, f gets
/// each pack (of each input) and returns the pack that is stored.
///
/// A loop step has 4 tiles of Dst for its packs, and each pack, copies and
/// temporaries included, takes one until it is destroyed: f should take its
/// packs by const reference. An operator with a temporary operand reuses its
/// tile, so f(a, b) returning (a + b) * 0.5f needs three, and a * 2.0f +
/// b * 3.0f all four (the two inputs and two temporaries); with a and b taken
/// by value the latter would need six, and the program stops.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_algorithms/datapar/result_types.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>

namespace tensix::experimental::datapar {

    namespace detail {

        // f may return a pack or a reference to one that lives on, its
        // argument for example, which isn't copied then

        // one element: packs of one lane, stored by TRISC2 only
        template <typename T, typename U, typename F>
        void transform_step1(T const*& first, U*& dest, F& f)
        {
            simd<T, simd_abi::scalar> const v(first, element_aligned_tag{});
            auto const& r = f(v);
            r.copy_to(dest, element_aligned_tag{});
            ++first;
            ++dest;
        }

        template <typename T1, typename T2, typename U, typename F>
        void transform_step1(
            T1 const*& first1, T2 const*& first2, U*& dest, F& f)
        {
            simd<T1, simd_abi::scalar> const v1(first1, element_aligned_tag{});
            simd<T2, simd_abi::scalar> const v2(first2, element_aligned_tag{});
            auto const& r = f(v1, v2);
            r.copy_to(dest, element_aligned_tag{});
            ++first1;
            ++first2;
            ++dest;
        }

        // one tile of each range; the packs die at the end, which closes the
        // dest section
        template <typename T, typename U, typename F>
        void transform_stepv(T const*& first, U*& dest, F& f)
        {
            using tile = simd<T, simd_abi::tile>;
            tile const v(first, vector_aligned_tag{});
            auto const& r = f(v);
            r.copy_to(dest, vector_aligned_tag{});
            first += tile::size();
            dest += tile::size();
        }

        template <typename T1, typename T2, typename U, typename F>
        void transform_stepv(
            T1 const*& first1, T2 const*& first2, U*& dest, F& f)
        {
            using tile1 = simd<T1, simd_abi::tile>;
            using tile2 = simd<T2, simd_abi::tile>;
            tile1 const v1(first1, vector_aligned_tag{});
            tile2 const v2(first2, vector_aligned_tag{});
            auto const& r = f(v1, v2);
            r.copy_to(dest, vector_aligned_tag{});
            first1 += tile1::size();
            first2 += tile2::size();
            dest += tile1::size();
        }

        // the first n elements of a tile of each range (the last ones): only
        // they are stored to dest
        template <typename T, typename U, typename F>
        void transform_stepn(
            T const*& first, std::size_t const n, U*& dest, F& f)
        {
            simd<T, simd_abi::tile> const v(first, n, vector_aligned_tag{});
            auto const& r = f(v);
            r.copy_to_n(dest, n);
            first += n;
            dest += n;
        }

        template <typename T1, typename T2, typename U, typename F>
        void transform_stepn(T1 const*& first1, std::size_t const n,
            T2 const*& first2, U*& dest, F& f)
        {
            simd<T1, simd_abi::tile> const v1(first1, n, vector_aligned_tag{});
            simd<T2, simd_abi::tile> const v2(first2, n, vector_aligned_tag{});
            auto const& r = f(v1, v2);
            r.copy_to_n(dest, n);
            first1 += n;
            first2 += n;
            dest += n;
        }
    }    // namespace detail

    /// Stores f(pack) for every element of [first, first + count) to dest:
    /// single elements until first is aligned for a tile (at most 3 floats),
    /// whole tiles if dest is aligned as well, then one tile of the rest, of
    /// which only the elements of the range are stored. Where first and dest
    /// are aligned differently, every element is done alone: the unpacker and
    /// the packer take only aligned tiles.
    /// Returns the ends of both ranges, as HPX's loop does.
    template <typename T, typename U, typename F>
    in_out_result<T const*, U*> transform_n(
        T const* first, std::size_t count, U* dest, F&& f)
    {
        constexpr std::size_t size = simd<T, simd_abi::tile>::size();

        for (/**/; count != 0 && !detail::is_tile_aligned(first); --count)
        {
            detail::transform_step1(first, dest, f);
        }

        if (detail::is_tile_aligned(dest))
        {
            for (/**/; count >= size; count -= size)
            {
                detail::transform_stepv(first, dest, f);
            }

            if (count != 0)
            {
                detail::transform_stepn(first, count, dest, f);
                count = 0;
            }
        }

        for (/**/; count != 0; --count)
        {
            detail::transform_step1(first, dest, f);
        }

        return {first, dest};
    }

    /// The same with two inputs: stores f(pack1, pack2) for every pair of
    /// elements of [first1, first1 + count) and [first2, first2 + count) to
    /// dest. Whole tiles only where first2 and dest are aligned for a tile
    /// when first1 is.
    template <typename T1, typename T2, typename U, typename F>
    in_in_out_result<T1 const*, T2 const*, U*> transform_n(
        T1 const* first1, std::size_t count, T2 const* first2, U* dest, F&& f)
    {
        constexpr std::size_t size = simd<T1, simd_abi::tile>::size();

        for (/**/; count != 0 && !detail::is_tile_aligned(first1); --count)
        {
            detail::transform_step1(first1, first2, dest, f);
        }

        if (detail::is_tile_aligned(first2) && detail::is_tile_aligned(dest))
        {
            for (/**/; count >= size; count -= size)
            {
                detail::transform_stepv(first1, first2, dest, f);
            }

            if (count != 0)
            {
                detail::transform_stepn(first1, count, first2, dest, f);
                count = 0;
            }
        }

        for (/**/; count != 0; --count)
        {
            detail::transform_step1(first1, first2, dest, f);
        }

        return {first1, first2, dest};
    }

    /// The same for [first, last)
    template <typename T, typename U, typename F>
    in_out_result<T const*, U*> transform(
        T const* first, T const* last, U* dest, F&& f)
    {
        return datapar::transform_n(
            first, static_cast<std::size_t>(last - first), dest, f);
    }

    /// The same for [first1, last1) and the range at first2
    template <typename T1, typename T2, typename U, typename F>
    in_in_out_result<T1 const*, T2 const*, U*> transform(
        T1 const* first1, T1 const* last1, T2 const* first2, U* dest, F&& f)
    {
        return datapar::transform_n(
            first1, static_cast<std::size_t>(last1 - first1), first2, dest, f);
    }
}    // namespace tensix::experimental::datapar
