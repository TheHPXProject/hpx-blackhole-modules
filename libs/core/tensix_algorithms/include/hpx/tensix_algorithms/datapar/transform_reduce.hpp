//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/transform_reduce.hpp
///
/// The datapar loops of hpx::transform_reduce for the Tensix cores, with one
/// and with two inputs: plain C++ on the tile pack, compiled into a Tensix
/// program, with no header of HPX. They convert the packs of the inputs as
/// transform does, and combine the results as reduce does: in one accumulator
/// tile, which is reduced to a value once at the end (see reduce.hpp).
///
/// The accumulator keeps one of the 4 tiles of Dst. With two inputs convert
/// has one tile left for its result, with one input two; the inputs are gone
/// before op runs. An operator with a temporary operand reuses its tile, so
/// (a + b) * 0.5f needs one tile. (a - b) * (a - b) needs two; with a named
/// pack, auto d = a - b; d *= d; return d;, it needs one. The program stops if
/// the tiles don't suffice.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>
#include <functional>

namespace tensix::experimental::datapar {

    namespace detail {

        // The converted pack of the next elements of all ranges. The packs of
        // the inputs die here, before the caller combines the result.
        template <typename Abi, typename Flag, typename Convert, typename T>
        auto convert_step(Flag flag, Convert& convert, T const*& first)
        {
            simd<T, Abi> const v(first, flag);
            first += v.size();
            return convert(v);
        }

        template <typename Abi, typename Flag, typename Convert, typename T1,
            typename T2>
        auto convert_step(
            Flag flag, Convert& convert, T1 const*& first1, T2 const*& first2)
        {
            simd<T1, Abi> const v1(first1, flag);
            simd<T2, Abi> const v2(first2, flag);
            first1 += v1.size();
            first2 += v2.size();
            return convert(v1, v2);
        }

        // Tiles only if all other ranges are aligned for a tile where the first
        // one is.
        template <typename T, typename Op, typename Convert, typename T1,
            typename... Ts>
        T transform_reduce_loop(std::size_t count, T init, Op& op,
            Convert& convert, T1 const* first, Ts const*... others)
        {
            using tile = simd<T, simd_abi::tile>;
            constexpr std::size_t size = tile::size();

            auto const step1 = [&] {
                T const value = convert_step<simd_abi::scalar>(
                    element_aligned_tag{}, convert, first, others...);
                init = op(init, value);
            };
            auto const stepv = [&] {
                return convert_step<simd_abi::tile>(
                    vector_aligned_tag{}, convert, first, others...);
            };

            for (/**/; count != 0 && !is_tile_aligned(first); --count)
            {
                step1();
            }

            if (count >= size && (is_tile_aligned(others) && ...))
            {
                auto const pack_op = pack_operation<T>(op);
                tile acc = stepv();
                for (count -= size; count >= size; count -= size)
                {
                    acc = pack_op(acc, stepv());
                }

                init = op(init, tensix::experimental::reduce(acc, op));
            }

            for (/**/; count != 0; --count)
            {
                step1();
            }

            return init;
        }
    }    // namespace detail

    /// Combines init and convert(pack) for every element of
    /// [first, first + count) with op, which takes two values and two tiles
    /// alike and has to be associative and commutative (see reduce_n).
    template <typename T1, typename T, typename Op, typename Convert>
    T transform_reduce_n(
        T1 const* first, std::size_t count, T init, Op op, Convert convert)
    {
        auto pack_convert = pack_operation<T1>(convert);
        return detail::transform_reduce_loop(
            count, init, op, pack_convert, first);
    }

    /// The same with two inputs: convert(pack1, pack2) for every pair of
    /// elements of [first1, first1 + count) and [first2, first2 + count); by
    /// default the sum of the products. Whole tiles only where first2 is
    /// aligned for a tile when first1 is, elsewhere every pair is done alone.
    template <typename T1, typename T2, typename T, typename Op = std::plus<>,
        typename Convert = std::multiplies<>>
    T transform_reduce_n(T1 const* first1, std::size_t count, T2 const* first2,
        T init, Op op = {}, Convert convert = {})
    {
        auto pack_convert = pack_operation<T1>(convert);
        return detail::transform_reduce_loop(
            count, init, op, pack_convert, first1, first2);
    }

    /// The same for [first, last)
    template <typename T1, typename T, typename Op, typename Convert>
    T transform_reduce(
        T1 const* first, T1 const* last, T init, Op op, Convert convert)
    {
        return datapar::transform_reduce_n(
            first, static_cast<std::size_t>(last - first), init, op, convert);
    }

    /// The same for [first1, last1) and the range at first2
    template <typename T1, typename T2, typename T, typename Op = std::plus<>,
        typename Convert = std::multiplies<>>
    T transform_reduce(T1 const* first1, T1 const* last1, T2 const* first2,
        T init, Op op = {}, Convert convert = {})
    {
        return datapar::transform_reduce_n(first1,
            static_cast<std::size_t>(last1 - first1), first2, init, op,
            convert);
    }
}    // namespace tensix::experimental::datapar
