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

#include <hpx/tensix_algorithms/datapar/detail/convert_step.hpp>
#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>
#include <functional>

namespace tensix::experimental::datapar {

    namespace detail {

        // Tiles only if all other ranges are aligned for a tile where the first
        // one is. With init if has_init, else starting with the first element
        // (count isn't 0 then), and the elements after the last whole tile as
        // one more tile, see reduce_loop.
        template <typename T, typename Op, typename Convert, typename T1,
            typename... Ts>
        T transform_reduce_loop(std::size_t count, T init, bool const has_init,
            Op& op, Convert& convert, T1 const* first, Ts const*... others)
        {
            using tile = simd<T, simd_abi::tile>;
            constexpr std::size_t size = tile::size();

            bool started = has_init;
            auto const combine = [&](T const value) {
                init = started ? op(init, value) : value;
                started = true;
            };
            auto const step1 = [&] {
                combine(convert_step<simd_abi::scalar>(
                    element_aligned_tag{}, convert, first, others...));
            };
            auto const stepv = [&] {
                return convert_step<simd_abi::tile>(
                    vector_aligned_tag{}, convert, first, others...);
            };

            for (/**/; count != 0 && !is_tile_aligned(first); --count)
            {
                step1();
            }

            bool const tiles = (is_tile_aligned(others) && ...);
            if (tiles && count >= size)
            {
                auto const pack_op = pack_operation<T>(op);
                tile acc = stepv();
                for (count -= size; count >= size; count -= size)
                {
                    acc = pack_op(acc, stepv());
                }

                if (count != 0)
                {
                    // one statement each: the tiles that live at once fit
                    // into the four of Dst
                    tile const last = pack_op(
                        acc, convert_step_n(count, convert, first, others...));
                    acc = choose_first_lanes(count, last, acc);
                    count = 0;
                }

                combine(tensix::experimental::reduce(acc, op));
            }
            else if constexpr (has_reduce_kernel_v<Op, T>)
            {
                if (tiles && count != 0)
                {
                    combine(reduce_lanes(
                        tile(convert_step_n(count, convert, first, others...)),
                        count, op));
                    count = 0;
                }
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
            count, init, true, op, pack_convert, first);
    }

    /// The same without an initial value, starting with convert of the first
    /// element (count must not be 0), as HPX's chunks do (see reduce_first_n)
    template <typename T, typename T1, typename Op, typename Convert>
    T transform_reduce_first_n(
        T1 const* first, std::size_t count, Op op, Convert convert)
    {
        auto pack_convert = pack_operation<T1>(convert);
        return detail::transform_reduce_loop(
            count, T(), false, op, pack_convert, first);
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
            count, init, true, op, pack_convert, first1, first2);
    }

    /// The same without an initial value, starting with the first pair (count
    /// must not be 0)
    template <typename T, typename T1, typename T2, typename Op = std::plus<>,
        typename Convert = std::multiplies<>>
    T transform_reduce_first_n(T1 const* first1, std::size_t count,
        T2 const* first2, Op op = {}, Convert convert = {})
    {
        auto pack_convert = pack_operation<T1>(convert);
        return detail::transform_reduce_loop(
            count, T(), false, op, pack_convert, first1, first2);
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
