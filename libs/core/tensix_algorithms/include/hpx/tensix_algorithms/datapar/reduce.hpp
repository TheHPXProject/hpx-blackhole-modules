//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/reduce.hpp
///
/// The datapar loop of hpx::reduce for the Tensix cores: plain C++ on the tile
/// pack, compiled into a Tensix program, with no header of HPX.
///
/// HPX's datapar loop on the CPU reduces every pack to one value as it goes.
/// On a Tensix core the lanes of a tile are reachable only by the math
/// processor, lane by lane, so this loop combines the tiles element-wise into
/// one accumulator tile, op(acc, tile), and reduces that once at the end:
/// reduce(acc, op) of the tile pack, an SFPU reduction for std::plus<>, lane
/// by lane for other operations. The elements before the first aligned tile
/// are combined one by one, on all three processors; those after the last
/// whole tile are one more tile, of which the lanes past the range keep the
/// accumulator (see valid_lanes of the tile pack).
/// The order of the operations differs from HPX's loop, as HPX's reduce
/// allows: op has to be associative and commutative.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>
#include <functional>

namespace tensix::experimental::datapar {

    namespace detail {

        // Combines the elements of [first, first + count) with op, and with
        // init if has_init, else starting with the first of them (count isn't
        // 0 then): the first aligned tile starts the accumulator tile, so a
        // range that begins at a tile has no elements one by one before it.
        // The elements after the last whole tile are one more tile, of which
        // the lanes past the range keep the accumulator. Without whole tiles
        // they are reduced as a tile if op has a kernel, else one by one,
        // which is cheaper than op on the lanes of a tile.
        template <typename T, typename Op>
        T reduce_loop(T const* first, std::size_t count, T init,
            bool const has_init, Op& op)
        {
            using tile = simd<T, simd_abi::tile>;
            constexpr std::size_t size = tile::size();

            bool started = has_init;
            auto const combine = [&](T const value) {
                init = started ? op(init, value) : value;
                started = true;
            };

            for (/**/; count != 0 && !is_tile_aligned(first); --count)
            {
                combine(*first++);
            }

            if (count >= size)
            {
                auto const pack_op = pack_operation<T>(op);
                tile acc(first, vector_aligned_tag{});
                first += size;
                count -= size;

                for (/**/; count >= size; count -= size)
                {
                    acc = pack_op(acc, tile(first, vector_aligned_tag{}));
                    first += size;
                }

                if (count != 0)
                {
                    // one statement each: the tiles that live at once fit
                    // into the four of Dst
                    tile const last =
                        pack_op(acc, tile(first, count, vector_aligned_tag{}));
                    acc = choose_first_lanes(count, last, acc);
                    first += count;
                    count = 0;
                }

                combine(tensix::experimental::reduce(acc, op));
            }
            else if constexpr (has_reduce_kernel_v<Op, T>)
            {
                if (count != 0)
                {
                    combine(reduce_lanes(
                        tile(first, count, vector_aligned_tag{}), count, op));
                    first += count;
                    count = 0;
                }
            }

            for (/**/; count != 0; --count)
            {
                combine(*first++);
            }

            return init;
        }
    }    // namespace detail

    /// Combines init and every element of [first, first + count) with op,
    /// which takes two values and two tiles alike (std::plus<> by default). The
    /// SFPU reduces the last tile for std::plus, std::multiplies, minimum and
    /// maximum (tensix::experimental); any other op is called for every lane.
    /// The accumulator tile, the tile of a step and op's result take three of
    /// the four tiles of Dst; op should take its arguments by const reference.
    template <typename T, typename Op = std::plus<>>
    T reduce_n(T const* first, std::size_t count, T init, Op op = {})
    {
        return detail::reduce_loop(first, count, init, true, op);
    }

    /// The same without an initial value, starting with the first element
    /// (count must not be 0), as HPX's chunks do. Cheaper than
    /// reduce_n(first + 1, count - 1, *first, op) where first is aligned for
    /// a tile: that would combine the 1,023 elements before the next tile one
    /// by one.
    template <typename T, typename Op = std::plus<>>
    T reduce_first_n(T const* first, std::size_t count, Op op = {})
    {
        return detail::reduce_loop(first, count, T(), false, op);
    }

    /// The same for [first, last)
    template <typename T, typename Op = std::plus<>>
    T reduce(T const* first, T const* last, T init, Op op = {})
    {
        return datapar::reduce_n(
            first, static_cast<std::size_t>(last - first), init, op);
    }
}    // namespace tensix::experimental::datapar
