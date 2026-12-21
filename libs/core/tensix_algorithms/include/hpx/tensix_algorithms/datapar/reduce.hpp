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
/// and after the last one are combined one by one, on all three processors.
/// The order of the operations differs from HPX's loop, as HPX's reduce
/// allows: op has to be associative and commutative.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>
#include <functional>

namespace tensix::experimental::datapar {

    /// Combines init and every element of [first, first + count) with op,
    /// which takes two values and two tiles alike (std::plus<> by default). The
    /// SFPU reduces the last tile for std::plus, std::multiplies, minimum and
    /// maximum (tensix::experimental); any other op is called for every lane.
    /// The accumulator tile, the tile of a step and op's result take three of
    /// the four tiles of Dst; op should take its arguments by const reference.
    template <typename T, typename Op = std::plus<>>
    T reduce_n(T const* first, std::size_t count, T init, Op op = {})
    {
        using tile = simd<T, simd_abi::tile>;
        constexpr std::size_t size = tile::size();

        for (/**/; count != 0 && !detail::is_tile_aligned(first); --count)
        {
            init = op(init, *first++);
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

            init = op(init, tensix::experimental::reduce(acc, op));
        }

        for (/**/; count != 0; --count)
        {
            init = op(init, *first++);
        }

        return init;
    }

    /// The same for [first, last)
    template <typename T, typename Op = std::plus<>>
    T reduce(T const* first, T const* last, T init, Op op = {})
    {
        return datapar::reduce_n(
            first, static_cast<std::size_t>(last - first), init, op);
    }
}    // namespace tensix::experimental::datapar
