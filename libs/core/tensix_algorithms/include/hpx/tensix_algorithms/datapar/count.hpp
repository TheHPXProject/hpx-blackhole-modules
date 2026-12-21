//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/count.hpp
///
/// The datapar loops of hpx::count and hpx::count_if for the Tensix cores:
/// plain C++ on the tile pack, compiled into a Tensix program, with no header
/// of HPX. A mask is a tile of ones and zeros, so counting is a
/// transform_reduce: the masks are added up lane by lane in one tile, which is
/// reduced to a value once at the end.

#pragma once

#include <hpx/tensix_algorithms/datapar/transform_reduce.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>
#include <functional>
#include <type_traits>

namespace tensix::experimental::datapar {

    /// The number of elements of [first, first + count) for which pred(pack)
    /// is true; pred returns a mask. Counted in float, exact up to 2^24, more
    /// elements than the memory of a core holds.
    template <typename T, typename Pred>
    std::size_t count_if_n(T const* first, std::size_t count, Pred pred)
    {
        static_assert(std::is_same_v<T, float>, "float only");

        return static_cast<std::size_t>(datapar::transform_reduce_n(
            first, count, 0.0f, std::plus<>(), [&pred](auto const& v) {
                using pack = std::decay_t<decltype(v)>;
                return pack(typename pack::mask_type(pred(v)));
            }));
    }

    /// The same for [first, last)
    template <typename T, typename Pred>
    std::size_t count_if(T const* first, T const* last, Pred pred)
    {
        return datapar::count_if_n(
            first, static_cast<std::size_t>(last - first), pred);
    }

    /// The number of elements of [first, last) that are equal to value
    template <typename T>
    std::size_t count(T const* first, T const* last, T value)
    {
        return datapar::count_if(
            first, last, [value](auto const& v) { return v == value; });
    }
}    // namespace tensix::experimental::datapar
