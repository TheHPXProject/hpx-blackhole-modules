//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/mismatch.hpp
///
/// The datapar loops of hpx::mismatch and hpx::equal for the Tensix cores:
/// the loop of find (see find.hpp) over two ranges, for the first pair of
/// elements that differs.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_algorithms/datapar/find.hpp>
#include <hpx/tensix_algorithms/datapar/result_types.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>
#include <functional>

namespace tensix::experimental::datapar {

    /// The first pair of elements of [first1, first1 + count) and
    /// [first2, first2 + count) for which pred(pack1, pack2) is false, or the
    /// ends of both; pred returns a mask, by default of the equal elements.
    /// Whole tiles only where first2 is aligned for a tile when first1 is,
    /// elsewhere pair by pair.
    template <typename T1, typename T2, typename Pred = std::equal_to<>>
    in_in_result<T1 const*, T2 const*> mismatch_n(
        T1 const* first1, std::size_t count, T2 const* first2, Pred pred = {})
    {
        auto const pack_pred = pack_operation<T1>(pred);
        auto const differ = [&pack_pred](auto const& a, auto const& b) {
            return !pack_pred(a, b);
        };
        std::size_t const i = detail::find_index(count, differ, first1, first2);
        return {first1 + i, first2 + i};
    }

    /// The same for [first1, last1) and the range at first2
    template <typename T1, typename T2, typename Pred = std::equal_to<>>
    in_in_result<T1 const*, T2 const*> mismatch(
        T1 const* first1, T1 const* last1, T2 const* first2, Pred pred = {})
    {
        return datapar::mismatch_n(
            first1, static_cast<std::size_t>(last1 - first1), first2, pred);
    }

    /// Whether pred is true for all pairs of elements of
    /// [first1, first1 + count) and [first2, first2 + count)
    template <typename T1, typename T2, typename Pred = std::equal_to<>>
    bool equal_n(
        T1 const* first1, std::size_t count, T2 const* first2, Pred pred = {})
    {
        return datapar::mismatch_n(first1, count, first2, pred).in1 ==
            first1 + count;
    }

    /// The same for [first1, last1) and the range at first2
    template <typename T1, typename T2, typename Pred = std::equal_to<>>
    bool equal(
        T1 const* first1, T1 const* last1, T2 const* first2, Pred pred = {})
    {
        return datapar::equal_n(
            first1, static_cast<std::size_t>(last1 - first1), first2, pred);
    }
}    // namespace tensix::experimental::datapar
