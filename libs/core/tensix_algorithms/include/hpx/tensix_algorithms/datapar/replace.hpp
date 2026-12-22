//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/replace.hpp
///
/// The datapar loops of hpx::replace, hpx::replace_if, hpx::replace_copy and
/// hpx::replace_copy_if for the Tensix cores: plain C++ on the tile pack,
/// compiled into a Tensix program, with no header of HPX. Each pack is
/// compared (or given to the predicate, which returns a mask), and the new
/// value is chosen where the mask is set: a select on the SFPU, as HPX's
/// datapar replace does with where-expressions.

#pragma once

#include <hpx/tensix_algorithms/datapar/for_each.hpp>
#include <hpx/tensix_algorithms/datapar/result_types.hpp>
#include <hpx/tensix_algorithms/datapar/transform.hpp>

#include <cstddef>

namespace tensix::experimental::datapar {

    namespace detail {

        // the pack with new_value where the mask is set
        template <typename V, typename M, typename T>
        V replaced(V const& v, M const& mask, T new_value)
        {
            return choose(mask, V(new_value), v);
        }
    }    // namespace detail

    /// Replaces the elements of [first, first + count) that are equal to
    /// old_value with new_value. Returns first + count.
    template <typename T>
    T* replace_n(T* first, std::size_t count, T old_value, T new_value)
    {
        return datapar::for_each_n(first, count, [&](auto& v) {
            v = detail::replaced(v, v == old_value, new_value);
        });
    }

    /// Replaces the elements of [first, first + count) for which pred (which
    /// returns a mask for packs) is true with new_value. Returns first + count.
    template <typename T, typename Pred>
    T* replace_if_n(T* first, std::size_t count, Pred pred, T new_value)
    {
        return datapar::for_each_n(first, count,
            [&](auto& v) { v = detail::replaced(v, pred(v), new_value); });
    }

    /// Copies [first, first + count) to dest, with new_value for the elements
    /// that are equal to old_value
    template <typename T, typename U>
    in_out_result<T const*, U*> replace_copy_n(
        T const* first, std::size_t count, U* dest, T old_value, U new_value)
    {
        return datapar::transform_n(first, count, dest, [&](auto const& v) {
            return detail::replaced(v, v == old_value, new_value);
        });
    }

    /// Copies [first, first + count) to dest, with new_value for the elements
    /// for which pred is true
    template <typename T, typename U, typename Pred>
    in_out_result<T const*, U*> replace_copy_if_n(
        T const* first, std::size_t count, U* dest, Pred pred, U new_value)
    {
        return datapar::transform_n(first, count, dest, [&](auto const& v) {
            return detail::replaced(v, pred(v), new_value);
        });
    }
}    // namespace tensix::experimental::datapar
