//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/minmax.hpp
///
/// The datapar loops of hpx::min_element, hpx::max_element and
/// hpx::minmax_element for the Tensix cores: plain C++ on the tile pack,
/// compiled into a Tensix program, with no header of HPX. The first pass finds
/// the value with reduce (see reduce.hpp), with the minimum and maximum of the
/// SFPU for std::less and std::greater; the second finds its position with the
/// loop of find (see find.hpp).

#pragma once

#include <hpx/tensix_algorithms/datapar/find.hpp>
#include <hpx/tensix_algorithms/datapar/reduce.hpp>
#include <hpx/tensix_algorithms/datapar/result_types.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>
#include <functional>
#include <type_traits>

namespace tensix::experimental::datapar {

    namespace detail {

        // of two values, or lane by lane of two packs, the one that comes
        // first (Last: last) in the order of comp
        template <bool Last, typename Comp>
        struct select_by
        {
            Comp const& comp;

            template <typename V>
            V operator()(V const& a, V const& b) const
            {
                auto const replaces = [&] {
                    if constexpr (Last)
                        return comp(a, b);
                    else
                        return comp(b, a);
                };
                if constexpr (std::is_arithmetic_v<V>)
                    return replaces() ? b : a;
                else
                    return choose(replaces(), b, a);
            }
        };

        // the same, with the function objects that the SFPU has a kernel for
        template <bool Last, typename Comp>
        auto selection(Comp const& comp)
        {
            constexpr bool less = std::is_same_v<Comp, std::less<>>;
            constexpr bool greater = std::is_same_v<Comp, std::greater<>>;
            if constexpr ((less && !Last) || (greater && Last))
                return minimum{};
            else if constexpr (less || greater)
                return maximum{};
            else
                return select_by<Last, Comp>{comp};
        }

        // The index of the first or, with FindLast, the last of the elements
        // that come first (Last: last) in the order of comp; 0 if count is 0
        template <bool Last, bool FindLast, typename T, typename Comp>
        std::size_t extreme_index(
            T const* first, std::size_t count, Comp const& comp)
        {
            if (count == 0)
                return 0;

            T const value = datapar::reduce_n(
                first + 1, count - 1, *first, selection<Last>(comp));

            // equivalent to the value: no element comes before (after) it
            auto const same = [&comp, value](auto const& v) {
                using pack = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<Comp, std::less<>> ||
                    std::is_same_v<Comp, std::greater<>>)
                {
                    return v == value;
                }
                else if constexpr (Last)
                {
                    return !comp(v, pack(value));
                }
                else
                {
                    return !comp(pack(value), v);
                }
            };
            if constexpr (FindLast)
                return find_last_index(count, same, first);
            else
                return find_index(count, same, first);
        }
    }    // namespace detail

    /// The first of the smallest elements of [first, first + count) in the
    /// order of comp, which takes two values and two packs alike (and returns
    /// a mask for packs); first + count if there is none. The order has to be
    /// a strict weak one, so no NaN.
    template <typename T, typename Comp = std::less<>>
    T const* min_element_n(T const* first, std::size_t count, Comp comp = {})
    {
        return first +
            detail::extreme_index<false, false>(
                first, count, pack_operation<T>(comp));
    }

    /// The first of the largest elements
    template <typename T, typename Comp = std::less<>>
    T const* max_element_n(T const* first, std::size_t count, Comp comp = {})
    {
        return first +
            detail::extreme_index<true, false>(
                first, count, pack_operation<T>(comp));
    }

    /// The first of the smallest and the last of the largest elements, as
    /// std::minmax_element
    template <typename T, typename Comp = std::less<>>
    min_max_result<T const*> minmax_element_n(
        T const* first, std::size_t count, Comp comp = {})
    {
        auto const pack_comp = pack_operation<T>(comp);
        return {first +
                detail::extreme_index<false, false>(first, count, pack_comp),
            first + detail::extreme_index<true, true>(first, count, pack_comp)};
    }

    /// The same for [first, last)
    template <typename T, typename Comp = std::less<>>
    T const* min_element(T const* first, T const* last, Comp comp = {})
    {
        return datapar::min_element_n(
            first, static_cast<std::size_t>(last - first), comp);
    }

    template <typename T, typename Comp = std::less<>>
    T const* max_element(T const* first, T const* last, Comp comp = {})
    {
        return datapar::max_element_n(
            first, static_cast<std::size_t>(last - first), comp);
    }

    template <typename T, typename Comp = std::less<>>
    min_max_result<T const*> minmax_element(
        T const* first, T const* last, Comp comp = {})
    {
        return datapar::minmax_element_n(
            first, static_cast<std::size_t>(last - first), comp);
    }
}    // namespace tensix::experimental::datapar
