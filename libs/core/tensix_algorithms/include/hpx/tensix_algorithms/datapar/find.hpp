//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/find.hpp
///
/// The datapar loops of hpx::find and hpx::find_if for the Tensix cores: plain
/// C++ on the tile pack, compiled into a Tensix program, with no header of
/// HPX. Whether to go on is a decision of all three processors: the SFPU
/// reduces the mask of every tile, and the math processor sends the result to
/// the other two. Only in the tile that has the element it looks at the lanes,
/// one by one.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/convert_step.hpp>
#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>

namespace tensix::experimental::datapar {

    namespace detail {

        // The index of the first elements of all ranges for which pred is
        // true, or count. Tiles only if all other ranges are aligned for a tile
        // where the first one is; the elements after the last whole tile are
        // one more, of which only the lanes of the range count.
        template <typename Pred, typename T, typename... Ts>
        std::size_t find_index(std::size_t const count, Pred& pred,
            T const* first, Ts const*... others)
        {
            constexpr std::size_t size = simd<T, simd_abi::tile>::size();

            auto const step1 = [&] {
                return static_cast<bool>(convert_step<simd_abi::scalar>(
                    element_aligned_tag{}, pred, first, others...));
            };

            std::size_t i = 0;
            for (/**/; i != count && !is_tile_aligned(first); ++i)
            {
                if (step1())
                    return i;
            }

            if ((is_tile_aligned(others) && ...))
            {
                for (/**/; count - i >= size; i += size)
                {
                    auto const mask = convert_step<simd_abi::tile>(
                        vector_aligned_tag{}, pred, first, others...);
                    if (any_of(mask))
                    {
                        return i +
                            static_cast<std::size_t>(find_first_set(mask));
                    }
                }

                if (std::size_t const n = count - i; n != 0)
                {
                    auto const mask = first_lanes_of(
                        convert_step_n(n, pred, first, others...), n);
                    return any_of(mask) ?
                        i + static_cast<std::size_t>(find_first_set(mask)) :
                        count;
                }
            }

            for (/**/; i != count; ++i)
            {
                if (step1())
                    return i;
            }
            return count;
        }

        // The index of the last element for which pred is true, or count: the
        // same loop backwards, which ends with the elements before the first
        // whole tile, as one more tile if first is aligned for it.
        template <typename Pred, typename T>
        std::size_t find_last_index(
            std::size_t const count, Pred& pred, T const* const first)
        {
            constexpr std::size_t size = simd<T, simd_abi::tile>::size();

            auto const step1 = [&](std::size_t i) {
                T const* p = first + i;
                return static_cast<bool>(convert_step<simd_abi::scalar>(
                    element_aligned_tag{}, pred, p));
            };

            std::size_t i = count;
            for (/**/; i != 0 && !is_tile_aligned(first + i); --i)
            {
                if (step1(i - 1))
                    return i - 1;
            }

            for (/**/; i >= size; i -= size)
            {
                T const* p = first + (i - size);
                auto const mask =
                    convert_step<simd_abi::tile>(vector_aligned_tag{}, pred, p);
                if (any_of(mask))
                {
                    return i - size +
                        static_cast<std::size_t>(find_last_set(mask));
                }
            }

            if (i != 0 && is_tile_aligned(first))
            {
                T const* p = first;
                auto const mask = first_lanes_of(convert_step_n(i, pred, p), i);
                return any_of(mask) ?
                    static_cast<std::size_t>(find_last_set(mask)) :
                    count;
            }

            for (/**/; i != 0; --i)
            {
                if (step1(i - 1))
                    return i - 1;
            }
            return count;
        }
    }    // namespace detail

    /// The first element of [first, first + count) for which pred(pack) is
    /// true, or first + count; pred returns a mask.
    template <typename T, typename Pred>
    T const* find_if_n(T const* first, std::size_t count, Pred pred)
    {
        return first + detail::find_index(count, pred, first);
    }

    /// The same for [first, last)
    template <typename T, typename Pred>
    T const* find_if(T const* first, T const* last, Pred pred)
    {
        return datapar::find_if_n(
            first, static_cast<std::size_t>(last - first), pred);
    }

    /// The first element of [first, last) that is equal to value, or last
    template <typename T>
    T const* find(T const* first, T const* last, T value)
    {
        return datapar::find_if(
            first, last, [value](auto const& v) { return v == value; });
    }
}    // namespace tensix::experimental::datapar
