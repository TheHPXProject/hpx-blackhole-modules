//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/fill.hpp
///
/// The datapar loop of hpx::fill for the Tensix cores: plain C++ on the tile
/// pack, compiled into a Tensix program, with no header of HPX. The packer
/// writes one tile of the value several times, as often as a section of Dst
/// can hold stores.

#pragma once

#include <hpx/tensix_algorithms/datapar/detail/is_tile_aligned.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstddef>

namespace tensix::experimental::datapar {

    /// Stores value to every element of [first, first + count): single
    /// elements until first is aligned for a tile (at most 3 floats), whole
    /// tiles, then the first elements of one more for the rest. Returns
    /// first + count.
    template <typename T>
    T* fill_n(T* first, std::size_t count, T value)
    {
        using tile = simd<T, simd_abi::tile>;
        constexpr std::size_t size = tile::size();

        simd<T, simd_abi::scalar> const v1(value);
        for (/**/; count != 0 && !detail::is_tile_aligned(first); --count)
        {
            v1.copy_to(first++, element_aligned_tag{});
        }

        while (count >= size)
        {
            // the pack dies after its last store, which closes the section
            tile const v(value);
            for (std::size_t i = 0;
                i != max_stores_per_section && count >= size; ++i)
            {
                v.copy_to(first, vector_aligned_tag{});
                first += size;
                count -= size;
            }
        }

        if (count != 0)
        {
            // a section of its own: one store of part of a tile in a section
            tile const v(value);
            v.copy_to_n(first, count);
            first += count;
        }

        return first;
    }

    /// The same for [first, last)
    template <typename T>
    T* fill(T* first, T* last, T value)
    {
        return datapar::fill_n(
            first, static_cast<std::size_t>(last - first), value);
    }
}    // namespace tensix::experimental::datapar
