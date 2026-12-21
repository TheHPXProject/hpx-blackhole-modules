//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/copy.hpp
///
/// The datapar loop of hpx::copy for the Tensix cores: transform (see
/// transform.hpp) with a function object that returns its pack. The unpacker
/// and the packer move the tiles, the vector unit does nothing.

#pragma once

#include <hpx/tensix_algorithms/datapar/result_types.hpp>
#include <hpx/tensix_algorithms/datapar/transform.hpp>

#include <cstddef>

namespace tensix::experimental::datapar {

    namespace detail {

        // hands the pack on by reference: a copy would need a second tile
        struct copy_pack
        {
            template <typename V>
            constexpr V const& operator()(V const& v) const noexcept
            {
                return v;
            }
        };
    }    // namespace detail

    /// Copies [first, first + count) to dest: whole tiles only where first and
    /// dest are aligned for a tile at the same element, elsewhere element by
    /// element. The ranges must not overlap. Returns the ends of both ranges.
    template <typename T>
    in_out_result<T const*, T*> copy_n(
        T const* first, std::size_t count, T* dest)
    {
        return datapar::transform_n(first, count, dest, detail::copy_pack{});
    }

    /// The same for [first, last)
    template <typename T>
    in_out_result<T const*, T*> copy(T const* first, T const* last, T* dest)
    {
        return datapar::copy_n(
            first, static_cast<std::size_t>(last - first), dest);
    }
}    // namespace tensix::experimental::datapar
