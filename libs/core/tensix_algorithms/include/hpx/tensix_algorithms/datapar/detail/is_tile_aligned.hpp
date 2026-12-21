//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/tensix_execution/datapar/simd.hpp>

#include <cstdint>
#include <type_traits>

namespace tensix::experimental::datapar::detail {

    // whether the unpacker and the packer can take a tile at p
    template <typename T>
    bool is_tile_aligned(T const* p) noexcept
    {
        using tile = simd<std::remove_cv_t<T>, simd_abi::tile>;
        return reinterpret_cast<std::uintptr_t>(p) % memory_alignment_v<tile> ==
            0;
    }
}    // namespace tensix::experimental::datapar::detail
