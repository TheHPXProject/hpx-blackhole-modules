//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/tensix_algorithms/target_ptr.hpp>

#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <type_traits>
#include <vector>
#endif

namespace hpx::compute::traits {

    template <>
    struct access_target<std::vector<hpx::tensix::experimental::target>>
    {
        using target_type = std::vector<hpx::tensix::experimental::target>;

        template <typename T>
        static std::remove_const_t<T> read(target_type const& /* tgt */,
            hpx::tensix::experimental::target_ptr<T> const& src)
        {
            return *src;
        }

        template <typename T>
        static void write(target_type const& /* tgt */,
            hpx::tensix::experimental::target_ptr<T> const& dst, T const* src)
        {
            *dst = *src;
        }
    };
}    // namespace hpx::compute::traits
