//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/detail/range_command.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/modules/errors.hpp>

#include <cstdint>
#include <cstring>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <limits>
#endif

namespace hpx::tensix::experimental::detail {

    HPX_CXX_CORE_EXPORT template <typename G>
    command add_function(command c, G const& g)
    {
        std::memcpy(c.arguments + function_layout<G>::before, &g, sizeof(G));
        return c;
    }

    // The command that calls g for count indices, starting with first
    //
    // \param origin  the index of the first element that the core has
    HPX_CXX_CORE_EXPORT template <typename G>
    command make_range_command(G const& g, std::uint64_t const first,
        std::uint64_t const count, std::uint64_t const origin)
    {
        // the program on the Tensix cores has signed indices
        if (first + count > (std::numeric_limits<std::int32_t>::max)())
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter, "tensix_executor",
                "the indices must have 31 bits");
        }

        static_assert(function_layout<G>::before == block_arguments);
        return add_function(command{function_operation<G>(),
                                {static_cast<std::uint32_t>(first),
                                    static_cast<std::uint32_t>(count),
                                    static_cast<std::uint32_t>(origin)},
                                command_status::success, {}},
            g);
    }
}    // namespace hpx::tensix::experimental::detail
