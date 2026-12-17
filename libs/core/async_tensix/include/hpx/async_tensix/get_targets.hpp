//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/get_targets.hpp

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <vector>
#endif

namespace hpx::tensix::experimental {

    HPX_CXX_CORE_EXPORT struct target;

    /// The targets for all instances of tensix_core that exist, in the order in
    /// which they were created.
    HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT std::vector<target> get_local_targets();

    namespace detail {

        // the same, but throws if there is none
        HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT std::vector<target>
        get_existing_targets();
    }    // namespace detail
}    // namespace hpx::tensix::experimental
