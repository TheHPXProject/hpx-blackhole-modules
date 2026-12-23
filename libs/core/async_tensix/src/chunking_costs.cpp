//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/modules/assertion.hpp>
#include <hpx/modules/execution.hpp>

#include <cstddef>

namespace hpx::tensix::experimental::detail {

    namespace {

        namespace ex = hpx::execution::experimental;

        // The Tensix cores as a kind of executor of their own, registered
        // with HPX before the runtime reads its configuration: a device, so
        // that HPX's global values, which are those of the host's cores,
        // don't apply to them. A value that isn't configured for them
        // (hpx.task_size_chunk_size.tensix and .tensix.<cores>) is the one
        // below, a minimal run time of a chunk of zero the one compiled into
        // HPX.
        ex::detail::executor_kind_defaults tensix_kind_defaults() noexcept
        {
            ex::detail::executor_kind_defaults defaults;
            defaults.executor = "tensix";
            defaults.start_cost = default_start_cost;
            defaults.core_cost = default_core_cost;
            defaults.device = true;
            return defaults;
        }

        [[maybe_unused]] bool const tensix_kind_registered =
            ex::detail::register_executor_kind_defaults(tensix_kind_defaults());
    }    // namespace

    ex::chunking_costs get_tensix_chunking_costs(
        std::size_t const cores) noexcept
    {
        HPX_ASSERT_MSG(tensix_kind_registered,
            "the Tensix cores are not registered as a kind of executor");
        return ex::detail::get_executor_chunking_costs("tensix", cores);
    }
}    // namespace hpx::tensix::experimental::detail
