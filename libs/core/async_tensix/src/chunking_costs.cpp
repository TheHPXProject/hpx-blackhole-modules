//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/modules/execution.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/util.hpp>

#include <cstddef>
#include <string>

namespace hpx::tensix::experimental::detail {

    namespace {

        namespace ex = hpx::execution::experimental;

        // Whether HPX takes a value configured for the Tensix cores with the
        // given key, for this number of cores or for all numbers: a number
        // from 0 to 1e6, read as HPX reads the values of its executors.
        bool is_configured(hpx::util::runtime_configuration const& cfg,
            std::size_t const cores, char const* key)
        {
            auto const configured = [&](std::string const& entry) {
                double const v =
                    hpx::util::get_entry_as<double>(cfg, entry, -1.0);
                return v >= 0.0 && v <= 1e6;
            };
            return (cores != 0 &&
                       configured(hpx::util::format(
                           "hpx.task_size_chunk_size.tensix.{}.{}", cores,
                           key))) ||
                configured(hpx::util::format(
                    "hpx.task_size_chunk_size.tensix.{}", key));
        }
    }    // namespace

    ex::chunking_costs get_tensix_chunking_costs(
        std::size_t const cores) noexcept
    {
        // HPX's values for an executor named tensix: those configured for
        // this number of cores, else for all numbers, else the defaults of
        // HPX's executors on the host's cores
        ex::chunking_costs costs =
            ex::detail::get_executor_chunking_costs("tensix", cores);

        // the module's defaults in place of the host's for what isn't
        // configured
        bool core_cost = false;
        bool start_cost = false;
        try
        {
            if (hpx::runtime const* const rt = hpx::get_runtime_ptr();
                rt != nullptr)
            {
                core_cost =
                    is_configured(rt->get_config(), cores, "core_cost_ns");
                start_cost =
                    is_configured(rt->get_config(), cores, "start_cost_ns");
            }
        }
        catch (...)
        {
            // no memory to read the configuration: the module's defaults
            core_cost = false;
            start_cost = false;
        }

        if (!core_cost)
        {
            costs.core_cost = default_core_cost;
        }
        if (!start_cost)
        {
            costs.start_cost = default_start_cost;
        }
        return costs;
    }
}    // namespace hpx::tensix::experimental::detail
