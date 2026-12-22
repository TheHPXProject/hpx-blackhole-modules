//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The tensix area of hpx_tune (--tensix), added to the tool by this module
// with hpx_add_tuner_area: what one more Tensix core costs a loop on
// tensix_executor, as hpx.task_size_chunk_size.tensix.core_cost_ns, which
// task_size_chunk_size weighs against the work of a loop to choose its number
// of cores. The loops are timed by tensix_launch_costs, a program of the
// module, on the cores of the card this Linux runs on; elsewhere (threads,
// ttsim) the area measures but writes nothing, as those times say nothing
// about the card.

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/program_options.hpp>

#include "area.hpp"

namespace hpx_tune {

    // the area's command line options (--tensix-on, --tensix-node,
    // --tensix-cores, ...)
    hpx::program_options::options_description tensix_options();

    // Time a loop on each number of cores and fit a line through the times:
    // its slope is the cost of a core.
    area_result tune_tensix(area_context const& context);

    // hpx_tune --check=<file>: tensix_executor, started with the file, has
    // the cost of a core that the file gives (or the module's default).
    verify_result verify_tensix(verify_context const& context);
}    // namespace hpx_tune
