//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_execution/compute_program.hpp
///
/// The program of a compute processor of a Tensix core: its start, and its main
/// loop, which waits for the commands that the first processor passes on (see
/// compute_processors in hpx/async_tensix/kernel/compute.hpp) and runs kernels
/// on the tile pack. add_hpx_tensix_program(... COMPUTE_HEADER) makes a source
/// file that includes this one, and compiles it for each of the three.
///
/// The start is that of tt-llk (boot.h of its test harness), with
/// LLK_BOOT_MODE_TRISC: processor 0 sets up the coprocessor and releases the
/// other two. A reset leaves the configuration of the coprocessor as it is, so
/// what another program may have changed is set here.

#pragma once

// only for the compute processors
#if defined(COMPILE_FOR_TRISC)

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_helper.h"

#include "boot.h"

#include <hpx/async_tensix/kernel/compute.hpp>
#include <hpx/async_tensix/kernel/kernel_list.hpp>
#include <hpx/async_tensix/kernel/program.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/tensix_execution/datapar/simd.hpp>

// globals that the headers of tt-llk declare
inline std::uint32_t unp_cfg_context = 0;
inline std::uint32_t pack_sync_tile_dst_ptr = 0;
inline std::uint32_t math_sync_tile_dst_index = 0;

static_assert(TENSIX_SIMD_LANE_INDEX_ADDRESS ==
        hpx::tensix::experimental::lane_index_address &&
    TENSIX_SIMD_PARTIAL_TILE_ADDRESS ==
        hpx::tensix::experimental::partial_tile_address);

namespace hpx::tensix::experimental {

    namespace detail {

        inline compute_job volatile& get_compute_job()
        {
            return *core_pointer<compute_job volatile>(compute_job_address);
        }

        inline void start_compute_processor()
        {
            if constexpr (COMPILE_FOR_TRISC == 0)
            {
                ::tensix::experimental::backend::write_lane_indices();
                device_setup();
                clear_trisc_soft_reset();
            }

            std::fill(ckernel::regfile, ckernel::regfile + 64, 0);
            ckernel::reset_cfg_state_id();
            ckernel::reset_dest_offset_id();

            // the first of the two configurations, for the instructions of
            // this processor
            TTI_SETC16(CFG_STATE_ID_StateID_ADDR32, 0);
#if defined(LLK_TRISC_MATH)
            // The initialization of the pack leaves this one alone, untilize
            // sets it.
            _llk_math_reconfig_remap_(false);
#endif
            ckernel::tensix_sync();
        }

        // until the coprocessor has done all that this processor gave it
        inline void finish_compute_job()
        {
#if defined(LLK_TRISC_PACK)
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
#endif
            ckernel::tensix_sync();
        }

        template <typename List>
        struct compute_handler;

        template <typename... Entries>
        struct compute_handler<kernel_list<Entries...>>
        {
            static_assert((!is_algorithm_v<Entries> && ...),
                "a kernel list for the compute processors can't have entries "
                "algorithm<F>, which work element by element");

            using type = call_program<Entries...>;
        };
    }    // namespace detail

    /// \brief The main loop of a compute processor: runs the kernels of \a
    ///        List, a kernel_list, until the core is stopped.
    template <typename List>
    [[noreturn]] void serve_compute_jobs()
    {
        typename detail::compute_handler<List>::type const handler;
        struct
        {
        } const no_environment;

        detail::start_compute_processor();

        compute_job volatile& j = detail::get_compute_job();
        std::uint32_t volatile& done = j.states[COMPILE_FOR_TRISC].done;
        std::uint32_t sequence = 0;
        ckernel::store_blocking(&done, compute_job::ready);
        while (true)
        {
            do
            {
                ckernel::invalidate_data_cache();
            } while (j.sequence == sequence);
            ckernel::invalidate_data_cache();    // the job after its number
            sequence = j.sequence;

            command c{};
            c.operation = j.operation;
            for (std::uint32_t i = 0; i != command::max_arguments; ++i)
                c.arguments[i] = j.arguments[i];

            // each processor finds the same kernel, or none
            ::tensix::experimental::backend::init();
            [[maybe_unused]] bool const known = handler(no_environment, c);
            detail::finish_compute_job();

            if constexpr (COMPILE_FOR_TRISC == 1)
            {
                j.known = known;
                for (std::uint32_t i = 0; i != command::max_results; ++i)
                    j.results[i] = c.results[i];
                ckernel::invalidate_data_cache();
            }
            ckernel::store_blocking(&done, sequence);
        }
    }
}    // namespace hpx::tensix::experimental

int main();

extern "C" __attribute__((section(".init"), naked, noreturn)) void _start()
{
    do_crt0();
    main();
    for (;;)
    {
    }
}

#endif
