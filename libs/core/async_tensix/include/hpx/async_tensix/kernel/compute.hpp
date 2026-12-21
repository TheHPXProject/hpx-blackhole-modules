//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/kernel/compute.hpp
///
/// Kernels that run on the three compute processors of a Tensix core (RISCV T0
/// to T2), which control its coprocessor, instead of on the first processor.
/// Plain C++, like the rest of kernel/.
///
/// They are kernels as all others, written as function objects or lambdas and
/// listed with HPX_TENSIX_KERNELS, in a header of their own. It becomes the
/// COMPUTE_HEADER of add_hpx_tensix_program. All three processors run the same
/// kernel, each does its part of it: see the loops of hpx/tensix_algorithms/
/// datapar/, which are meant for them. For instance
///
/// \code
///     // tiles.hpp
///     namespace tiles {
///         struct scale
///         {
///             std::uint32_t data, count;    // an address, and a length
///             float factor;
///             void operator()() const
///             {
///                 tensix::experimental::datapar::for_each_n(
///                     core_pointer<float>(data), count,
///                     [=, *this](auto& v) { v = v * factor; });
///             }
///         };
///         HPX_TENSIX_KERNELS(scale);
///     }
///
///     // the application
///     hpx::async(exec, tiles::scale{address, 5000, 2.0f});
/// \endcode

#pragma once

#include "protocol.hpp"

#include <cstdint>

namespace hpx::tensix::experimental {

    /// \brief The memory at an address of the Tensix core that runs the
    ///        calling kernel.
    ///
    /// Also in a thread that stands in for a Tensix core (simulated_memory),
    /// see device_ptr.hpp.
    template <typename T>
    T* core_pointer(std::uint32_t address) noexcept;

#if defined(__riscv) && __riscv_xlen == 32

    template <typename T>
    T* core_pointer(std::uint32_t const address) noexcept
    {
        return reinterpret_cast<T*>(address);
    }

#if !defined(COMPILE_FOR_TRISC)

    /// \brief A handler for serve_commands that hands every command it gets to
    ///        the compute processors, so it comes after all others. For the
    ///        first processor of the core.
    ///
    /// Create it before serve_commands: its constructor starts the compute
    /// processors, whatever has used them before. They run until the
    /// application stops the core.
    template <typename Environment>
    class compute_processors
    {
    public:
        explicit compute_processors(Environment const&)
        {
            // The processors are held in reset, and their programs are in the
            // memory. What another program has left there must not look like
            // an answer.
            compute_job volatile& j = job();
            j.sequence = 0;
            for (auto& state : j.states)
                state.done = 0;
            wait_for(0);

            // tt-metal may have left other addresses, which a reset keeps
            for (std::uint32_t i = 0; i != num_compute_processors; ++i)
            {
                write_register(reset_address + 4 * i,
                    compute_program_address + i * compute_program_size);
            }
            write_register(reset_address_override, 0b111);

            // It sets up the coprocessor and starts the other two.
            write_register(soft_reset,
                *Environment::template pointer<std::uint32_t volatile>(
                    soft_reset) &
                    ~processor_t0);
            wait_for(compute_job::ready);
        }

        bool operator()(Environment const&, command volatile& c)
        {
            compute_job volatile& j = job();
            j.operation = c.operation;
            for (std::uint32_t i = 0; i != command::max_arguments; ++i)
                j.arguments[i] = c.arguments[i];
            Environment::fence();    // write the number after the job
            j.sequence = ++sequence_;

            wait_for(sequence_);
            for (std::uint32_t i = 0; i != command::max_results; ++i)
                c.results[i] = j.results[i];
            return j.known != 0;
        }

    private:
        // RISCV_DEBUG_REG_SOFT_RESET_0, RISCV_DEBUG_REG_TRISC0_RESET_PC (the
        // other two follow), and RISCV_DEBUG_REG_TRISC_RESET_PC_OVERRIDE of
        // tt-metal's tensix.h
        static constexpr std::uint32_t soft_reset = 0xffb121b0;
        static constexpr std::uint32_t processor_t0 = 0x1000;
        static constexpr std::uint32_t reset_address = 0xffb12228;
        static constexpr std::uint32_t reset_address_override = 0xffb12234;

        static compute_job volatile& job()
        {
            return *Environment::template pointer<compute_job volatile>(
                compute_job_address);
        }

        static void write_register(
            std::uint32_t const address, std::uint32_t const value)
        {
            auto* const p =
                Environment::template pointer<std::uint32_t volatile>(address);
            *p = value;
            while (*p != value)
            {
            }
        }

        // until all three have written it
        static void wait_for(std::uint32_t const value)
        {
            Environment::fence();
            for (auto& state : job().states)
            {
                while (state.done != value)
                    Environment::fence();    // forgets the cached value
            }
            // What they wrote before is there now, but may be cached.
            Environment::fence();
        }

        std::uint32_t sequence_ = 0;
    };
#endif
#endif
}    // namespace hpx::tensix::experimental
