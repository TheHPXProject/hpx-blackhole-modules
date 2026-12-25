//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/kernel/program.hpp
///
/// For the program on a Tensix core: its start, and its main loop. It is plain
/// C++, and includes nothing from HPX. Include it in exactly one source file of
/// the program, and call serve_commands from main. For instance, if the
/// application calls hpx::for_each_n with the function object scale:
///
/// \code
///     int main()
///     {
///         using namespace hpx::tensix::experimental;
///         serve_commands(
///             kernel_environment(), function_program<scale<float*>>());
///     }
/// \endcode
/// If the algorithm may run on several cores, use block_ptr<float> instead of
/// float*.
///
/// The program runs on the first RISC-V processor of the core (RISCV B). It
/// can't have global data, and must not divide floating point numbers or take
/// square roots: the processor has no instructions for that and would hang.

#pragma once

#include "kernel_list.hpp"
#include "protocol.hpp"
#include "zip_ptr.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

// only for the Tensix core, and there not for the compute processors: their
// programs start in another way, see hpx/tensix_execution/compute_program.hpp
#if defined(__riscv) && __riscv_xlen == 32 && !defined(COMPILE_FOR_TRISC)

// The processor starts at address 0, and the code jumps over the range that
// belongs to the firmware (see firmware_begin). The stack is in the local
// memory of the processor.
__asm__(".section .start, \"ax\"\n"
        ".globl _start\n"
        "_start: j 1f\n"
        ".org 0x20\n"
        "1: li sp, 0xffb02000\n"
        "call main\n"
        "2: j 2b\n"
        ".text\n");

namespace hpx::tensix::experimental {

    namespace detail {

        // The registers of the core's interface to the network (NoC 0)
        struct network_interface
        {
            // the first of its four request initiators
            std::uint32_t source_address;
            std::uint32_t source_address_high;
            std::uint32_t source_position;
            std::uint32_t target_address;
            std::uint32_t target_address_high;
            std::uint32_t target_position;
            std::uint32_t tag;
            std::uint32_t control;
            std::uint32_t bytes;
            std::uint32_t unused0[7];
            std::uint32_t send;    // write 1, is 0 once it has been accepted
            std::uint32_t unused1[65];

            std::uint32_t own_position;
            std::uint32_t unused2[46];
            std::uint32_t acknowledged_writes;    // a counter, at 0x204

            // an acknowledged write, on virtual channel 1
            static constexpr std::uint32_t write =
                1 << 1 | 1 << 4 | 1 << 7 | 1 << 13;
            static constexpr std::uint32_t max_bytes = 16384;
        };
        static_assert(offsetof(network_interface, send) == 0x40);
        static_assert(offsetof(network_interface, own_position) == 0x148);
        static_assert(
            offsetof(network_interface, acknowledged_writes) == 0x204);
    }    // namespace detail

    struct kernel_environment
    {
        static void fence()
        {
            __asm__ __volatile__("fence" ::: "memory");
        }

        static std::uint32_t cycles()
        {
            // the low word of the wall clock of the Tensix core. Tenstorrent's
            // simulator doesn't have the cycle counter of the processor.
            return *pointer<std::uint32_t volatile>(0xffb121f0);
        }

        template <typename T>
        static T* pointer(std::uint32_t const address)
        {
            return reinterpret_cast<T*>(address);
        }

        // see block_ptr. In the local memory of the processor, at the end that
        // the stack doesn't reach: the program has no global data.
        static std::uint32_t& origin()
        {
            return *pointer<std::uint32_t>(0xffb00000);
        }

        // The completion reports, see completion_report. A report goes to
        // the memory of a node (an L2CPU), above 4 GB. Its source is a word
        // of its own, at the place within 64 bytes of the target, and isn't
        // written again before the report has arrived. Nothing waits for the
        // arrival but the next report and the next copy, which would
        // otherwise take the report's acknowledgement for its own.
        static void begin_reports()
        {
            report_pending() = 0;
        }

        static void report(completion_report const& to, std::uint32_t value)
        {
            wait_for_report();
            std::uint32_t const from = report_source_address + to.low % 64;
            *pointer<std::uint32_t volatile>(from) = value;
            report_arrival() =
                send_write(to.position, to.low, to.high, from, 4) + 1;
            report_pending() = 1;
        }

        static void wait_for_report()
        {
            if (report_pending() == 0)
                return;
            auto* const niu =
                pointer<detail::network_interface volatile>(0xffb20000);
            while (static_cast<std::int32_t>(
                       niu->acknowledged_writes - report_arrival()) < 0)
            {
            }
            report_pending() = 0;
        }

        // Copy words to another core, and wait until they are there.
        static void copy_to_core(std::uint32_t const position, std::uint32_t to,
            std::uint32_t from, std::uint32_t bytes)
        {
            // The network needs both addresses at the same place within 16
            // bytes. Otherwise the words go through a buffer.
            std::uint32_t const offset = to % 16;
            bool const direct = from % 16 == offset;
            std::uint32_t const max_bytes = direct ?
                detail::network_interface::max_bytes :
                buffer_size - 16;

            while (bytes != 0)    // never send 0 bytes, that hangs
            {
                std::uint32_t const n = bytes < max_bytes ? bytes : max_bytes;
                std::uint32_t source = from;
                if (!direct)
                {
                    source = buffer_address + offset;
                    auto const* in = pointer<std::uint32_t const>(from);
                    auto* out = pointer<std::uint32_t>(source);
                    for (std::uint32_t i = 0; i != n / 4; ++i)
                        out[i] = in[i];
                }
                send(position, to, source, n);

                to += n;
                from += n;
                bytes -= n;
            }
        }

    private:
        // The state of the reports, in the local memory of the processor next
        // to origin(): whether one hasn't arrived yet, and the count of
        // acknowledged writes once it has
        static std::uint32_t& report_pending()
        {
            return *pointer<std::uint32_t>(0xffb00004);
        }
        static std::uint32_t& report_arrival()
        {
            return *pointer<std::uint32_t>(0xffb00008);
        }

        // Sends an acknowledged write of at most 16384 bytes, but not 0,
        // without waiting for it. Returns the count of acknowledged writes
        // before it.
        static std::uint32_t send_write(std::uint32_t const position,
            std::uint32_t const to, std::uint32_t const to_high,
            std::uint32_t const from, std::uint32_t const bytes)
        {
            // A fence only sends the values on their way to the memory, from
            // where the network reads them. A load that follows gets its value
            // after they have arrived, and the second fence waits for it.
            fence();
            (void) *pointer<std::uint32_t volatile>(from);
            fence();

            auto* const niu =
                pointer<detail::network_interface volatile>(0xffb20000);
            while (niu->send != 0)
            {
            }
            std::uint32_t const before = niu->acknowledged_writes;

            niu->source_address = from;
            niu->source_address_high = 0;
            niu->source_position = niu->own_position & 0xfff;
            niu->target_address = to;
            niu->target_address_high = to_high;
            niu->target_position = position;
            niu->tag = 0;
            niu->control = detail::network_interface::write;
            niu->bytes = bytes;
            niu->send = 1;
            return before;
        }

        // the same, and waits until the words are in the other core's memory
        static void send(std::uint32_t const position, std::uint32_t const to,
            std::uint32_t const from, std::uint32_t const bytes)
        {
            wait_for_report();
            std::uint32_t const before =
                send_write(position, to, 0, from, bytes);

            // the other core answers once the words are in its memory
            auto* const niu =
                pointer<detail::network_interface volatile>(0xffb20000);
            while (niu->acknowledged_writes == before)
            {
            }
        }
    };

    /// \brief A pointer to the elements of a vector that is divided among
    ///        several Tensix cores, for function objects.
    ///
    /// The index is that of the element in the whole vector. Only the elements
    /// of this core, and its copies of their neighbors (see
    /// update_halo), can be accessed. For a vector on one core it is
    /// the same as a T*.
    template <typename T>
    class block_ptr
    {
    public:
        T& operator[](std::uint32_t const i) const
        {
            return reinterpret_cast<T*>(address_)[static_cast<std::int32_t>(
                i - kernel_environment::origin())];
        }

    private:
        std::uint32_t address_;
    };
}    // namespace hpx::tensix::experimental

#endif

// also for threads that stand in for a Tensix core, see simulated_memory
namespace hpx::tensix::experimental {

    namespace detail {

        template <typename Environment>
        void fill(Environment const& env, command volatile& c)
        {
            auto* p = env.template pointer<std::uint32_t>(c.arguments[0]);
            std::uint32_t const count = c.arguments[1];
            std::uint32_t const size = c.arguments[2];

            std::uint32_t words[max_fill_words];
            for (std::uint32_t i = 0; i != size; ++i)
                words[i] = c.arguments[3 + i];

            if (size == 1)
            {
                std::uint32_t const value = words[0];
                for (std::uint32_t i = 0; i != count; ++i)
                    p[i] = value;
                return;
            }
            for (std::uint32_t i = 0; i != count; ++i)
            {
                for (std::uint32_t k = 0; k != size; ++k)
                    *p++ = words[k];
            }
        }

        // Copy the elements at the ends of a block to the neighboring cores.
        template <typename Environment>
        void update_halo(Environment const& env, std::uint32_t const address)
        {
            auto const* const halo =
                env.template pointer<halo_copies const>(address);
            for (std::uint32_t i = 0; i != halo->count; ++i)
            {
                halo_copies::copy const& c = halo->copies[i];
                env.copy_to_core(c.position, c.to, c.from, c.bytes);
            }
        }

        // the operations that all programs have
        template <typename Environment>
        bool run_common_operation(Environment const& env, command volatile& c)
        {
            if (c.operation == empty_operation)
                return true;
            if (c.operation == fill_operation)
            {
                detail::fill(env, c);
                return true;
            }
            return update_halo_operation.run(c,
                [&](std::uint32_t const copies) { update_halo(env, copies); });
        }
    }    // namespace detail

    ///////////////////////////////////////////////////////////////////////////
    /// \brief The main loop of the program on a Tensix core: runs commands
    ///        until it is told to stop.
    ///
    /// \param env      has fence(), which orders memory accesses and forgets
    ///                 cached values, cycles(), a clock, pointer<T>(address),
    ///                 copy_to_core, see halo_copies, and begin_reports(),
    ///                 report(completion_report, value) and
    ///                 wait_for_report(), see completion_report
    /// \param handler  called as handler(env, command) for each command. Runs
    ///                 the kernel, and returns false if it doesn't know it
    template <typename Environment, typename Handler>
    void serve_commands(Environment const& env, Handler&& handler)
    {
        auto* const box =
            env.template pointer<mailbox volatile>(mailbox_address);

        std::uint32_t completed = 0;
        std::uint32_t busy = 0;
        bool failed = false;
        box->completed = 0;
        box->cycles = 0;
        env.begin_reports();
        completion_report const report{
            box->report.position, box->report.low, box->report.high};
        env.fence();
        box->started = mailbox::ready;

        while (true)
        {
            env.fence();
            if (box->submitted == completed)
                continue;
            env.fence();    // read the command after the counter

            command volatile& c = box->commands[completed % mailbox::slots];
            bool const stop = c.operation == stop_operation;
            if (stop)
            {
                c.status = command_status::success;
            }
            else
            {
                std::uint32_t const start = env.cycles();
                bool const known =
                    detail::run_common_operation(env, c) || handler(env, c);
                c.status = known ? command_status::success :
                                   command_status::unknown_operation;
                failed = failed || !known;
                busy += env.cycles() - start;
                box->cycles = busy;
            }

            env.fence();    // write the counter after the results
            std::uint32_t const value =
                detail::make_completed(++completed, failed);
            box->completed = value;
            if (report.position != 0)
                env.report(report, value);
            if (stop)
            {
                env.wait_for_report();
                return;
            }
        }
    }

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A handler for serve_commands that runs the function objects that
    ///        the application gives to parallel algorithms.
    template <typename... Fs>
    struct function_program
    {
        template <typename Environment>
        bool operator()(Environment const& env, command volatile& c) const
        {
            static_assert(different(), "two function objects have one number");

            std::uint32_t operation = c.operation;
            bool const halo = detail::has_halo_update(operation);
            if (halo)
                operation &= ~detail::update_halo_flag;

            if (!(run<Fs>(env, operation, c) || ...))
                return false;
            if (halo)
                detail::update_halo(env, c.results[0]);
            return true;
        }

    private:
        static constexpr bool different() noexcept
        {
            std::uint32_t const all[] = {detail::function_operation<Fs>()...};
            for (std::size_t i = 0; i != sizeof...(Fs); ++i)
            {
                for (std::size_t k = 0; k != i; ++k)
                {
                    if (all[i] == all[k])
                        return false;
                }
            }
            return true;
        }

        // In a function of its own: the compiler optimizes a loop less in a
        // large function, and main has everything else.
        template <typename F, typename Environment>
        __attribute__((noinline)) static void run_loop(
            Environment const& env, command volatile& c)
        {
            constexpr std::size_t before = detail::function_layout<F>::before;
            detail::function_words<F> words;
            for (std::size_t i = 0; i != sizeof(F) / 4; ++i)
                words.data[i] = c.arguments[before + i];
            F const f = __builtin_bit_cast(F, words);

            // see function_layout: the first index, the number of indices and
            // the origin, or only the number
            constexpr bool only_count = before == 1;
            auto const first =
                static_cast<std::int32_t>(only_count ? 0 : c.arguments[0]);
            auto const last = first +
                static_cast<std::int32_t>(c.arguments[only_count ? 0 : 1]);
            env.origin() = only_count ? 0 : c.arguments[2];
            if (first < 0 || first >= last)
                return;

            // Function objects often treat the first and the last index in
            // another way. With the first one here, and with indices that can't
            // wrap around, the compiler moves these checks out of the loop. It
            // has to know that the first index isn't negative, see above.
            f(first);
            for (std::int32_t i = first + 1; i < last; ++i)
                f(i);
        }

        template <typename F, typename Environment>
        static bool run(Environment const& env, std::uint32_t const operation,
            command volatile& c)
        {
            if (operation != detail::function_operation<F>())
                return false;

            run_loop<F>(env, c);
            return true;
        }
    };

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A handler for serve_commands that runs kernels written as
    ///        function objects (see call_kernel): it calls the function object
    ///        once and stores its result.
    ///
    /// The same function objects are compiled for the application, which runs
    /// them with tensix_executor, for instance
    /// \code
    ///     // kernels.hpp, included by both sides
    ///     struct scale
    ///     {
    ///         float value, factor;
    ///         float operator()() const { return value * factor; }
    ///     };
    ///
    ///     // the program for the Tensix cores
    ///     serve_commands(kernel_environment(), call_program<scale>());
    ///
    ///     // the application
    ///     hpx::future<float> f = hpx::async(exec, scale{2.0f, 3.0f});
    /// \endcode
    template <typename... Fs>
    struct call_program
    {
        template <typename Environment>
        bool operator()(Environment const&, command volatile& c) const
        {
            static_assert(different(), "two function objects have one number");
            std::uint32_t const operation = c.operation;
            return (run<Fs>(operation, c) || ...);
        }

    private:
        static constexpr bool different() noexcept
        {
            std::uint32_t const all[] = {detail::call_operation<Fs>()...};
            for (std::size_t i = 0; i != sizeof...(Fs); ++i)
            {
                for (std::size_t k = 0; k != i; ++k)
                {
                    if (all[i] == all[k])
                        return false;
                }
            }
            return true;
        }

        template <typename F>
        static bool run(std::uint32_t const operation, command volatile& c)
        {
            static_assert(detail::is_call_object<F>::value,
                "see call_kernel for what a kernel written as a function "
                "object must be");
            if (operation != detail::call_operation<F>())
                return false;

            // the function object from the arguments, as it was written
            detail::function_words<F> words;
            for (std::size_t i = 0; i != sizeof(F) / 4; ++i)
                words.data[i] = c.arguments[i];
            F const f = __builtin_bit_cast(F, words);

            using result_type = detail::call_result_t<F>;
            if constexpr (std::is_void_v<result_type>)
            {
                f();
            }
            else
            {
                struct result_words
                {
                    std::uint32_t data[sizeof(result_type) / 4];
                };
                auto const r = __builtin_bit_cast(result_words, f());
                for (std::size_t i = 0; i != sizeof(result_type) / 4; ++i)
                    c.results[i] = r.data[i];
            }
            return true;
        }
    };

    ///////////////////////////////////////////////////////////////////////////
    /// \brief A handler for serve_commands that runs the kernels of a
    ///        kernel_list: call_program for the kernels called once, and
    ///        function_program for the entries algorithm<F>.
    ///
    /// add_hpx_tensix_program(... HEADER ... NAMESPACE app) makes a program of
    /// list_program<app::tensix_kernels>, see HPX_TENSIX_KERNELS.
    template <typename List>
    struct list_program;

    template <typename... Entries>
    struct list_program<kernel_list<Entries...>>
    {
        template <typename Environment>
        bool operator()(Environment const& env, command volatile& c) const
        {
            static_assert(detail::different_operations<Entries...>(),
                "two kernels of the list have one number");
            return (run<Entries>(env, c) || ...);
        }

    private:
        // each entry with the handler of its kind, which finds out whether
        // the command is for it
        template <typename Entry, typename Environment>
        static bool run(Environment const& env, command volatile& c)
        {
            if constexpr (detail::is_algorithm_v<Entry>)
                return function_program<typename Entry::type>()(env, c);
            else
                return call_program<Entry>()(env, c);
        }
    };
}    // namespace hpx::tensix::experimental
