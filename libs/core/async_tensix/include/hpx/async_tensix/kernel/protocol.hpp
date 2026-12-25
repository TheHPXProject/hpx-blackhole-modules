//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/kernel/protocol.hpp
///
/// How an application and the program on a Tensix core talk to each other. Both
/// sides include this file. It is plain C++, and includes nothing from HPX.

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace hpx::tensix::experimental {

    ///////////////////////////////////////////////////////////////////////////
    // The layout of the memory (L1) of a Tensix core

    /// The firmware of the card may write to this range at any time.
    inline constexpr std::uint32_t firmware_begin = 0x10;
    inline constexpr std::uint32_t firmware_end = 0x20;

    /// The program starts at address 0 and has to end before the mailbox.
    inline constexpr std::uint32_t mailbox_address = 0x8000;

    /// The program uses this range to copy elements to other cores, see
    /// halo_copies.
    inline constexpr std::uint32_t buffer_address = 0x9000;
    inline constexpr std::uint32_t buffer_size = 0x1000;

    /// The memory from here to l1_size belongs to the application, or to
    /// compute_program_address if the program has programs for the compute
    /// processors.
    inline constexpr std::uint32_t data_address = 0x10000;
    inline constexpr std::uint32_t l1_size = 1536 * 1024;

    /// The three compute processors of the core (RISCV T0 to T2) each have a
    /// program of their own, at the end of the memory: 32 KB of code, and 4 KB
    /// for the initial values of their global data.
    inline constexpr std::uint32_t num_compute_processors = 3;
    inline constexpr std::uint32_t compute_program_size = 36 * 1024;
    inline constexpr std::uint32_t compute_program_address =
        l1_size - num_compute_processors * compute_program_size;

    /// How the main loop of the program (see serve_commands) hands a command
    /// to the compute processors, and gets its results. In the memory of the
    /// core at compute_job_address, only if there are programs for them.
    struct compute_job;
    inline constexpr std::uint32_t compute_job_address =
        buffer_address + buffer_size;

    ///////////////////////////////////////////////////////////////////////////
    /// How a command has ended
    enum class command_status : std::uint32_t
    {
        success = 0,
        unknown_operation = 1
    };

    /// The operation that ends the program. Those of kernels start at 1.
    inline constexpr std::uint32_t stop_operation = 0;

    /// An operation that does nothing, to wait for those before it.
    inline constexpr std::uint32_t empty_operation = 0x7fffffff;

    /// An operation that gives many elements the same value. Its arguments: the
    /// address, the number of elements, the number of words of an element (at
    /// most max_fill_words), and these words.
    inline constexpr std::uint32_t fill_operation = 0x7ffffffe;
    inline constexpr std::size_t max_fill_words = 7;

    /// One invocation of a kernel. All accesses use words of 32 bits.
    struct command
    {
        static constexpr std::size_t max_arguments = 10;
        static constexpr std::size_t max_results = 4;

        // written by the application
        std::uint32_t operation;
        std::uint32_t arguments[max_arguments];

        // written by the Tensix core, but see update_halo_flag
        command_status status;
        std::uint32_t results[max_results];
    };
    static_assert(sizeof(command) == 64);

    /// Where the Tensix core reports the end of its commands, besides
    /// mailbox::completed: a word in the memory of another tile, which the
    /// application can read faster than the mailbox. The core writes the value
    /// of mailbox::completed there after it, with the 64-bit address high:low
    /// at the tile position (x | y << 6), or nowhere if position is 0. The
    /// environment of serve_commands decides what the three words mean.
    struct completion_report
    {
        std::uint32_t position;
        std::uint32_t low;
        std::uint32_t high;
    };

    /// A ring of commands. The application writes 'submitted' after the
    /// commands, the Tensix core writes 'completed' after the results.
    struct mailbox
    {
        static constexpr std::uint32_t slots = 16;
        static constexpr std::uint32_t ready = 0x48505821;

        // written by the application, 'report' before the program starts
        std::uint32_t submitted;
        completion_report report;
        std::uint32_t unused0[12];

        // written by the Tensix core
        std::uint32_t started;      // 'ready' once the program runs
        std::uint32_t completed;    // see make_completed
        std::uint32_t cycles;       // spent in kernels so far, wraps around
        std::uint32_t unused1[13];

        command commands[slots];
    };
    static_assert(sizeof(mailbox) == 128 + mailbox::slots * sizeof(command));

    struct compute_job
    {
        static constexpr std::uint32_t ready = 0x54494c45;

        // written by the main loop, the sequence number last
        std::uint32_t sequence;
        std::uint32_t operation;
        std::uint32_t arguments[command::max_arguments];

        // written by compute processor 1
        std::uint32_t known;    // whether it has a kernel for the operation
        std::uint32_t results[command::max_results];

        // Written by each compute processor: 'ready' once it waits for jobs,
        // then the sequence number of the last job it has finished. 16 bytes
        // apart, the size of a cache line, as each has a cache of its own.
        struct alignas(16) state
        {
            std::uint32_t done;
        } states[num_compute_processors];
    };
    static_assert(compute_job_address + sizeof(compute_job) <= data_address);

    /// Two tiles (1024 floats) of the compute processors, only if there are
    /// programs for them: the lane indices that the program writes when it
    /// starts, and the tile through which the packer stores part of a tile
    /// (see tensix_execution/datapar/detail/device.hpp).
    inline constexpr std::uint32_t tile_bytes = 1024 * 4;
    inline constexpr std::uint32_t lane_index_address = 0xB000;
    inline constexpr std::uint32_t partial_tile_address =
        lane_index_address + tile_bytes;
    static_assert(
        compute_job_address + sizeof(compute_job) <= lane_index_address);
    static_assert(partial_tile_address + tile_bytes <= data_address);

    // The value of mailbox::completed: the number of commands, modulo 2^31, and
    // in the lowest bit whether any of them has failed so far. The application
    // only has to read the status of the commands if that is set.
    namespace detail {

        constexpr std::uint32_t make_completed(
            std::uint32_t const count, bool const failed) noexcept
        {
            return count << 1 | (failed ? 1 : 0);
        }
        constexpr bool has_failed(std::uint32_t const completed) noexcept
        {
            return (completed & 1) != 0;
        }
        // how many more commands than 'before'
        constexpr std::uint32_t completed_since(
            std::uint32_t const completed, std::uint32_t const before) noexcept
        {
            return ((completed >> 1) - before) & 0x7fffffff;
        }
    }    // namespace detail
    static_assert(mailbox_address + sizeof(mailbox) <= buffer_address);

    /// The 64 bytes from which the program sends its completion reports: the
    /// network takes a word for a node (an L2CPU) from the same place within
    /// 64 bytes as its target.
    inline constexpr std::uint32_t report_source_address =
        mailbox_address + sizeof(mailbox);
    static_assert(report_source_address % 64 == 0 &&
        report_source_address + 64 <= buffer_address);
    static_assert(buffer_address + buffer_size <= data_address);

    ///////////////////////////////////////////////////////////////////////////
    /// \brief Names a kernel: the number of its operation, and the types of its
    ///        arguments and of its result.
    ///
    /// Both sides use the same object, for instance
    /// \code
    ///     inline constexpr kernel<float(std::uint32_t, float)> scale{1};
    /// \endcode
    /// Arguments are trivially copyable types of 4 bytes, at most 10. The
    /// result is void or a trivially copyable type of 4, 8, 12 or 16 bytes.
    template <typename Signature>
    struct kernel;

    template <typename R, typename... Ts>
    struct kernel<R(Ts...)>
    {
        static_assert(sizeof...(Ts) <= command::max_arguments,
            "a kernel has at most 10 arguments");
        static_assert(
            ((std::is_trivially_copyable_v<Ts> && sizeof(Ts) == 4) && ...),
            "the arguments of a kernel must be trivially copyable and have 4 "
            "bytes");

        using result_type = R;

        std::uint32_t operation;

        /// Application: the command that runs this kernel
        constexpr command make_command(Ts... ts) const
        {
            return command{operation,
                {__builtin_bit_cast(std::uint32_t, ts)...},
                command_status::success, {}};
        }

        /// Application: the result, from the words of the command
        static constexpr R get_result(std::uint32_t const* words)
        {
            if constexpr (!std::is_void_v<R>)
            {
                result_words w{};
                for (std::size_t i = 0; i != result_size; ++i)
                    w.data[i] = words[i];
                return __builtin_bit_cast(R, w);
            }
        }

        /// Tensix core: call \a f with the arguments of \a c, and store its
        /// result, if the command is for this kernel. Returns whether it is.
        template <typename F>
        bool run(command volatile& c, F&& f) const
        {
            if (c.operation != operation)
                return false;
            run_impl(c, f, std::index_sequence_for<Ts...>());
            return true;
        }

    private:
        static constexpr std::size_t get_result_size()
        {
            if constexpr (std::is_void_v<R>)
            {
                return 1;    // not used
            }
            else
            {
                static_assert(std::is_trivially_copyable_v<R> &&
                        sizeof(R) % 4 == 0 &&
                        sizeof(R) <= 4 * command::max_results,
                    "the result of a kernel must be trivially copyable and "
                    "have 4, 8, 12 or 16 bytes");
                return sizeof(R) / 4;
            }
        }
        static constexpr std::size_t result_size = get_result_size();

        struct result_words
        {
            std::uint32_t data[result_size];
        };

        template <typename F, std::size_t... Is>
        static void run_impl([[maybe_unused]] command volatile& c, F& f,
            std::index_sequence<Is...>)
        {
            if constexpr (std::is_void_v<R>)
            {
                f(get_argument<Ts>(c.arguments[Is])...);
            }
            else
            {
                R const r = f(get_argument<Ts>(c.arguments[Is])...);
                auto const w = __builtin_bit_cast(result_words, r);
                for (std::size_t i = 0; i != result_size; ++i)
                    c.results[i] = w.data[i];
            }
        }

        template <typename T>
        static T get_argument(std::uint32_t const word)
        {
            return __builtin_bit_cast(T, word);
        }
    };

    /// Where a core copies the elements at the ends of its part of a vector, for
    /// its neighbors. The application writes it once, to the memory of each core.
    struct halo_copies
    {
        struct copy
        {
            std::uint32_t position;    // see device_memory::position
            std::uint32_t to;          // the address on the other core
            std::uint32_t from;
            std::uint32_t bytes;
        };
        static constexpr std::uint32_t max_copies = 2;

        std::uint32_t count;
        copy copies[max_copies];
    };

    /// An operation that makes these copies. They are there when the command has
    /// ended. Its argument: the address of halo_copies.
    inline constexpr kernel<void(std::uint32_t)> update_halo_operation{
        0x7ffffffd};

    ///////////////////////////////////////////////////////////////////////////
    // Function objects for the parallel algorithms are identified by the name
    // of their type, without template arguments: those are the types of
    // pointers, which differ between the two sides. Function objects that are
    // called once (see call_program) are identified with their template
    // arguments: both sides compile them from the same header, and the
    // arguments tell the instances of one template apart.
    namespace detail {

        // The names of integer types differ between the two sides: on the
        // Tensix core std::uint32_t is 'long unsigned int', on x86-64
        // 'unsigned int'. In the template arguments of a kernel's type, an
        // integer type is hashed as the fixed width type of its signedness
        // and size on the side that compiles it instead, for instance
        // 'std::uint32_t', as HPX's qualified_name_of names it (a name in
        // namespace std can't be the name of a user's type). Spelled as GCC
        // and Clang write them, the longest first.
        struct integer_spelling
        {
            char const* name;
            std::size_t size;
            bool is_signed;
        };

        inline constexpr integer_spelling integer_spellings[] = {
            {"long long unsigned int", sizeof(unsigned long long), false},
            {"unsigned long long", sizeof(unsigned long long), false},
            {"long long int", sizeof(long long), true},
            {"short unsigned int", sizeof(unsigned short), false},
            {"long unsigned int", sizeof(unsigned long), false},
            {"unsigned short", sizeof(unsigned short), false},
            {"unsigned long", sizeof(unsigned long), false},
            {"unsigned char", sizeof(unsigned char), false},
            {"unsigned int", sizeof(unsigned int), false},
            {"signed char", sizeof(signed char), true},
            {"long long", sizeof(long long), true},
            {"short int", sizeof(short), true},
            {"long int", sizeof(long), true},
            {"short", sizeof(short), true},
            {"long", sizeof(long), true},
            {"int", sizeof(int), true},
        };

        constexpr bool is_identifier_char(char const c) noexcept
        {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_';
        }

        // The length of the integer type's name at p, 0 if there is none.
        // The name has to be a whole word.
        constexpr std::size_t match_integer(
            char const* const p, integer_spelling const& spelling) noexcept
        {
            std::size_t n = 0;
            for (; spelling.name[n] != '\0'; ++n)
            {
                if (p[n] != spelling.name[n])
                    return 0;
            }
            return is_identifier_char(p[n]) ? 0 : n;
        }

        constexpr std::uint32_t hash_char(
            std::uint32_t const hash, char const c) noexcept
        {
            return (hash ^ static_cast<unsigned char>(c)) *
                16777619u;    // FNV-1a
        }

        template <typename F, bool WithArguments = false>
        constexpr std::uint32_t hash_type_name() noexcept
        {
            // "... [with F = name<arguments>; ...]" or "... [F = name]"
            // (WithArguments is in the name as well, after F)
            char const* p = __PRETTY_FUNCTION__;
            while (!(p[0] == 'F' && p[1] == ' ' && p[2] == '=' && p[3] == ' '))
                ++p;

            // The name ends before its template arguments, or before what
            // follows F. Template arguments may have ',' and ';' only inside
            // nested '<' '>', so the depth tells the end.
            std::uint32_t hash = 2166136261u;    // FNV-1a, see hash_char
            int depth = 0;
            for (p += 4; *p != '\0'; ++p)
            {
                if (*p == '<')
                {
                    if (!WithArguments)
                        break;
                    ++depth;
                }
                else if (*p == '>')
                {
                    --depth;
                }
                else if (depth == 0 && (*p == ';' || *p == ',' || *p == ']'))
                {
                    break;
                }
                else if (depth > 0 && !is_identifier_char(p[-1]))
                {
                    // an integer type among the template arguments, see
                    // integer_spellings
                    bool found = false;
                    for (auto const& spelling : integer_spellings)
                    {
                        std::size_t const n = match_integer(p, spelling);
                        if (n == 0)
                            continue;

                        std::size_t const bits = spelling.size * 8;
                        for (char const* t = spelling.is_signed ? "std::int" :
                                                                  "std::uint";
                            *t != '\0'; ++t)
                        {
                            hash = hash_char(hash, *t);
                        }
                        if (bits >= 100)
                            hash = hash_char(
                                hash, static_cast<char>('0' + bits / 100));
                        if (bits >= 10)
                            hash = hash_char(
                                hash, static_cast<char>('0' + bits / 10 % 10));
                        hash =
                            hash_char(hash, static_cast<char>('0' + bits % 10));
                        hash = hash_char(hash, '_');
                        hash = hash_char(hash, 't');
                        p += n - 1;
                        found = true;
                        break;
                    }
                    if (found)
                        continue;
                }
                hash = hash_char(hash, *p);
            }
            return hash;
        }

        // the arguments before those of the function object: the first index,
        // the number of indices, and the index of the element that this core
        // has at the beginning of its part of the vectors (see block_ptr)
        inline constexpr std::size_t block_arguments = 3;
        inline constexpr std::size_t max_function_size =
            (command::max_arguments - block_arguments) * 4;

        // How a command has a function object: the number of arguments before
        // its words, and a bit in its operation that tells the kinds apart
        template <typename F>
        struct function_layout
        {
            static constexpr std::size_t before = block_arguments;
            static constexpr std::uint32_t flag = 0;
        };

        template <typename F, bool WithArguments = false>
        struct type_hash
        {
            static constexpr std::uint32_t value =
                hash_type_name<F, WithArguments>();
        };

        // Has the size as well, to notice if the two sides don't agree: the
        // number of words, whose lower three bits are at bit 24, and the fourth
        // one at bit 30.
        template <typename F, bool WithArguments = false>
        constexpr std::uint32_t function_operation() noexcept
        {
            using layout = function_layout<F>;
            static_assert(std::is_trivially_copyable_v<F> &&
                    sizeof(F) <=
                        (command::max_arguments - layout::before) * 4 &&
                    sizeof(F) % 4 == 0 && alignof(F) <= 4,
                "function objects for Tensix cores must be trivially copyable, "
                "have members of 4 bytes, and at most 28 bytes (36 bytes with "
                "the pointers of a zip_ptr)");
            constexpr auto words = static_cast<std::uint32_t>(sizeof(F) / 4);
            return 0x80000000 | layout::flag | (words & 7) << 24 |
                (words >> 3) << 30 |
                (type_hash<F, WithArguments>::value & 0xffffff);
        }

        // A function object can be followed by an update of a halo, with the same
        // command. Its operation has this bit then, and its first result, which
        // it doesn't need, is the address of halo_copies.
        inline constexpr std::uint32_t update_halo_flag = 1u << 27;

        constexpr bool has_halo_update(std::uint32_t const operation) noexcept
        {
            constexpr std::uint32_t both = 0x80000000 | update_halo_flag;
            return (operation & both) == both;
        }

        template <typename F>
        struct function_words
        {
            std::uint32_t data[sizeof(F) / 4];
        };

        // A function object that is called once, without arguments, and
        // returns a result: the operation of a kernel that is written as a
        // function object (see call_program). It has this bit, so that it can't
        // be mistaken for a function object of an algorithm.
        inline constexpr std::uint32_t call_flag = 1u << 28;

        template <typename F>
        constexpr std::uint32_t call_operation() noexcept
        {
            return function_operation<F, true>() | call_flag;
        }

        // The result of such a function object: void, or trivially copyable
        // with 4, 8, 12 or 16 bytes
        template <typename F>
        using call_result_t = decltype(std::declval<F const&>()());

        template <typename R>
        constexpr bool is_call_result() noexcept
        {
            if constexpr (std::is_void_v<R>)
                return true;
            else
                return std::is_trivially_copyable_v<R> && sizeof(R) % 4 == 0 &&
                    sizeof(R) <= 4 * command::max_results;
        }

        template <typename F, typename = void>
        struct is_call_object : std::false_type
        {
        };

        template <typename F>
        struct is_call_object<F, std::void_t<call_result_t<F>>>
          : std::bool_constant<std::is_trivially_copyable_v<F> &&
                sizeof(F) <= max_function_size && sizeof(F) % 4 == 0 &&
                alignof(F) <= 4 && is_call_result<call_result_t<F>>()>
        {
        };
    }    // namespace detail

    /// \brief Whether \a F can be a kernel written as a function object (see
    ///        call_kernel): trivially copyable, with members of 4 bytes and at
    ///        most 28 bytes, and a call operator without arguments that
    ///        returns void or a trivially copyable result of 4, 8, 12 or 16
    ///        bytes.
    template <typename F>
    struct is_call_kernel : detail::is_call_object<F>
    {
    };

    template <typename F>
    inline constexpr bool is_call_kernel_v = is_call_kernel<F>::value;

    /// \brief A kernel written as a function object: the application's side.
    ///
    /// The members of the function object are its arguments, and the result
    /// of its call operator is its result. It is compiled twice from the same
    /// source, for the CPU of the application and for the Tensix cores, where
    /// call_program runs it. Its operation is a hash of the name of its type
    /// and its size, as for the function objects of the algorithms.
    ///
    /// tensix_executor uses this for any such function object; the
    /// application doesn't need it itself.
    template <typename F>
    struct call_kernel
    {
        static_assert(detail::is_call_object<F>::value,
            "a kernel written as a function object must be trivially "
            "copyable, have members of 4 bytes and at most 28 bytes, and "
            "return void or a trivially copyable result of 4, 8, 12 or 16 "
            "bytes");

        using result_type = detail::call_result_t<F>;

        /// The number under which the program on the Tensix cores runs it.
        /// The same for all function objects of type F, so it also tells the
        /// kernels of an application apart.
        static constexpr std::uint32_t operation = detail::call_operation<F>();

        F function;

        /// The command that runs this kernel: its operation, and the bytes of
        /// the function object as its arguments
        constexpr command make_command() const
        {
            auto const w =
                __builtin_bit_cast(detail::function_words<F>, function);
            command c{operation, {}, command_status::success, {}};
            for (std::size_t i = 0; i != sizeof(F) / 4; ++i)
                c.arguments[i] = w.data[i];
            return c;
        }

        /// The result, from the words of the command
        static constexpr result_type get_result(std::uint32_t const* words)
        {
            if constexpr (!std::is_void_v<result_type>)
            {
                struct result_words
                {
                    std::uint32_t data[sizeof(result_type) / 4];
                } r{};
                for (std::size_t i = 0; i != sizeof(result_type) / 4; ++i)
                    r.data[i] = words[i];
                return __builtin_bit_cast(result_type, r);
            }
        }
    };

    /// \brief Calls a function object with an element instead of its index. This
    ///        is what runs on the Tensix cores for algorithms whose iterators
    ///        are those of a vector in their memory.
    ///
    /// The program on the Tensix cores needs it for each such function object:
    /// \code
    ///     function_program<for_each_element<scale, block_ptr<float>>>
    /// \endcode
    template <typename F, typename Pointer>
    struct for_each_element
    {
        Pointer data;
        [[no_unique_address]] F function;

        void operator()(std::uint32_t const i) const
        {
            function(data[i]);
        }
    };

    namespace detail {

        template <typename F, typename Pointer>
        struct type_hash<for_each_element<F, Pointer>>
        {
            static constexpr std::uint32_t value =
                (hash_type_name<F>() ^ 1) * 16777619u;
        };
    }    // namespace detail
}    // namespace hpx::tensix::experimental
