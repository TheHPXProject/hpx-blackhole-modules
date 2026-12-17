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

    /// The memory from here to l1_size belongs to the application.
    inline constexpr std::uint32_t data_address = 0x10000;
    inline constexpr std::uint32_t l1_size = 1536 * 1024;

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

    /// A ring of commands. The application writes 'submitted' after the
    /// commands, the Tensix core writes 'completed' after the results.
    struct mailbox
    {
        static constexpr std::uint32_t slots = 16;
        static constexpr std::uint32_t ready = 0x48505821;

        // written by the application
        std::uint32_t submitted;
        std::uint32_t unused0[15];

        // written by the Tensix core
        std::uint32_t started;      // 'ready' once the program runs
        std::uint32_t completed;    // see make_completed
        std::uint32_t cycles;       // spent in kernels so far, wraps around
        std::uint32_t unused1[13];

        command commands[slots];
    };
    static_assert(sizeof(mailbox) == 128 + mailbox::slots * sizeof(command));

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
    // Function objects for the parallel algorithms. They are identified by the
    // name of their type, without template arguments: those are the types of
    // pointers, which differ between the two sides.
    namespace detail {

        template <typename F>
        constexpr std::uint32_t hash_type_name() noexcept
        {
            // "... [with F = name<arguments>; ...]" or "... [F = name]"
            char const* p = __PRETTY_FUNCTION__;
            while (!(p[0] == 'F' && p[1] == ' ' && p[2] == '=' && p[3] == ' '))
                ++p;

            std::uint32_t hash = 2166136261u;    // FNV-1a
            for (p += 4; *p != '<' && *p != ';' && *p != ']'; ++p)
                hash = (hash ^ static_cast<unsigned char>(*p)) * 16777619u;
            return hash;
        }

        // the arguments before those of the function object: the first index,
        // the number of indices, and the index of the element that this core
        // has at the beginning of its part of the vectors (see block_ptr)
        inline constexpr std::size_t block_arguments = 3;
        inline constexpr std::size_t max_function_size =
            (command::max_arguments - block_arguments) * 4;

        template <typename F>
        struct type_hash
        {
            static constexpr std::uint32_t value = hash_type_name<F>();
        };

        // Has the size as well, to notice if the two sides don't agree.
        template <typename F>
        constexpr std::uint32_t function_operation() noexcept
        {
            static_assert(std::is_trivially_copyable_v<F> &&
                    sizeof(F) <= max_function_size && sizeof(F) % 4 == 0 &&
                    alignof(F) <= 4,
                "function objects for Tensix cores must be trivially copyable, "
                "have members of 4 bytes, and at most 28 bytes");
            return 0x80000000 |
                static_cast<std::uint32_t>(sizeof(F) / 4) << 24 |
                (type_hash<F>::value & 0xffffff);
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
    }    // namespace detail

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
