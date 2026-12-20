//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/kernel/kernel_list.hpp
///
/// The list of the kernels of a header, for the program on the Tensix cores
/// and for the application. Plain C++, like the rest of kernel/: the program
/// on the Tensix cores includes it too.
///
/// \code
///     // kernels.hpp, included by the application and by the program
///     namespace app {
///         struct scale { float value, factor; float operator()() const; };
///         template <unsigned F> struct times { std::uint32_t value; ... };
///         inline constexpr auto twice = [](std::uint32_t x) { return x + x; };
///
///         HPX_TENSIX_KERNELS(scale, times<2>,
///             tensix::call<twice, std::uint32_t>,
///             tensix::algorithm<set_index<tensix::block_ptr<float>>>);
///     }
///
///     # CMakeLists.txt
///     add_hpx_tensix_program(app_kernels HEADER kernels.hpp NAMESPACE app ...)
///
///     // the application
///     hpx::async(exec, app::scale{2.0f, 3.0f});
///     hpx::async(exec, app::twice, 5u);
/// \endcode

#pragma once

#include "protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace hpx::tensix::experimental {

    /// \brief The kernels that a program for the Tensix cores serves.
    ///
    /// An entry is one of
    /// - a kernel written as a function object (see call_kernel), called once,
    ///   with its members as the arguments,
    /// - call<f, Args...>: a function object without state, for instance a
    ///   lambda without captures, held by a variable at namespace scope,
    ///   called once with arguments of the types Args,
    /// - algorithm<F>: a function object for the parallel algorithms, called
    ///   for each index, with the types of the Tensix core (block_ptr<T> or T*
    ///   for its pointers), see function_program.
    ///
    /// Each instance of a template is an entry of its own. Usually written
    /// with HPX_TENSIX_KERNELS, which also lets the application find the list.
    template <typename... Entries>
    struct kernel_list
    {
    };

    /// \brief An entry of kernel_list: a function object for the parallel
    ///        algorithms, see function_program.
    template <typename F>
    struct algorithm
    {
        using type = F;
    };

    /// Defined only for the Tensix core, see kernel/program.hpp. Declared
    /// here as well, so that a header that both sides include can name it in
    /// an entry algorithm<F> of its list.
    template <typename T>
    class block_ptr;

    namespace detail {

        // The arguments of call: a member for each, all of 4 bytes, so that
        // they follow each other without padding, as the members of a kernel
        // written as a function object do. Nested instead of a tuple, whose
        // layout isn't specified.
        template <typename... Args>
        struct packed_arguments;

        // A kernel written as a function object needs at least one word.
        template <>
        struct packed_arguments<>
        {
            std::uint32_t unused = 0;

            template <typename G>
            constexpr decltype(auto) apply(G const& g) const
            {
                return g();
            }
        };

        template <typename A>
        struct packed_arguments<A>
        {
            A first;

            template <typename G>
            constexpr decltype(auto) apply(G const& g) const
            {
                return g(first);
            }
        };

        template <typename A, typename B, typename... Rest>
        struct packed_arguments<A, B, Rest...>
        {
            A first;
            packed_arguments<B, Rest...> rest;

            template <typename G>
            constexpr decltype(auto) apply(G const& g) const
            {
                return rest.apply(
                    [&](auto const&... others) { return g(first, others...); });
            }
        };

        constexpr packed_arguments<> pack_arguments() noexcept
        {
            return {};
        }

        template <typename A, typename... Rest>
        constexpr packed_arguments<A, Rest...> pack_arguments(
            A const& first, Rest const&... rest) noexcept
        {
            if constexpr (sizeof...(Rest) == 0)
                return {first};
            else
                return {first, pack_arguments(rest...)};
        }
    }    // namespace detail

    /// \brief An entry of kernel_list, and the kernel that the application
    ///        sends for it: calls \a F once with the arguments.
    ///
    /// \a F is a variable at namespace scope that holds a function object
    /// without state, such as a lambda without captures. It is called by its
    /// type (a function object without state can be made anywhere), so the
    /// program never needs the variable itself: it can't have global data.
    ///
    /// Not a function: the application finds the list through the type of
    /// what it calls, by argument dependent lookup, which for a function
    /// looks only in the namespaces of its parameter and result types. Hold a
    /// function in a lambda instead. Its name is part of the kernel's number, which is
    /// therefore the same for both sides. The arguments are trivially
    /// copyable types of 4 bytes, at most 7.
    ///
    /// The application doesn't make these itself: tensix_executor makes one
    /// from hpx::async(exec, f, args...) with the entry of f in the list.
    template <auto& F, typename... Args>
    struct call
    {
        using function_type = std::remove_cvref_t<decltype(F)>;

        static_assert(std::is_empty_v<function_type> &&
                std::is_default_constructible_v<function_type>,
            "call needs a function object without state, such as a lambda "
            "without captures; hold a function in a lambda");
        static_assert(
            ((std::is_trivially_copyable_v<Args> && sizeof(Args) == 4) && ...),
            "the arguments of call are trivially copyable types of 4 bytes");

        detail::packed_arguments<Args...> arguments;

        /// The kernel for these arguments
        static constexpr call make(Args const&... args)
        {
            return call{detail::pack_arguments(args...)};
        }

        constexpr decltype(auto) operator()() const
        {
            return arguments.apply(function_type{});
        }
    };

    namespace detail {

        // The operation of an entry of kernel_list: algorithm<F> as the
        // algorithms send it, the others as call_kernel does
        template <typename Entry>
        struct entry_operation
        {
            static constexpr std::uint32_t value = call_operation<Entry>();
        };

        template <typename Entry>
        inline constexpr bool is_algorithm_v = false;

        template <typename F>
        inline constexpr bool is_algorithm_v<algorithm<F>> = true;

        template <typename F>
        struct entry_operation<algorithm<F>>
        {
            static constexpr std::uint32_t value = function_operation<F>();
        };

        // Whether the entries of a list have different operations. Call
        // kernels have call_flag, the others don't, so the two kinds never
        // have the same.
        template <typename... Entries>
        constexpr bool different_operations() noexcept
        {
            if constexpr (sizeof...(Entries) < 2)
            {
                return true;
            }
            else
            {
                std::uint32_t const all[] = {
                    entry_operation<Entries>::value...};
                for (std::size_t i = 0; i != sizeof...(Entries); ++i)
                {
                    for (std::size_t k = 0; k != i; ++k)
                    {
                        if (all[i] == all[k])
                            return false;
                    }
                }
                return true;
            }
        }

        // What hpx_tensix_kernels(f) gives for a kernel whose namespace has
        // no HPX_TENSIX_KERNELS: the variadic overload is the worst match,
        // argument dependent lookup finds the namespace's function template
        // if there is one.
        struct no_kernel_list
        {
        };

        no_kernel_list hpx_tensix_kernels(...);

        template <typename F>
        using kernel_list_of_t =
            decltype(hpx_tensix_kernels(std::declval<F const&>()));
    }    // namespace detail
}    // namespace hpx::tensix::experimental

/// \brief Lists the kernels of the current namespace, see kernel_list: the
///        type tensix_kernels, which add_hpx_tensix_program(... NAMESPACE)
///        makes a program of, and a function that only exists to be found by
///        argument dependent lookup for the types of the namespace, so that
///        tensix_executor finds the list for a kernel it is given.
///
/// A closure type belongs to the namespace that encloses the lambda, so the
/// lookup finds the list for lambdas too.
///
/// The entries algorithm<F> have the types of the Tensix core, whose numbers
/// can't be computed on the host (its pointers have another size), so
/// list_program checks on the Tensix core that the numbers are different.
#define HPX_TENSIX_KERNELS(...)                                                \
    using tensix_kernels =                                                     \
        ::hpx::tensix::experimental::kernel_list<__VA_ARGS__>;                 \
    template <typename HpxTensixKernel>                                        \
    tensix_kernels hpx_tensix_kernels(HpxTensixKernel const&) /**/
