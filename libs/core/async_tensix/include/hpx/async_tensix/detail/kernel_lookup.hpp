//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/detail/kernel_lookup.hpp
///
/// How tensix_executor finds what it is given in the kernel list of the
/// kernel's namespace (see kernel_list and HPX_TENSIX_KERNELS): whether a
/// function object is in it, and which entry call<f, Args...> a lambda is
/// called through, for hpx::async(exec, app::twice, 5u).

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/kernel/kernel_list.hpp>

#include <cstddef>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <tuple>
#include <type_traits>
#include <utility>
#endif

namespace hpx::tensix::experimental::detail {

    // Whether a namespace has a kernel list: argument dependent lookup found
    // the function template of its HPX_TENSIX_KERNELS. Without one, the
    // program is made with CALL and FUNCTION of add_hpx_tensix_program, which
    // the application can't see, so nothing can be checked.
    template <typename F>
    inline constexpr bool has_kernel_list_v =
        !std::is_same_v<kernel_list_of_t<F>, no_kernel_list>;

    // Whether F is an entry of the list of its own: a kernel written as a
    // function object, or algorithm<F> for the parallel algorithms
    template <typename F, typename List>
    inline constexpr bool in_kernel_list_v = false;

    template <typename F, typename... Entries>
    inline constexpr bool in_kernel_list_v<F, kernel_list<Entries...>> =
        (std::is_same_v<F, Entries> || ...);

    ///////////////////////////////////////////////////////////////////////////
    // What an entry of the list says about calling a function object of type
    // F with arguments of the types Ts: nothing, if it isn't call<f, ...>
    // with f of type F
    template <typename Entry, typename F, typename... Ts>
    struct call_entry_match
    {
        static constexpr bool for_function = false;
        static constexpr bool exact = false;
        static constexpr bool convertible = false;
    };

    template <auto& V, typename... Args, typename F, typename... Ts>
    struct call_entry_match<call<V, Args...>, F, Ts...>
    {
        static constexpr bool for_function =
            std::is_same_v<std::remove_cvref_t<decltype(V)>, F>;

    private:
        static consteval bool arguments_are_exact() noexcept
        {
            if constexpr (sizeof...(Ts) != sizeof...(Args))
                return false;
            else
                return (std::is_same_v<std::decay_t<Ts>, Args> && ...);
        }

        static consteval bool arguments_convert() noexcept
        {
            if constexpr (sizeof...(Ts) != sizeof...(Args))
                return false;
            else
                return (std::is_convertible_v<Ts, Args> && ...);
        }

    public:
        static constexpr bool exact = for_function && arguments_are_exact();
        static constexpr bool convertible = for_function && arguments_convert();
    };

    // The entry of the list through which F is called with arguments of the
    // types Ts: the one whose argument types are those of the arguments, or
    // else the only one the arguments convert to. Two entries the arguments
    // convert to are ambiguous: call<twice, std::uint32_t> and
    // call<twice, float> for an int.
    template <typename F, typename List, typename... Ts>
    struct find_call_entry
    {
        static constexpr bool for_function = false;
    };

    template <typename F, typename... Entries, typename... Ts>
    struct find_call_entry<F, kernel_list<Entries...>, Ts...>
    {
        // whether the list has entries call<f, ...> for F at all
        static constexpr bool for_function =
            (call_entry_match<Entries, F, Ts...>::for_function || ...);

        // (the folds start with 0 for an empty list)
        static constexpr std::size_t exact_count = (std::size_t(0) + ... +
            std::size_t(call_entry_match<Entries, F, Ts...>::exact));
        static constexpr std::size_t convertible_count = (std::size_t(0) + ... +
            std::size_t(call_entry_match<Entries, F, Ts...>::convertible));

    private:
        // the position of the first entry that is exact, or else that the
        // arguments convert to
        static consteval std::size_t index() noexcept
        {
            // one more element, so that the arrays never are empty
            constexpr bool exact[] = {
                call_entry_match<Entries, F, Ts...>::exact..., false};
            constexpr bool convertible[] = {
                call_entry_match<Entries, F, Ts...>::convertible..., false};
            for (std::size_t i = 0; i != sizeof...(Entries); ++i)
            {
                if (exact_count != 0 ? exact[i] : convertible[i])
                    return i;
            }
            return 0;
        }

    public:
        static constexpr bool found =
            exact_count != 0 || convertible_count == 1;

        // (void after the entries: the first element exists in any case)
        using type =
            std::tuple_element_t<index(), std::tuple<Entries..., void>>;
    };

    // Whether tensix_executor calls F with the arguments Ts through an entry
    // call<f, Args...> of the kernel list of F's namespace
    template <typename F, typename... Ts>
    inline constexpr bool is_listed_call_v =
        find_call_entry<F, kernel_list_of_t<F>, Ts...>::for_function;

    // The kernel for hpx::async(exec, f, ts...): the entry call<f, Args...>
    // of the list, with the arguments
    template <typename F, typename... Ts>
    constexpr auto bind_call(F const&, Ts&&... ts)
    {
        using lookup = find_call_entry<F, kernel_list_of_t<F>, Ts...>;

        static_assert(lookup::convertible_count != 0,
            "the kernel list of this lambda (HPX_TENSIX_KERNELS) has no entry "
            "call<f, Args...> for it whose argument types the arguments "
            "convert to");
        static_assert(
            lookup::exact_count != 0 || lookup::convertible_count <= 1,
            "the arguments convert to the argument types of more than one "
            "entry call<f, Args...> of the kernel list for this lambda: pass "
            "arguments of the types of one of them");

        return lookup::type::make(HPX_FORWARD(Ts, ts)...);
    }
}    // namespace hpx::tensix::experimental::detail
