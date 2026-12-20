//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/kernel/bind_kernel.hpp
///
/// The call kernel for a call of a lambda of a kernel list, f(ts...), as a
/// function object of its own. tensix_executor does this for
/// hpx::async(exec, app::twice, 5u); executors built on top of it, which
/// run a kernel either on the Tensix cores or on the CPUs, need the kernel
/// object itself: it runs in both places, and its type tells the kernel's
/// number.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/kernel_lookup.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>

#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <type_traits>
#endif

namespace hpx::tensix::experimental {

    /// Whether f(ts...) is a call through an entry call<f, Args...> of the
    /// kernel list of the namespace of F (HPX_TENSIX_KERNELS): there is an
    /// entry for f whose argument types the arguments convert to.
    template <typename F, typename... Ts>
    inline constexpr bool is_listed_call_v =
        detail::is_listed_call_v<std::remove_cvref_t<F>, Ts...>;

    /// The call kernel that calls f with ts...
    ///
    /// For a lambda of a kernel list, this is its entry call<f, Args...>
    /// holding the arguments: the one with the arguments' types, else the
    /// only one they convert to (a compile error names the other cases).
    /// Another call kernel given without arguments is returned as it is, so
    /// that both can be handled the same way.
    ///
    /// \returns a trivially copyable function object; calling it without
    ///          arguments on the host gives the result of f(ts...), and
    ///          tensix_executor runs it on a Tensix core
    template <typename F, typename... Ts>
    constexpr auto bind_kernel(F const& f, Ts&&... ts)
    {
        // the list comes first: a lambda without captures and arguments,
        // listed as call<f>, is a call kernel of its own as well
        if constexpr (!is_listed_call_v<F, Ts...> && sizeof...(Ts) == 0 &&
            is_call_kernel_v<F>)
        {
            return f;
        }
        else
        {
            using lookup =
                detail::find_call_entry<F, detail::kernel_list_of_t<F>, Ts...>;

            static_assert(lookup::convertible_count != 0,
                "the kernel list of this lambda (HPX_TENSIX_KERNELS) has no "
                "entry call<f, Args...> for it whose argument types the "
                "arguments convert to");
            static_assert(
                lookup::exact_count != 0 || lookup::convertible_count <= 1,
                "the arguments convert to the argument types of more than "
                "one entry call<f, Args...> of the kernel list for this "
                "lambda: pass arguments of the types of one of them");

            return lookup::type::make(HPX_FORWARD(Ts, ts)...);
        }
    }
}    // namespace hpx::tensix::experimental
