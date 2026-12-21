//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/kernel/zip_ptr.hpp
///
/// The pointer of for_each_element for algorithms over a zip_iterator. Plain
/// C++, like the rest of kernel/: the program on the Tensix cores includes it
/// too.

#pragma once

#include "kernel_list.hpp"
#include "protocol.hpp"

#include <cstdint>
#include <tuple>

namespace hpx::tensix::experimental {

    /// \brief A pointer to the elements of several vectors at once: what a
    ///        hpx::util::zip_iterator over their iterators is on a Tensix core.
    ///
    /// Its elements are tuples of references. A function object for them uses
    /// get without a namespace, which finds the function for the tuple on each
    /// side:
    /// \code
    ///     // next, middle, left, right
    ///     struct smooth
    ///     {
    ///         template <typename Tuple>
    ///         void operator()(Tuple&& t) const
    ///         {
    ///             get<0>(t) = get<1>(t) +
    ///                 0.25f * (get<2>(t) - 2.0f * get<1>(t) + get<3>(t));
    ///         }
    ///     };
    ///
    ///     // the program on the Tensix cores
    ///     using in = block_ptr<float const>;
    ///     function_program<for_each_element<smooth,
    ///         zip_ptr<block_ptr<float>, in, in, in>>>
    /// \endcode
    ///
    /// Each pointer needs 4 of the 28 bytes that a function object has, so 7
    /// pointers leave no room for its members.
    template <typename... Pointers>
    struct zip_ptr
    {
        static_assert(sizeof...(Pointers) != 0);

        // the pointers, one word each and in this order
        detail::packed_arguments<Pointers...> pointers;

        auto operator[](std::uint32_t const i) const
        {
            return pointers.apply([i](auto const&... p) {
                return std::tuple<decltype(p[i])...>(p[i]...);
            });
        }
    };

    namespace detail {

        // The number of the pointers is part of the operation, as the size is.
        template <typename F, typename... Pointers>
        struct type_hash<for_each_element<F, zip_ptr<Pointers...>>>
        {
            static constexpr std::uint32_t value =
                (hash_type_name<F>() ^ 2) * 16777619u;
        };
    }    // namespace detail
}    // namespace hpx::tensix::experimental
