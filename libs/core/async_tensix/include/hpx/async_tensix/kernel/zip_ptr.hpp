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

#include <cstddef>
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
    /// The pointers and the members of the function object have 36 bytes: at
    /// most 9 pointers, as a stencil in three dimensions needs them, or fewer
    /// and members of 4 bytes.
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

        // Each pointer has the address of its first element, so the indices
        // start at 0. The only argument before the function object is their
        // number.
        template <typename F, typename... Pointers>
        struct function_layout<for_each_element<F, zip_ptr<Pointers...>>>
        {
            static constexpr std::size_t before = 1;
            static constexpr std::uint32_t flag = 1u << 29;
        };

        template <typename F, typename... Pointers>
        struct type_hash<for_each_element<F, zip_ptr<Pointers...>>>
        {
            static constexpr std::uint32_t value = hash_type_name<F>();
        };
    }    // namespace detail
}    // namespace hpx::tensix::experimental
