//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/transfer.hpp
///
/// Lets HPX's algorithms copy whole blocks between the memory of the
/// application and that of the Tensix cores, instead of single elements.

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/algorithms.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/tensix_algorithms/block_allocator.hpp>

#include <cstddef>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <algorithm>
#include <iterator>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace hpx::tensix::experimental::detail {

    HPX_CXX_CORE_EXPORT template <typename Iterator>
    inline constexpr bool is_target_iterator_v = false;

    template <typename T>
    inline constexpr bool is_target_iterator_v<target_ptr<T>> = true;

    template <typename T, typename U>
    inline constexpr bool is_target_iterator_v<
        hpx::compute::detail::iterator<T, block_allocator<U>>> = true;

    HPX_CXX_CORE_EXPORT template <typename T>
    target_ptr<T> get_target_ptr(target_ptr<T> const& p) noexcept
    {
        return p;
    }
    HPX_CXX_CORE_EXPORT template <typename T, typename U>
    target_ptr<U> get_target_ptr(
        hpx::compute::detail::iterator<T, block_allocator<U>> const&
            it) noexcept
    {
        return it.base();
    }

    // can be copied as bytes, to or from elements of type T
    HPX_CXX_CORE_EXPORT template <typename Iterator, typename T>
    inline constexpr bool is_contiguous_v =
        hpx::traits::is_contiguous_iterator_v<Iterator> &&
        std::is_same_v<
            std::remove_cvref_t<hpx::traits::iter_reference_t<Iterator>>, T> &&
        std::is_lvalue_reference_v<hpx::traits::iter_reference_t<Iterator>>;

    HPX_CXX_CORE_EXPORT struct copy_to_host
    {
        template <typename InIter, typename OutIter>
        static hpx::parallel::util::in_out_result<InIter, OutIter> call(
            InIter first, std::size_t const count, OutIter dest)
        {
            using value_type = hpx::traits::iter_value_t<InIter>;
            if (count != 0)
            {
                auto const from = detail::get_target_ptr(first);
                if constexpr (is_contiguous_v<OutIter, value_type>)
                {
                    from.layout()->read(
                        from.index(), count, std::addressof(*dest));
                    std::advance(dest, count);
                }
                else
                {
                    std::vector<value_type> values(count);
                    from.layout()->read(from.index(), count, values.data());
                    dest =
                        std::copy(values.begin(), values.end(), HPX_MOVE(dest));
                }
                std::advance(first, count);
            }
            return {HPX_MOVE(first), HPX_MOVE(dest)};
        }
    };

    HPX_CXX_CORE_EXPORT struct copy_to_target
    {
        template <typename InIter, typename OutIter>
        static hpx::parallel::util::in_out_result<InIter, OutIter> call(
            InIter first, std::size_t const count, OutIter dest)
        {
            using value_type = hpx::traits::iter_value_t<OutIter>;
            if (count != 0)
            {
                auto const to = detail::get_target_ptr(dest);
                if constexpr (is_contiguous_v<InIter, value_type>)
                {
                    to.layout()->write(
                        to.index(), count, std::addressof(*first));
                    std::advance(first, count);
                }
                else
                {
                    std::vector<value_type> values;
                    values.reserve(count);
                    for (std::size_t i = 0; i != count; ++i, (void) ++first)
                        values.push_back(static_cast<value_type>(*first));
                    to.layout()->write(to.index(), count, values.data());
                }
                std::advance(dest, count);
            }
            return {HPX_MOVE(first), HPX_MOVE(dest)};
        }
    };

    // The Tensix cores can't reach each other's memory yet, so this goes through
    // that of the application.
    HPX_CXX_CORE_EXPORT struct copy_between_targets
    {
        template <typename InIter, typename OutIter>
        static hpx::parallel::util::in_out_result<InIter, OutIter> call(
            InIter first, std::size_t const count, OutIter dest)
        {
            std::vector<hpx::traits::iter_value_t<InIter>> values(count);
            auto const in =
                copy_to_host::call(HPX_MOVE(first), count, values.begin());
            auto const out =
                copy_to_target::call(values.begin(), count, HPX_MOVE(dest));
            return {in.in, out.out};
        }
    };

    HPX_CXX_CORE_EXPORT template <typename Copy>
    struct target_pointer_tag : hpx::traits::general_pointer_tag
    {
    };
}    // namespace hpx::tensix::experimental::detail

/// \cond NOINTERNAL
namespace hpx::traits {

    template <typename Source, typename Dest>
        requires(
            hpx::tensix::experimental::detail::is_target_iterator_v<Source> ||
            hpx::tensix::experimental::detail::is_target_iterator_v<Dest>)
    struct pointer_copy_category<Source, Dest>
    {
        static constexpr bool from_target =
            hpx::tensix::experimental::detail::is_target_iterator_v<Source>;
        static constexpr bool to_target =
            hpx::tensix::experimental::detail::is_target_iterator_v<Dest>;

        using type = hpx::tensix::experimental::detail::target_pointer_tag<
            std::conditional_t<from_target && to_target,
                hpx::tensix::experimental::detail::copy_between_targets,
                std::conditional_t<from_target,
                    hpx::tensix::experimental::detail::copy_to_host,
                    hpx::tensix::experimental::detail::copy_to_target>>>;
    };
}    // namespace hpx::traits

namespace hpx::parallel::util::detail {

    template <typename Copy>
    struct copy_helper<
        hpx::tensix::experimental::detail::target_pointer_tag<Copy>>
    {
        template <typename InIter, typename Sent, typename OutIter>
        static in_out_result<InIter, OutIter> call(
            InIter first, Sent last, OutIter dest)
        {
            if constexpr (std::forward_iterator<InIter>)
            {
                auto const count = static_cast<std::size_t>(
                    parallel::detail::distance(first, last));
                return Copy::call(HPX_MOVE(first), count, HPX_MOVE(dest));
            }
            else
            {
                // can be read only once
                return copy_helper<hpx::traits::general_pointer_tag>::call(
                    HPX_MOVE(first), HPX_MOVE(last), HPX_MOVE(dest));
            }
        }
    };

    template <typename Copy>
    struct copy_n_helper<
        hpx::tensix::experimental::detail::target_pointer_tag<Copy>>
    {
        template <typename InIter, typename OutIter>
        static in_out_result<InIter, OutIter> call(
            InIter first, std::size_t const count, OutIter dest)
        {
            return Copy::call(HPX_MOVE(first), count, HPX_MOVE(dest));
        }
    };
}    // namespace hpx::parallel::util::detail
/// \endcond
