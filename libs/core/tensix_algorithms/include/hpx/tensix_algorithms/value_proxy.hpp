//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/value_proxy.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/block_layout.hpp>
#include <hpx/modules/algorithms.hpp>

#include <cstddef>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <type_traits>
#endif

namespace hpx::tensix::experimental {

    /// \brief The reference type of block_allocator: one element in the memory
    ///        of a Tensix core.
    ///
    /// Each use is an access to that memory, so copy whole ranges instead where
    /// possible, for instance with hpx::copy.
    HPX_CXX_CORE_EXPORT template <typename T>
    class value_proxy
    {
        using value_type = std::remove_const_t<T>;

    public:
        value_proxy(
            detail::block_layout* layout, std::size_t const index) noexcept
          : layout_(layout)
          , index_(index)
        {
        }

        value_proxy(value_proxy const&) = default;

        template <typename U>
            requires(std::is_same_v<T, U const>)
        value_proxy(value_proxy<U> const& rhs) noexcept
          : layout_(rhs.layout_)
          , index_(rhs.index_)
        {
        }

        // like a reference, these assign the element
        value_proxy const& operator=(value_type const& value) const
            requires(!std::is_const_v<T>)
        {
            layout_->write(index_, 1, &value);
            return *this;
        }
        // NOLINTNEXTLINE(bugprone-unhandled-self-assignment)
        value_proxy& operator=(value_proxy const& rhs)
        {
            static_assert(!std::is_const_v<T>);
            value_type const value = rhs;
            layout_->write(index_, 1, &value);
            return *this;
        }

        operator value_type() const
        {
            value_type value;
            layout_->read(index_, 1, &value);
            return value;
        }

    private:
        template <typename U>
        friend class value_proxy;

        detail::block_layout* layout_;
        std::size_t index_;
    };
}    // namespace hpx::tensix::experimental

namespace hpx::traits {

    /// \cond NOINTERNAL
    template <typename T>
    struct is_value_proxy<hpx::tensix::experimental::value_proxy<T>>
      : std::true_type
    {
    };

    template <typename T>
    struct proxy_value<hpx::tensix::experimental::value_proxy<T>>
    {
        using type = std::remove_const_t<T>;
    };
    /// \endcond
}    // namespace hpx::traits

/// \cond NOINTERNAL
// lets iterators with this reference type be standard iterators
template <typename T, typename U, template <typename> typename TQual,
    template <typename> typename UQual>
    requires(std::is_same_v<std::remove_const_t<T>, U>)
struct std::basic_common_reference<hpx::tensix::experimental::value_proxy<T>, U,
    TQual, UQual>
{
    using type = U;
};

template <typename T, typename U, template <typename> typename TQual,
    template <typename> typename UQual>
    requires(std::is_same_v<std::remove_const_t<U>, T>)
struct std::basic_common_reference<T, hpx::tensix::experimental::value_proxy<U>,
    TQual, UQual>
{
    using type = T;
};
/// \endcond
