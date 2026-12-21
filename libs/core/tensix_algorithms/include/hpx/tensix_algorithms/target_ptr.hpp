//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/target_ptr.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/block_layout.hpp>
#include <hpx/async_tensix/device_ptr.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/tensix_algorithms/value_proxy.hpp>

#include <cstddef>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <iterator>
#include <type_traits>
#endif

namespace hpx::tensix::experimental {

    /// \brief The pointer type of block_allocator.
    ///
    /// It knows on which target each element is, so the application can access
    /// them. Function objects for the Tensix cores get a device_ptr instead,
    /// see device_ptr().
    HPX_CXX_CORE_EXPORT template <typename T>
    class target_ptr
      : public hpx::util::iterator_facade<target_ptr<T>, T,
            std::random_access_iterator_tag, value_proxy<T>>
    {
    public:
        // see compute::detail::iterator
        using use_brackets_proxy = std::false_type;

        target_ptr() = default;
        target_ptr(std::nullptr_t) noexcept {}

        /// \cond NOINTERNAL
        target_ptr(
            detail::block_layout* layout, std::size_t const index) noexcept
          : layout_(layout)
          , index_(index)
        {
        }
        /// \endcond

        template <typename U>
            requires(std::is_same_v<T, U const>)
        target_ptr(target_ptr<U> const& rhs) noexcept
          : layout_(rhs.layout())
          , index_(rhs.index())
        {
        }

        explicit operator bool() const noexcept
        {
            return layout_ != nullptr;
        }
        friend bool operator==(target_ptr const& lhs, std::nullptr_t) noexcept
        {
            return lhs.layout_ == nullptr;
        }

        /// For the function objects that run on the Tensix cores
        tensix::experimental::device_ptr<T> device_ptr() const noexcept
        {
            using pointer = tensix::experimental::device_ptr<T>;
            return layout_ == nullptr ? pointer() :
                                        pointer(layout_->address()) +
                    static_cast<std::ptrdiff_t>(index_);
        }

        /// \cond NOINTERNAL
        detail::block_layout* layout() const noexcept
        {
            return layout_;
        }
        std::size_t index() const noexcept
        {
            return index_;
        }
        /// \endcond

    private:
        friend class hpx::util::iterator_core_access;

        value_proxy<T> dereference() const noexcept
        {
            return value_proxy<T>(layout_, index_);
        }
        bool equal(target_ptr const& rhs) const noexcept
        {
            return layout_ == rhs.layout_ && index_ == rhs.index_;
        }
        void increment() noexcept
        {
            ++index_;
        }
        void decrement() noexcept
        {
            --index_;
        }
        void advance(std::ptrdiff_t const n) noexcept
        {
            index_ += static_cast<std::size_t>(n);
        }
        std::ptrdiff_t distance_to(target_ptr const& rhs) const noexcept
        {
            return static_cast<std::ptrdiff_t>(rhs.index_ - index_);
        }

        detail::block_layout* layout_ = nullptr;
        std::size_t index_ = 0;
    };
}    // namespace hpx::tensix::experimental
