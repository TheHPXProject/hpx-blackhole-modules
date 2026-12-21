//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/device_ptr.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/kernel/compute.hpp>

#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <type_traits>
#endif

namespace hpx::tensix::experimental {

    namespace detail {

        // where a thread that stands in for a Tensix core has its memory
        HPX_CXX_CORE_EXPORT inline thread_local unsigned char* simulated_l1 =
            nullptr;
        HPX_CXX_CORE_EXPORT inline thread_local std::uint32_t simulated_origin =
            0;
    }    // namespace detail

    /// \brief A pointer to the memory of a Tensix core. There it is a T*, or a
    ///        block_ptr<T>, of 4 bytes as well.
    ///
    /// The application can only calculate with it. Use target_ptr, or
    /// tensix_core::read and write, to access the memory.
    HPX_CXX_CORE_EXPORT template <typename T>
    class device_ptr
    {
    public:
        device_ptr() = default;
        explicit constexpr device_ptr(std::uint32_t const address) noexcept
          : address_(address)
        {
        }

        template <typename U>
            requires(std::is_convertible_v<U*, T*>)
        constexpr device_ptr(device_ptr<U> const& rhs) noexcept
          : address_(rhs.address())
        {
        }

        constexpr std::uint32_t address() const noexcept
        {
            return address_;
        }

        friend constexpr device_ptr operator+(
            device_ptr const p, std::ptrdiff_t const n) noexcept
        {
            return device_ptr(static_cast<std::uint32_t>(
                p.address_ + n * static_cast<std::ptrdiff_t>(sizeof(T))));
        }
        friend constexpr device_ptr operator-(
            device_ptr const p, std::ptrdiff_t const n) noexcept
        {
            return p + -n;
        }
        friend constexpr bool operator==(
            device_ptr const&, device_ptr const&) = default;

        // for the function objects, in threads that stand in for Tensix cores
        T& operator[](std::size_t const i) const noexcept
        {
            void* const p = detail::simulated_l1 + address_;
            return static_cast<T*>(p)[static_cast<std::ptrdiff_t>(i) -
                static_cast<std::ptrdiff_t>(detail::simulated_origin)];
        }
        T& operator*() const noexcept
        {
            void* const p = detail::simulated_l1 + address_;
            return *static_cast<T*>(p);
        }

    private:
        std::uint32_t address_ = 0;
    };

    // see kernel/compute.hpp
    template <typename T>
    T* core_pointer(std::uint32_t const address) noexcept
    {
        void* const p = detail::simulated_l1 + address;
        return static_cast<T*>(p);
    }
}    // namespace hpx::tensix::experimental
