//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/block_allocator.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/block_layout.hpp>
#include <hpx/async_tensix/get_targets.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/execution.hpp>
#include <hpx/modules/execution_base.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/timing.hpp>
#include <hpx/tensix_algorithms/target_ptr.hpp>
#include <hpx/tensix_algorithms/traits/access_target.hpp>
#include <hpx/tensix_algorithms/value_proxy.hpp>

#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace hpx::tensix::experimental {

    /// \brief Allocates memory on one or more Tensix cores, for
    ///        hpx::compute::vector.
    ///
    /// \code
    ///     using allocator = block_allocator<float>;
    ///     hpx::compute::vector<float, allocator> v(n, allocator(policy));
    /// \endcode
    ///
    /// Like hpx::compute::host::block_allocator, it divides the elements into
    /// one block for each target. These are the chunks that tensix_executor
    /// gives to its cores, so an algorithm for all elements of the vector finds
    /// them where it runs.
    HPX_CXX_CORE_EXPORT template <typename T>
    struct block_allocator
    {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % 4 == 0 &&
                alignof(T) % 4 == 0,
            "the memory of a Tensix core is accessed in words of 4 bytes");

        using target_type = std::vector<tensix::experimental::target>;

        using value_type = T;
        using pointer = target_ptr<T>;
        using const_pointer = target_ptr<T const>;
        using reference = value_proxy<T>;
        using const_reference = value_proxy<T const>;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;

        using propagate_on_container_move_assignment = std::true_type;
        using is_always_equal = std::false_type;

        template <typename U>
        struct rebind
        {
            using other = block_allocator<U>;
        };

        /// All targets that exist when memory is first allocated.
        block_allocator() = default;

        /// \param targets  at least one
        /// \param halo     how many elements of the neighboring blocks a
        ///                 function object can read on each core, see
        ///                 update_halo
        block_allocator(target_type targets, std::size_t const halo = 0)
          : targets_(HPX_MOVE(targets))
          , halo_(halo)
        {
        }

        block_allocator(tensix::experimental::target const& target)
          : targets_(1, target)
        {
        }

        /// The targets on which the algorithms with this policy run, with the
        /// executor and the number of cores (num_cores) that it has.
        template <typename Policy>
            requires(hpx::is_execution_policy_v<Policy>)
        block_allocator(Policy const& policy, std::size_t const halo = 0)
          : targets_(get_targets(policy))
          , halo_(halo)
        {
        }

        template <typename U>
        block_allocator(block_allocator<U> const& rhs)
          : targets_(rhs.target())
          , halo_(rhs.halo())
        {
        }

        /// The memory isn't initialized. Throws hpx::exception with
        /// hpx::error::out_of_memory if a target has no room for its block.
        pointer allocate(size_type const n, void const* /* hint */ = nullptr)
        {
            if (max_size() < n)
                throw std::bad_array_new_length();
            if (targets_.empty())
                targets_ = detail::get_existing_targets();
            return pointer(
                new detail::block_layout(targets_, n, sizeof(T), halo_), 0);
        }

        static void deallocate(pointer const p, size_type) noexcept
        {
            delete p.layout();
        }

        static constexpr size_type max_size() noexcept
        {
            return (std::numeric_limits<std::uint32_t>::max)() / sizeof(T);
        }

        template <typename... Args>
        static void construct(pointer const p, Args&&... args)
        {
            *p = T(HPX_FORWARD(Args, args)...);
        }
        static void destroy(pointer) noexcept {}

        template <typename... Args>
        static void bulk_construct(
            pointer const p, size_type const count, Args&&... args)
        {
            T const value(HPX_FORWARD(Args, args)...);
            if constexpr (sizeof(T) / 4 <= max_fill_words)
            {
                p.layout()->fill(p.index(), count, &value);
            }
            else
            {
                std::vector<T> const values(count, value);
                p.layout()->write(p.index(), count, values.data());
            }
        }
        static void bulk_destroy(pointer, size_type) noexcept {}

        target_type const& target() const noexcept
        {
            return targets_;
        }
        std::size_t halo() const noexcept
        {
            return halo_;
        }

        friend bool operator==(
            block_allocator const& lhs, block_allocator const& rhs) noexcept
        {
            return lhs.targets_ == rhs.targets_ && lhs.halo_ == rhs.halo_;
        }
        friend bool operator!=(
            block_allocator const& lhs, block_allocator const& rhs) noexcept
        {
            return !(lhs == rhs);
        }

    private:
        template <typename Policy>
        static target_type get_targets(Policy const& policy)
        {
            static_assert(
                std::is_same_v<std::decay_t<decltype(policy.executor())>,
                    tensix_executor>,
                "the policy has to use tensix_executor, see tensix_device");

            namespace ex = hpx::execution::experimental;
            return ex::with_processing_units_count(policy.executor(),
                ex::processing_units_count(policy.parameters(),
                    policy.executor(), hpx::chrono::null_duration, 0))
                .targets();
        }

        target_type targets_;
        std::size_t halo_ = 0;
    };

    /// Copy the elements at the ends of each block to the neighboring cores,
    /// whose function objects can then read them (see the parameter halo of
    /// block_allocator). Call it after the elements have changed. The cores copy
    /// them directly, after the kernels that were started before, and this
    /// function waits for it. Does nothing for a vector on one core.
    HPX_CXX_CORE_EXPORT template <typename T>
    void update_halo(hpx::compute::vector<T, block_allocator<T>>& v)
    {
        if (v.data() != nullptr)
            v.data().layout()->update_halo();
    }

    /// The same for a policy, like a parallel algorithm. With
    /// policy(hpx::execution::task) it doesn't wait, and returns a future. It can
    /// be called right after an algorithm that changes the vector, without
    /// waiting for that either:
    /// \code
    ///     auto f1 = hpx::for_each(policy(task), v.begin(), v.end(), f);
    ///     auto f2 = update_halo(policy(task), v);
    /// \endcode
    /// The elements are there when both futures are ready. Each core copies its
    /// elements as soon as it has run its part of the algorithm. So the algorithm
    /// must not read neighbors from the vector that it changes: they may already
    /// be the new ones.
    HPX_CXX_CORE_EXPORT template <typename Policy, typename T>
        requires(hpx::is_execution_policy_v<std::decay_t<Policy>>)
    auto update_halo(Policy&&, hpx::compute::vector<T, block_allocator<T>>& v)
    {
        if constexpr (hpx::is_async_execution_policy_v<std::decay_t<Policy>>)
        {
            return v.data() == nullptr ? hpx::make_ready_future() :
                                         v.data().layout()->async_update_halo();
        }
        else
        {
            tensix::experimental::update_halo(v);
        }
    }

    /// Write the elements before the first and after the last one of the vector.
    /// Function objects can then read them at the indices -1, -2, ... and
    /// v.size(), v.size() + 1, ..., and need no checks for the ends. Their index
    /// must be signed.
    ///
    /// \param before, after  as many elements each as the halo of the allocator
    ///                       has
    ///
    /// Kernels that are started later see them. None that reads them may be
    /// running.
    HPX_CXX_CORE_EXPORT template <typename T>
    void set_outer_halo(hpx::compute::vector<T, block_allocator<T>>& v,
        T const* before, T const* after)
    {
        if (v.data() != nullptr)
            v.data().layout()->set_outer_halo(before, after);
    }
}    // namespace hpx::tensix::experimental
