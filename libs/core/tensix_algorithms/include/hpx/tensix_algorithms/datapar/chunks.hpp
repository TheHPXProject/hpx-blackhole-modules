//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar/chunks.hpp
///
/// The kernels that run one chunk of HPX's vectorized algorithms on the
/// compute processors of a Tensix core: what tensix_executor sends for
/// hpx::transform and the others with par_simd.on(exec), see
/// tensix_algorithms/datapar_algorithms.hpp. Plain C++ with the datapar loops
/// of this module, no header of HPX: the program on the Tensix cores includes
/// it too.
///
/// The application lists the kernels it uses in the kernel list of the
/// namespace of its function objects, for instance
/// \code
///     namespace app {
///         struct scale_shift { float scale, shift; ... };
///         HPX_TENSIX_KERNELS(
///             tensix::experimental::datapar::transform_chunk<float, float,
///                 scale_shift>);
///     }
/// \endcode
/// The kernel list is found through the function object, a template argument
/// of the kernel. The function object is copied to the Tensix core with the
/// kernel: it must be trivially copyable, with members of 4 bytes and at most
/// 16 bytes, and take its packs by const reference (see transform.hpp).

#pragma once

#include <hpx/async_tensix/kernel/compute.hpp>
#include <hpx/tensix_algorithms/datapar/copy.hpp>
#include <hpx/tensix_algorithms/datapar/count.hpp>
#include <hpx/tensix_algorithms/datapar/fill.hpp>
#include <hpx/tensix_algorithms/datapar/for_each.hpp>
#include <hpx/tensix_algorithms/datapar/reduce.hpp>
#include <hpx/tensix_algorithms/datapar/replace.hpp>
#include <hpx/tensix_algorithms/datapar/transform.hpp>
#include <hpx/tensix_algorithms/datapar/transform_reduce.hpp>

#include <cstdint>

namespace tensix::experimental::datapar {

    /// A chunk of hpx::copy and hpx::copy_n: from one vector to another in
    /// the memory of the same core
    template <typename T>
    struct copy_chunk
    {
        std::uint32_t first, count, dest;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::copy_n(tensix::core_pointer<T const>(first), count,
                tensix::core_pointer<T>(dest));
        }
    };

    /// A chunk of hpx::count: how many of its elements are equal to value (a
    /// core holds fewer than 2^32 elements, and std::size_t has 4 bytes on the
    /// Tensix cores but 8 on the host)
    template <typename T>
    struct count_chunk
    {
        std::uint32_t first, count;
        T value;

        std::uint32_t operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            T const* const p = tensix::core_pointer<T const>(first);
            return static_cast<std::uint32_t>(
                datapar::count(p, p + count, value));
        }
    };

    /// A chunk of hpx::count_if: for how many of its elements pred is true.
    /// pred takes elements and tiles alike and returns a mask for tiles (see
    /// count.hpp).
    template <typename T, typename Pred>
    struct count_if_chunk
    {
        std::uint32_t first, count;
        Pred pred;

        std::uint32_t operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            return static_cast<std::uint32_t>(datapar::count_if_n(
                tensix::core_pointer<T const>(first), count, pred));
        }
    };

    /// A chunk of hpx::fill and hpx::fill_n
    template <typename T>
    struct fill_chunk
    {
        std::uint32_t first, count;
        T value;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::fill_n(tensix::core_pointer<T>(first), count, value);
        }
    };

    /// A chunk of hpx::for_each: the address of its first element in the
    /// memory of the core, and the number of elements. f changes the packs it
    /// is given, see for_each.hpp.
    template <typename T, typename F>
    struct for_each_chunk
    {
        std::uint32_t first, count;
        F f;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::for_each_n(tensix::core_pointer<T>(first), count, f);
        }
    };

    /// A chunk of hpx::reduce: its elements combined with op, starting with
    /// the first one, as HPX's chunks do (it adds the initial value once, on
    /// the host). A chunk is never empty. op is a reduction that reduce.hpp
    /// knows, like std::plus<>, or a function object for elements and tiles.
    template <typename T, typename Op>
    struct reduce_chunk
    {
        std::uint32_t first, count;
        [[no_unique_address]] Op op;

        T operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            T const* const p = tensix::core_pointer<T const>(first);
            return datapar::reduce_n(p + 1, count - 1, *p, op);
        }
    };

    /// A chunk of hpx::transform_reduce with one input: convert of its
    /// elements combined with op, starting with that of the first one. convert
    /// takes elements and tiles alike.
    template <typename T1, typename T, typename Op, typename Convert>
    struct transform_reduce_chunk
    {
        std::uint32_t first, count;
        [[no_unique_address]] Op op;
        Convert convert;

        T operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            T1 const* const p = tensix::core_pointer<T1 const>(first);
            return datapar::transform_reduce_n(
                p + 1, count - 1, T(convert(*p)), op, convert);
        }
    };

    /// A chunk of hpx::transform_reduce with two inputs: convert(x, y) of
    /// their pairs combined with op, starting with that of the first pair
    template <typename T1, typename T2, typename T, typename Op,
        typename Convert>
    struct transform_reduce2_chunk
    {
        std::uint32_t first1, count, first2;
        [[no_unique_address]] Op op;
        Convert convert;

        T operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            T1 const* const p1 = tensix::core_pointer<T1 const>(first1);
            T2 const* const p2 = tensix::core_pointer<T2 const>(first2);
            return datapar::transform_reduce_n(
                p1 + 1, count - 1, p2 + 1, T(convert(*p1, *p2)), op, convert);
        }
    };

    /// A chunk of hpx::replace: the elements equal to old_value become
    /// new_value
    template <typename T>
    struct replace_chunk
    {
        std::uint32_t first, count;
        T old_value, new_value;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::replace_n(
                tensix::core_pointer<T>(first), count, old_value, new_value);
        }
    };

    /// A chunk of hpx::replace_if: the elements for which pred is true become
    /// new_value. pred takes elements and tiles alike and returns a mask for
    /// tiles (see replace.hpp).
    template <typename T, typename Pred>
    struct replace_if_chunk
    {
        std::uint32_t first, count;
        T new_value;
        Pred pred;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::replace_if_n(
                tensix::core_pointer<T>(first), count, pred, new_value);
        }
    };

    /// A chunk of hpx::replace_copy: a copy to dest, with new_value for the
    /// elements equal to old_value
    template <typename T, typename U>
    struct replace_copy_chunk
    {
        std::uint32_t first, count, dest;
        T old_value;
        U new_value;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::replace_copy_n(tensix::core_pointer<T const>(first), count,
                tensix::core_pointer<U>(dest), old_value, new_value);
        }
    };

    /// A chunk of hpx::replace_copy_if: a copy to dest, with new_value for the
    /// elements for which pred is true
    template <typename T, typename U, typename Pred>
    struct replace_copy_if_chunk
    {
        std::uint32_t first, count, dest;
        U new_value;
        Pred pred;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::replace_copy_if_n(tensix::core_pointer<T const>(first),
                count, tensix::core_pointer<U>(dest), pred, new_value);
        }
    };

    /// A chunk of hpx::transform with one input: the addresses of its first
    /// elements in the memory of the core, and their number
    template <typename T, typename U, typename F>
    struct transform_chunk
    {
        std::uint32_t first, count, dest;
        F f;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::transform_n(tensix::core_pointer<T const>(first), count,
                tensix::core_pointer<U>(dest), f);
        }
    };

    /// A chunk of hpx::transform with two inputs
    template <typename T1, typename T2, typename U, typename F>
    struct transform2_chunk
    {
        std::uint32_t first1, count, first2, dest;
        F f;

        void operator()() const
        {
            namespace tensix = hpx::tensix::experimental;
            datapar::transform_n(tensix::core_pointer<T1 const>(first1), count,
                tensix::core_pointer<T2 const>(first2),
                tensix::core_pointer<U>(dest), f);
        }
    };
}    // namespace tensix::experimental::datapar
