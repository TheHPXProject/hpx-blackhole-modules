//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/algorithms.hpp
///
/// Lets tensix_executor run the parallel algorithms hpx::for_each_n and
/// hpx::for_each, see tensix_device.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/device_ptr.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/async_tensix/target_ptr.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/async_tensix/transfer.hpp>
#include <hpx/modules/algorithms.hpp>
#include <hpx/modules/datastructures.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/functional.hpp>
#include <hpx/modules/thread_support.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <limits>
#include <type_traits>
#include <vector>
#endif

namespace hpx::tensix::experimental { namespace detail {

    // nano_task(f) and the like say how long f runs on a CPU
    HPX_CXX_CORE_EXPORT template <typename F>
    constexpr auto const& unwrap_function(F const& f) noexcept
    {
        if constexpr (hpx::traits::has_underlying_function<F>)
        {
            return detail::unwrap_function(
                hpx::traits::get_underlying_function(f));
        }
        else
        {
            return f;
        }
    }

    // The kernel that runs a function object for one chunk of hpx::for_each or
    // hpx::for_each_n
    HPX_CXX_CORE_EXPORT template <typename F>
    struct loop_kernel
    {
        using result_type = void;

        F function;
        std::vector<target> const* targets;    // of the executor

        // the first iterator, the number of elements, and how many there are
        // in the chunks before this one
        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            std::size_t const count = hpx::get<1>(chunk);
            std::size_t const before = hpx::get<2>(chunk);
            if constexpr (is_target_iterator_v<Iterator>)
            {
                return make_element_command(
                    detail::get_target_ptr(hpx::get<0>(chunk)), count, before);
            }
            else
            {
                static_assert(std::is_integral_v<
                                  std::decay_t<decltype(*hpx::get<0>(chunk))>>,
                    "algorithms on Tensix cores need the iterators of a "
                    "hpx::compute::vector with block_allocator, or iterators "
                    "over integers, like hpx::util::counting_iterator");

                // Each core can only reach its own part of the vectors.
                auto const first =
                    static_cast<std::uint64_t>(*hpx::get<0>(chunk));
                if (targets->size() != 1 && first != before)
                    throw_not_all();
                return make_command(
                    function, first, count, targets->size() == 1 ? 0 : first);
            }
        }
        static void get_result(std::uint32_t const*) {}

    private:
        template <typename T>
        command make_element_command(target_ptr<T> const& p,
            std::size_t const count, std::size_t const before) const
        {
            // The chunk has to be in the block of the core that runs it. If a
            // chunk of several starts with a block, all the others do.
            auto const* layout = p.layout();
            std::size_t const first = p.index();
            std::size_t const size = layout->block_size();
            std::size_t const block = first / size;
            if (first - block * size + count > size ||
                (targets->size() != 1 &&
                    (first != before || first != block * size)))
            {
                throw_not_all();
            }
            if (layout->targets()[block] !=
                (*targets)[targets->size() == 1 ? 0 : block])
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "tensix_executor",
                    "the elements are on other Tensix cores than those of "
                    "the executor");
            }

            return make_command(
                for_each_element<F, device_ptr<T>>{
                    device_ptr<T>(layout->address()), function},
                first, count, block * size);
        }

        // \param origin  the index of the first element that the core has
        template <typename G>
        static command make_command(G const& g, std::uint64_t const first,
            std::uint64_t const count, std::uint64_t const origin)
        {
            // the program on the Tensix cores has signed indices
            if (first + count > (std::numeric_limits<std::int32_t>::max)())
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "tensix_executor", "the indices must have 31 bits");
            }

            command c{function_operation<G>(),
                {static_cast<std::uint32_t>(first),
                    static_cast<std::uint32_t>(count),
                    static_cast<std::uint32_t>(origin)},
                command_status::success, {}};
            std::memcpy(c.arguments + block_arguments, &g, sizeof(G));
            return c;
        }

        [[noreturn]] static void throw_not_all()
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter, "tensix_executor",
                "algorithms on several Tensix cores must start at index 0, and "
                "run for all elements of the vectors");
        }
    };

    // what the two algorithms give to an executor
    template <typename Policy, typename F>
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<void,
        hpx::parallel::detail::for_each_iteration<Policy, F, hpx::identity>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& f = detail::unwrap_function(loop.f_.f_);
            return loop_kernel<std::decay_t<decltype(f)>>{f, &targets};
        }
    };
}}    // namespace hpx::tensix::experimental::detail
