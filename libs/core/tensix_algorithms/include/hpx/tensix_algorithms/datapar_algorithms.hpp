//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar_algorithms.hpp
///
/// Lets tensix_executor run the vectorized chunks of HPX's algorithms on the
/// tiles of the Tensix cores: with par_simd.on(exec), each chunk of
/// hpx::for_each, hpx::transform or hpx::reduce becomes one call of the
/// datapar loop on the core that has its elements (see datapar/chunks.hpp for
/// the kernels, which the application lists).
///
/// Needs HPX with backends that executors can name, see
/// async_tensix/datapar_backend.hpp.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/datapar_backend.hpp>

#if defined(HPX_TENSIX_HAVE_DATAPAR_BACKEND)
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/modules/algorithms.hpp>
#include <hpx/modules/execution.hpp>
#include <hpx/modules/functional.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/tensix_algorithms/algorithms.hpp>
#include <hpx/tensix_algorithms/datapar/chunks.hpp>
#include <hpx/tensix_algorithms/target_ptr.hpp>

#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <limits>
#include <type_traits>
#include <vector>
#endif

namespace hpx::tensix::experimental { namespace detail {

    // The kernel that runs one chunk of hpx::transform with one or two
    // inputs: the chunk's elements have to be in the memory of one core, in
    // its block of each vector (see loop_kernel for the checks).
    HPX_CXX_CORE_EXPORT template <typename F>
    struct transform_chunk_kernel : loop_kernel<F>
    {
        using result_type = void;

        // the zip_iterator over both ranges, the number of elements, and how
        // many there are in the chunks before this one
        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            static_assert(is_target_zip_iterator_v<Iterator>,
                "hpx::transform with tensix_executor and par_simd "
                "needs the iterators of hpx::compute::vector with "
                "block_allocator");

            return hpx::invoke_fused(
                [&](auto const&... its) {
                    return make_transform_command(hpx::get<1>(chunk),
                        hpx::get<2>(chunk), detail::get_target_ptr(its)...);
                },
                hpx::get<0>(chunk).get_iterator_tuple());
        }

    private:
        // The (first) input decides which core runs the chunk, the other
        // ranges have to be there too (see block_allocator). One input:
        template <typename T, typename U>
        command make_transform_command(std::size_t const count,
            std::size_t const before, target_ptr<T> const& in,
            target_ptr<U> const& out) const
        {
            if (count > (std::numeric_limits<std::uint32_t>::max)())
                this->throw_not_all();

            std::size_t const block = this->get_block(in, count, before);
            using device = ::tensix::experimental::datapar::transform_chunk<
                std::remove_const_t<T>, U, F>;
            return call_kernel<device>{
                device{this->get_block_ptr(in, block, count).address(),
                    static_cast<std::uint32_t>(count),
                    this->get_block_ptr(out, block, count).address(),
                    this->function}}
                .make_command();
        }

        // two inputs
        template <typename T1, typename T2, typename U>
        command make_transform_command(std::size_t const count,
            std::size_t const before, target_ptr<T1> const& in1,
            target_ptr<T2> const& in2, target_ptr<U> const& out) const
        {
            if (count > (std::numeric_limits<std::uint32_t>::max)())
                this->throw_not_all();

            std::size_t const block = this->get_block(in1, count, before);
            using device = ::tensix::experimental::datapar::transform2_chunk<
                std::remove_const_t<T1>, std::remove_const_t<T2>, U, F>;
            return call_kernel<device>{
                device{this->get_block_ptr(in1, block, count).address(),
                    static_cast<std::uint32_t>(count),
                    this->get_block_ptr(in2, block, count).address(),
                    this->get_block_ptr(out, block, count).address(),
                    this->function}}
                .make_command();
        }
    };

    // The kernel that runs one chunk of hpx::for_each: a loop on the tiles
    // for the elements of a vector, the loop of loop_kernel otherwise (over
    // indices or a zip_iterator, which have no packs on the tiles)
    HPX_CXX_CORE_EXPORT template <typename F>
    struct for_each_chunk_kernel : loop_kernel<F>
    {
        using result_type = void;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            if constexpr (is_target_iterator_v<Iterator>)
            {
                return make_for_each_command(hpx::get<1>(chunk),
                    hpx::get<2>(chunk),
                    detail::get_target_ptr(hpx::get<0>(chunk)));
            }
            else
            {
                return loop_kernel<F>::make_command(chunk);
            }
        }

    private:
        template <typename T>
        command make_for_each_command(std::size_t const count,
            std::size_t const before, target_ptr<T> const& p) const
        {
            if (count > (std::numeric_limits<std::uint32_t>::max)())
                this->throw_not_all();

            std::size_t const block = this->get_block(p, count, before);
            using device =
                ::tensix::experimental::datapar::for_each_chunk<T, F>;
            return call_kernel<device>{
                device{this->get_block_ptr(p, block, count).address(),
                    static_cast<std::uint32_t>(count), this->function}}
                .make_command();
        }
    };

    // the chunks of hpx::for_each and hpx::for_each_n without projection:
    // more specialized than the one of algorithms.hpp, which takes the halo
    // updates (see update_halo_after)
    template <typename Policy, typename F>
        requires(hpx::is_vectorpack_execution_policy_v<std::decay_t<Policy>>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<void,
        hpx::parallel::detail::for_each_iteration<Policy, F, hpx::identity>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& f = detail::unwrap_function(loop.f_.f_);
            using function = std::decay_t<decltype(f)>;
            if constexpr (is_halo_update_function<function>::value)
            {
                auto const& g = detail::unwrap_function(f.function);
                return loop_kernel<std::decay_t<decltype(g)>>{
                    g, &targets, f.layout};
            }
            else
            {
                return for_each_chunk_kernel<function>{{f, &targets, nullptr}};
            }
        }
    };

    // The kernel that runs one chunk of hpx::reduce, which gives the
    // elements of a vector. Its chunks don't say how many elements come
    // before them, but the executor makes the commands in their order, so the
    // kernel counts them: the same checks as for the other algorithms then.
    HPX_CXX_CORE_EXPORT template <typename T, typename Op>
    struct reduce_chunk_kernel : loop_kernel<Op>
    {
        using device = ::tensix::experimental::datapar::reduce_chunk<T, Op>;
        using result_type = T;

        mutable std::size_t before = 0;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t> const& chunk) const
        {
            static_assert(is_target_iterator_v<Iterator>,
                "hpx::reduce with tensix_executor and par_simd needs the "
                "iterators of hpx::compute::vector with block_allocator");

            std::size_t const count = hpx::get<1>(chunk);
            auto const p = detail::get_target_ptr(hpx::get<0>(chunk));
            if (count == 0 ||
                count > (std::numeric_limits<std::uint32_t>::max)())
                this->throw_not_all();

            std::size_t const block = this->get_block(p, count, before);
            before += count;
            return call_kernel<device>{
                device{this->get_block_ptr(p, block, count).address(),
                    static_cast<std::uint32_t>(count), this->function}}
                .make_command();
        }

        static T get_result(std::uint32_t const* words)
        {
            return call_kernel<device>::get_result(words);
        }
    };

    // the chunks of hpx::reduce
    template <typename Policy, typename T, typename Reduce>
        requires(hpx::is_vectorpack_execution_policy_v<std::decay_t<Policy>>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<T,
        hpx::threads::detail::function_with_size<hpx::parallel::detail::
                reduce_iteration<Policy, T, Reduce, hpx::identity>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            return reduce_chunk_kernel<T, Reduce>{
                {loop.f_.f.r_, &targets, nullptr}};
        }
    };

    // the chunks of hpx::transform with one input and without projection
    template <typename Result, typename Policy, typename F>
        requires(hpx::is_vectorpack_execution_policy_v<std::decay_t<Policy>>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<hpx::parallel::detail::
                transform_iteration<Policy, F, hpx::identity>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& f = detail::unwrap_function(loop.f_.f.f_);
            using function = std::decay_t<decltype(f)>;
            return transform_chunk_kernel<function>{{f, &targets, nullptr}};
        }
    };

    // the chunks of hpx::transform with two inputs and without projections
    template <typename Result, typename Policy, typename F>
        requires(hpx::is_vectorpack_execution_policy_v<std::decay_t<Policy>>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<
            hpx::parallel::detail::transform_binary_iteration<Policy, F,
                hpx::identity, hpx::identity>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& f = detail::unwrap_function(loop.f_.f.f_);
            using function = std::decay_t<decltype(f)>;
            return transform_chunk_kernel<function>{{f, &targets, nullptr}};
        }
    };
}}    // namespace hpx::tensix::experimental::detail
#endif
