//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/datapar_algorithms.hpp
///
/// Lets tensix_executor run the vectorized chunks of HPX's algorithms on the
/// tiles of the Tensix cores: each chunk of hpx::copy, hpx::count,
/// hpx::count_if, hpx::fill, hpx::for_each, hpx::replace, hpx::replace_if,
/// hpx::replace_copy, hpx::replace_copy_if, hpx::transform, hpx::reduce or
/// hpx::transform_reduce becomes one call of the datapar loop on the core that
/// has its elements (see datapar/chunks.hpp for the kernels, which the
/// application lists). With par_simd.on(exec) always; with par.on(exec) and
/// the other policies where the function objects may take packs
/// (hpx::traits::is_simd_safe: the operations HPX knows, and those marked with
/// hpx::simd_safe), as HPX decides for its own datapar kernels. Otherwise
/// hpx::for_each keeps the scalar loop of loop_kernel, and the others don't
/// compile.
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
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace hpx::tensix::experimental { namespace detail {

    // The operation for the loops on the tiles: those that HPX knows
    // (binary_operation_of, also for HPX's own function objects, which the
    // program on the Tensix cores can't name) become those of the standard
    // library or of the tile pack, which the SFPU reduces; any other function
    // object is passed without HPX's marks and annotations (hpx::simd_safe,
    // annotated_function, ...), which the program can't name either
    HPX_CXX_CORE_EXPORT template <typename Op, typename T>
    constexpr auto device_operation(Op const& op) noexcept
    {
        using hpx::traits::binary_operation;
        constexpr binary_operation known =
            hpx::traits::binary_operation_of_v<Op, T>;
        if constexpr (known == binary_operation::plus)
            return std::plus<>();
        else if constexpr (known == binary_operation::multiplies)
            return std::multiplies<>();
        else if constexpr (known == binary_operation::minimum)
            return ::tensix::experimental::minimum();
        else if constexpr (known == binary_operation::maximum)
            return ::tensix::experimental::maximum();
        else
            return detail::unwrap_function(op);
    }

    HPX_CXX_CORE_EXPORT template <typename Op, typename T>
    using device_operation_t =
        decltype(detail::device_operation<Op, T>(std::declval<Op const&>()));

    // Whether the chunks of a policy on tensix_executor go to the tiles: the
    // policy names the executor's backend, unless its parameters name another
    // one (whose packs can't run there)
    HPX_CXX_CORE_EXPORT template <typename Policy>
    inline constexpr bool names_tile_backend_v = std::is_same_v<
        hpx::parallel::traits::policy_datapar_backend_t<std::decay_t<Policy>>,
        tile_backend>;

    HPX_CXX_CORE_EXPORT template <typename Policy>
    inline constexpr bool is_vectorpack_v =
        hpx::is_vectorpack_execution_policy_v<std::decay_t<Policy>>;

    // Whether a chunk that applies F to elements of type T runs the loop on
    // the tiles: always with par_simd; with the other policies where F may
    // take packs, as HPX decides for its own datapar kernels
    // (hpx::traits::is_simd_safe: the operations HPX knows, and the function
    // objects marked with hpx::simd_safe)
    HPX_CXX_CORE_EXPORT template <bool Vectorpack, typename F, typename T>
    inline constexpr bool takes_tiles_v =
        Vectorpack || hpx::traits::is_simd_safe_v<F, T>;

    // takes_tiles_v for the kernels, which get the function without its marks
    // (see unwrap_function): F is the function as the algorithm was given it
    HPX_CXX_CORE_EXPORT template <bool Vectorpack, typename F>
    struct tiles_rule
    {
        template <typename T>
        static constexpr bool takes = takes_tiles_v<Vectorpack, F, T>;
    };

    HPX_CXX_CORE_EXPORT template <typename Policy, typename F>
    using tiles_rule_t = tiles_rule<is_vectorpack_v<Policy>, std::decay_t<F>>;

    // The kernel that runs one chunk of hpx::transform with one or two
    // inputs: the chunk's elements have to be in the memory of one core, in
    // its block of each vector (see loop_kernel for the checks).
    HPX_CXX_CORE_EXPORT template <typename F, typename Tiles>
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
                "hpx::transform with tensix_executor needs the iterators "
                "of hpx::compute::vector with block_allocator");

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
            static_assert(Tiles::template takes<std::remove_const_t<T>>,
                "hpx::transform with tensix_executor runs on the tiles with "
                "par_simd, or with functions that may take packs: mark the "
                "function with hpx::simd_safe (see hpx::traits::is_simd_safe)");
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
            static_assert(Tiles::template takes<std::remove_const_t<T1>>,
                "hpx::transform with tensix_executor runs on the tiles with "
                "par_simd, or with functions that may take packs: mark the "
                "function with hpx::simd_safe (see hpx::traits::is_simd_safe)");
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
    HPX_CXX_CORE_EXPORT template <typename F, typename Tiles>
    struct for_each_chunk_kernel : loop_kernel<F>
    {
        using result_type = void;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            if constexpr (is_target_iterator_v<Iterator> &&
                Tiles::template takes<std::iter_value_t<Iterator>>)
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
        requires(names_tile_backend_v<Policy>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<void,
        hpx::parallel::detail::for_each_iteration<Policy, F, hpx::identity>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& iteration = detail::chunk_function(loop.f_);
            auto const& f = detail::unwrap_function(iteration.f_);
            using function = std::decay_t<decltype(f)>;
            if constexpr (is_halo_update_function<function>::value)
            {
                auto const& g = detail::unwrap_function(f.function);
                return loop_kernel<std::decay_t<decltype(g)>>{
                    g, &targets, f.layout};
            }
            else
            {
                return for_each_chunk_kernel<function,
                    tiles_rule_t<Policy, decltype(iteration.f_)>>{
                    {f, &targets, nullptr}};
            }
        }
    };

    // The values of hpx::replace and hpx::replace_copy, as the function of
    // their kernels (loop_kernel keeps it)
    HPX_CXX_CORE_EXPORT template <typename T1, typename T2>
    struct replace_values
    {
        T1 old_value;
        T2 new_value;
    };

    HPX_CXX_CORE_EXPORT template <typename P>
    inline constexpr bool is_replace_values_v = false;
    HPX_CXX_CORE_EXPORT template <typename T1, typename T2>
    inline constexpr bool is_replace_values_v<replace_values<T1, T2>> = true;

    // hpx::replace and hpx::replace_copy give hpx::replace_if and
    // hpx::replace_copy_if the predicate compare_to(old_value): their kernels
    // get the values instead, the comparison is known
    HPX_CXX_CORE_EXPORT template <typename Pred, typename New>
    struct replace_function
    {
        using type = Pred;

        static Pred const& get(Pred const& pred, New const&) noexcept
        {
            return pred;
        }
    };

    HPX_CXX_CORE_EXPORT template <typename Value, typename New>
    struct replace_function<hpx::parallel::detail::compare_to<Value>, New>
    {
        using type = replace_values<Value, New>;

        static type get(hpx::parallel::detail::compare_to<Value> const& pred,
            New const& new_value)
        {
            return type{pred.value_, new_value};
        }
    };

    // The kernel that runs one chunk of hpx::replace (Pred is
    // replace_values) or hpx::replace_if (Pred is the predicate, New the type
    // of the new value), which give the elements of a vector
    HPX_CXX_CORE_EXPORT template <typename Pred, typename New, typename Tiles>
    struct replace_chunk_kernel : loop_kernel<Pred>
    {
        using result_type = void;
        New new_value;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            static_assert(is_target_iterator_v<Iterator>,
                "hpx::replace and hpx::replace_if with tensix_executor need "
                "the iterators of hpx::compute::vector with block_allocator");
            return make_replace_command(hpx::get<1>(chunk), hpx::get<2>(chunk),
                detail::get_target_ptr(hpx::get<0>(chunk)));
        }

    private:
        template <typename T>
        command make_replace_command(std::size_t const count,
            std::size_t const before, target_ptr<T> const& p) const
        {
            if (count > (std::numeric_limits<std::uint32_t>::max)())
                this->throw_not_all();

            std::size_t const block = this->get_block(p, count, before);
            std::uint32_t const first =
                this->get_block_ptr(p, block, count).address();
            if constexpr (is_replace_values_v<Pred>)
            {
                using device =
                    ::tensix::experimental::datapar::replace_chunk<T>;
                return call_kernel<device>{
                    device{first, static_cast<std::uint32_t>(count),
                        static_cast<T>(this->function.old_value),
                        static_cast<T>(this->function.new_value)}}
                    .make_command();
            }
            else
            {
                static_assert(Tiles::template takes<T>,
                    "hpx::replace_if with tensix_executor runs on the tiles "
                    "with par_simd, or with predicates that may take packs: "
                    "mark the predicate with hpx::simd_safe (see "
                    "hpx::traits::is_simd_safe)");
                using device =
                    ::tensix::experimental::datapar::replace_if_chunk<T, Pred>;
                return call_kernel<device>{
                    device{first, static_cast<std::uint32_t>(count),
                        static_cast<T>(new_value), this->function}}
                    .make_command();
            }
        }
    };

    // The kernel that runs one chunk of hpx::replace_copy or
    // hpx::replace_copy_if (see replace_chunk_kernel), which give a
    // zip_iterator over the input and the output vector
    HPX_CXX_CORE_EXPORT template <typename Pred, typename New, typename Tiles>
    struct replace_copy_chunk_kernel : loop_kernel<Pred>
    {
        using result_type = void;
        New new_value;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            static_assert(is_target_zip_iterator_v<Iterator>,
                "hpx::replace_copy and hpx::replace_copy_if with "
                "tensix_executor need the iterators of hpx::compute::vector "
                "with block_allocator");
            auto const& its = hpx::get<0>(chunk).get_iterator_tuple();
            return make_replace_copy_command(hpx::get<1>(chunk),
                hpx::get<2>(chunk), detail::get_target_ptr(hpx::get<0>(its)),
                detail::get_target_ptr(hpx::get<1>(its)));
        }

    private:
        template <typename T, typename U>
        command make_replace_copy_command(std::size_t const count,
            std::size_t const before, target_ptr<T> const& in,
            target_ptr<U> const& out) const
        {
            if (count > (std::numeric_limits<std::uint32_t>::max)())
                this->throw_not_all();

            std::size_t const block = this->get_block(in, count, before);
            std::uint32_t const first =
                this->get_block_ptr(in, block, count).address();
            std::uint32_t const dest =
                this->get_block_ptr(out, block, count).address();
            using value_type = std::remove_const_t<T>;
            if constexpr (is_replace_values_v<Pred>)
            {
                using device =
                    ::tensix::experimental::datapar::replace_copy_chunk<
                        value_type, U>;
                return call_kernel<device>{
                    device{first, static_cast<std::uint32_t>(count), dest,
                        static_cast<value_type>(this->function.old_value),
                        static_cast<U>(this->function.new_value)}}
                    .make_command();
            }
            else
            {
                static_assert(Tiles::template takes<value_type>,
                    "hpx::replace_copy_if with tensix_executor runs on the "
                    "tiles with par_simd, or with predicates that may take "
                    "packs: mark the predicate with hpx::simd_safe (see "
                    "hpx::traits::is_simd_safe)");
                using device =
                    ::tensix::experimental::datapar::replace_copy_if_chunk<
                        value_type, U, Pred>;
                return call_kernel<device>{
                    device{first, static_cast<std::uint32_t>(count), dest,
                        static_cast<U>(new_value), this->function}}
                    .make_command();
            }
        }
    };

    // The base of the kernels for chunks that don't say how many elements
    // come before them, those of hpx::reduce and hpx::transform_reduce. The
    // executor makes the commands in their order, so the kernel counts them:
    // the same checks as for the other algorithms then.
    HPX_CXX_CORE_EXPORT template <typename F>
    struct counted_chunk_kernel : loop_kernel<F>
    {
        mutable std::size_t before = 0;

        // the block of the next chunk, which starts at p (not empty)
        template <typename T>
        std::size_t next_block(
            target_ptr<T> const& p, std::size_t const count) const
        {
            if (count == 0 ||
                count > (std::numeric_limits<std::uint32_t>::max)())
            {
                this->throw_not_all();
            }
            std::size_t const block = this->get_block(p, count, before);
            before += count;
            return block;
        }
    };

    // The kernel that runs one chunk of hpx::reduce, which gives the
    // elements of a vector
    HPX_CXX_CORE_EXPORT template <typename T, typename Op>
    struct reduce_chunk_kernel : counted_chunk_kernel<Op>
    {
        using device = ::tensix::experimental::datapar::reduce_chunk<T, Op>;
        using result_type = T;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t> const& chunk) const
        {
            static_assert(is_target_iterator_v<Iterator>,
                "hpx::reduce with tensix_executor needs the "
                "iterators of hpx::compute::vector with block_allocator");

            std::size_t const count = hpx::get<1>(chunk);
            auto const p = detail::get_target_ptr(hpx::get<0>(chunk));
            std::size_t const block = this->next_block(p, count);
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

    // The kernel that runs one chunk of hpx::copy or hpx::copy_n between two
    // vectors (a zip_iterator over both). It has no function: copy_tag stands
    // in for it.
    HPX_CXX_CORE_EXPORT struct copy_tag
    {
    };

    HPX_CXX_CORE_EXPORT struct copy_chunk_kernel : loop_kernel<copy_tag>
    {
        using result_type = void;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            static_assert(is_target_zip_iterator_v<Iterator>,
                "hpx::copy with tensix_executor needs the "
                "iterators of hpx::compute::vector with block_allocator");

            auto const& its = hpx::get<0>(chunk).get_iterator_tuple();
            return make_copy_command(hpx::get<1>(chunk), hpx::get<2>(chunk),
                detail::get_target_ptr(hpx::get<0>(its)),
                detail::get_target_ptr(hpx::get<1>(its)));
        }

    private:
        template <typename T, typename U>
        command make_copy_command(std::size_t const count,
            std::size_t const before, target_ptr<T> const& in,
            target_ptr<U> const& out) const
        {
            static_assert(std::is_same_v<std::remove_const_t<T>, U>,
                "hpx::copy on the tiles copies between vectors of one type");
            if (count > (std::numeric_limits<std::uint32_t>::max)())
                this->throw_not_all();

            std::size_t const block = this->get_block(in, count, before);
            using device = ::tensix::experimental::datapar::copy_chunk<U>;
            return call_kernel<device>{
                device{this->get_block_ptr(in, block, count).address(),
                    static_cast<std::uint32_t>(count),
                    this->get_block_ptr(out, block, count).address()}}
                .make_command();
        }
    };

    // The kernel that runs one chunk of hpx::fill or hpx::fill_n, which give
    // the elements of a vector; function is HPX's chunk function, which holds
    // the value. The algorithms' result comes from the host, so the kernel
    // returns nothing.
    HPX_CXX_CORE_EXPORT template <typename F>
    struct fill_chunk_kernel : counted_chunk_kernel<F>
    {
        using result_type = void;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t> const& chunk) const
        {
            static_assert(is_target_iterator_v<Iterator>,
                "hpx::fill with tensix_executor needs the "
                "iterators of hpx::compute::vector with block_allocator");
            return make_fill_command(
                hpx::get<1>(chunk), detail::get_target_ptr(hpx::get<0>(chunk)));
        }

    private:
        template <typename T>
        command make_fill_command(
            std::size_t const count, target_ptr<T> const& p) const
        {
            std::size_t const block = this->next_block(p, count);
            using device = ::tensix::experimental::datapar::fill_chunk<T>;
            return call_kernel<device>{
                device{this->get_block_ptr(p, block, count).address(),
                    static_cast<std::uint32_t>(count),
                    static_cast<T>(this->function.value_)}}
                .make_command();
        }
    };

    // whether hpx::count gives the predicate: HPX's compare_to
    template <typename Op>
    struct is_compare_to : std::false_type
    {
    };

    template <typename V>
    struct is_compare_to<hpx::parallel::detail::compare_to<V>> : std::true_type
    {
    };

    // The kernel that runs one chunk of hpx::count (Op is HPX's compare_to)
    // or hpx::count_if (Op is the predicate), which give the elements of a
    // vector
    HPX_CXX_CORE_EXPORT template <typename Op, typename Tiles>
    struct count_chunk_kernel : counted_chunk_kernel<Op>
    {
        using result_type = std::uint32_t;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t> const& chunk) const
        {
            static_assert(is_target_iterator_v<Iterator>,
                "hpx::count and hpx::count_if with tensix_executor "
                "need the iterators of hpx::compute::vector with "
                "block_allocator");
            return make_count_command(
                hpx::get<1>(chunk), detail::get_target_ptr(hpx::get<0>(chunk)));
        }

        static std::uint32_t get_result(std::uint32_t const* words)
        {
            return words[0];
        }

    private:
        template <typename T>
        command make_count_command(
            std::size_t const count, target_ptr<T> const& p) const
        {
            using value_type = std::remove_const_t<T>;
            std::size_t const block = this->next_block(p, count);
            std::uint32_t const first =
                this->get_block_ptr(p, block, count).address();
            auto const n = static_cast<std::uint32_t>(count);
            if constexpr (is_compare_to<Op>::value)
            {
                using device =
                    ::tensix::experimental::datapar::count_chunk<value_type>;
                return call_kernel<device>{
                    device{first, n,
                        static_cast<value_type>(this->function.value_)}}
                    .make_command();
            }
            else
            {
                static_assert(Tiles::template takes<value_type>,
                    "hpx::count_if with tensix_executor runs on the tiles with "
                    "par_simd, or with predicates that may take packs: mark "
                    "the predicate with hpx::simd_safe (see "
                    "hpx::traits::is_simd_safe)");
                using device =
                    ::tensix::experimental::datapar::count_if_chunk<value_type,
                        Op>;
                return call_kernel<device>{device{first, n, this->function}}
                    .make_command();
            }
        }
    };

    // The kernel that runs one chunk of hpx::transform_reduce, with one input
    // (the elements of a vector) or two (a zip_iterator over two vectors).
    // function is the conversion.
    HPX_CXX_CORE_EXPORT template <typename T, typename Op, typename Convert,
        typename Tiles>
    struct transform_reduce_chunk_kernel : counted_chunk_kernel<Convert>
    {
        using result_type = T;

        Op op;

        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t> const& chunk) const
        {
            std::size_t const count = hpx::get<1>(chunk);
            if constexpr (is_target_iterator_v<Iterator>)
            {
                return make_reduce_command(
                    count, detail::get_target_ptr(hpx::get<0>(chunk)));
            }
            else
            {
                static_assert(is_target_zip_iterator_v<Iterator>,
                    "hpx::transform_reduce with tensix_executor "
                    "needs the iterators of hpx::compute::vector with "
                    "block_allocator");
                return hpx::invoke_fused(
                    [&](auto const&... its) {
                        return make_reduce_command(
                            count, detail::get_target_ptr(its)...);
                    },
                    hpx::get<0>(chunk).get_iterator_tuple());
            }
        }

        // the result is a T for each of the two kernels, read as call_kernel
        // reads it
        static T get_result(std::uint32_t const* words)
        {
            return call_kernel<::tensix::experimental::datapar::reduce_chunk<T,
                Op>>::get_result(words);
        }

    private:
        template <typename T1>
        command make_reduce_command(
            std::size_t const count, target_ptr<T1> const& p) const
        {
            static_assert(Tiles::template takes<std::remove_const_t<T1>>,
                "hpx::transform_reduce with tensix_executor runs on the tiles "
                "with par_simd, or with conversions that may take packs: mark "
                "the conversion with hpx::simd_safe (see "
                "hpx::traits::is_simd_safe)");
            using device =
                ::tensix::experimental::datapar::transform_reduce_chunk<
                    std::remove_const_t<T1>, T, Op, Convert>;
            std::size_t const block = this->next_block(p, count);
            return call_kernel<device>{
                device{this->get_block_ptr(p, block, count).address(),
                    static_cast<std::uint32_t>(count), op, this->function}}
                .make_command();
        }

        template <typename T1, typename T2>
        command make_reduce_command(std::size_t const count,
            target_ptr<T1> const& p1, target_ptr<T2> const& p2) const
        {
            static_assert(Tiles::template takes<std::remove_const_t<T1>>,
                "hpx::transform_reduce with tensix_executor runs on the tiles "
                "with par_simd, or with conversions that may take packs: mark "
                "the conversion with hpx::simd_safe (see "
                "hpx::traits::is_simd_safe)");
            using device =
                ::tensix::experimental::datapar::transform_reduce2_chunk<
                    std::remove_const_t<T1>, std::remove_const_t<T2>, T, Op,
                    Convert>;
            std::size_t const block = this->next_block(p1, count);
            return call_kernel<device>{
                device{this->get_block_ptr(p1, block, count).address(),
                    static_cast<std::uint32_t>(count),
                    this->get_block_ptr(p2, block, count).address(), op,
                    this->function}}
                .make_command();
        }
    };

    // the chunks of hpx::reduce
    template <typename Policy, typename T, typename Reduce>
        requires(names_tile_backend_v<Policy>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<T,
        hpx::threads::detail::function_with_size<hpx::parallel::detail::
                reduce_iteration<Policy, T, Reduce, hpx::identity>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            static_assert(takes_tiles_v<is_vectorpack_v<Policy>, Reduce, T>,
                "hpx::reduce and hpx::transform_reduce with tensix_executor "
                "run on the tiles with par_simd, or with reductions that may "
                "take packs: mark the reduction with hpx::simd_safe (see "
                "hpx::traits::is_simd_safe)");
            return reduce_chunk_kernel<T, device_operation_t<Reduce, T>>{
                {{detail::device_operation<Reduce, T>(loop.f_.f.r_), &targets,
                    nullptr}}};
        }
    };

    // the chunks of hpx::copy and hpx::copy_n
    template <typename Result, typename Policy>
        requires(names_tile_backend_v<Policy>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<
            hpx::parallel::detail::copy_iteration<Policy>>>>
    {
        template <typename Loop>
        static auto call(Loop const&, std::vector<target> const& targets)
        {
            return copy_chunk_kernel{{copy_tag{}, &targets, nullptr}};
        }
    };

    // the chunks of hpx::fill and hpx::fill_n
    template <typename Result, typename Policy, typename T>
        requires(names_tile_backend_v<Policy>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<
            hpx::parallel::detail::fill_n_iteration<Policy, T>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            using function = std::decay_t<decltype(loop.f_.f)>;
            return fill_chunk_kernel<function>{
                {{loop.f_.f, &targets, nullptr}}};
        }
    };

    // the chunks of hpx::count and hpx::count_if without projection (which
    // they name as given, also as a reference)
    template <typename Result, typename Policy, typename Op, typename Proj>
        requires(names_tile_backend_v<Policy> &&
            std::is_same_v<std::decay_t<Proj>, hpx::identity>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<
            hpx::parallel::detail::count_iteration<Policy, Op, Proj>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& op = detail::unwrap_function(loop.f_.f.op_);
            return count_chunk_kernel<std::decay_t<decltype(op)>,
                tiles_rule_t<Policy, Op>>{{{op, &targets, nullptr}}};
        }
    };

    // the chunks of hpx::transform_reduce with one input
    template <typename Policy, typename T, typename Reduce, typename Convert>
        requires(names_tile_backend_v<Policy> &&
            !std::is_same_v<Convert, hpx::identity>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<T,
        hpx::threads::detail::function_with_size<hpx::parallel::detail::
                reduce_iteration<Policy, T, Reduce, Convert>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            static_assert(takes_tiles_v<is_vectorpack_v<Policy>, Reduce, T>,
                "hpx::reduce and hpx::transform_reduce with tensix_executor "
                "run on the tiles with par_simd, or with reductions that may "
                "take packs: mark the reduction with hpx::simd_safe (see "
                "hpx::traits::is_simd_safe)");
            auto const& conv = detail::unwrap_function(loop.f_.f.conv_);
            return transform_reduce_chunk_kernel<T,
                device_operation_t<Reduce, T>, std::decay_t<decltype(conv)>,
                tiles_rule_t<Policy, Convert>>{{{conv, &targets, nullptr}},
                detail::device_operation<Reduce, T>(loop.f_.f.r_)};
        }
    };

    // the chunks of hpx::transform_reduce with two inputs
    template <typename Policy, typename T, typename Reduce, typename Convert>
        requires(names_tile_backend_v<Policy>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<T,
        hpx::threads::detail::function_with_size<hpx::parallel::detail::
                reduce_binary_iteration<Policy, T, Reduce, Convert>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            static_assert(takes_tiles_v<is_vectorpack_v<Policy>, Reduce, T>,
                "hpx::reduce and hpx::transform_reduce with tensix_executor "
                "run on the tiles with par_simd, or with reductions that may "
                "take packs: mark the reduction with hpx::simd_safe (see "
                "hpx::traits::is_simd_safe)");
            return transform_reduce_chunk_kernel<T,
                device_operation_t<Reduce, T>, device_operation_t<Convert, T>,
                tiles_rule_t<Policy, Convert>>{
                {{detail::device_operation<Convert, T>(loop.f_.f.conv_),
                    &targets, nullptr}},
                detail::device_operation<Reduce, T>(loop.f_.f.r_)};
        }
    };

    // the chunks of hpx::transform with one input and without projection
    template <typename Result, typename Policy, typename F>
        requires(names_tile_backend_v<Policy>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<hpx::parallel::detail::
                transform_iteration<Policy, F, hpx::identity>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& f = detail::unwrap_function(loop.f_.f.f_);
            using function = std::decay_t<decltype(f)>;
            return transform_chunk_kernel<function,
                tiles_rule_t<Policy, decltype(loop.f_.f.f_)>>{
                {f, &targets, nullptr}};
        }
    };

    // the chunks of hpx::transform with two inputs and without projections
    template <typename Result, typename Policy, typename F>
        requires(names_tile_backend_v<Policy>)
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
            return transform_chunk_kernel<function,
                tiles_rule_t<Policy, decltype(loop.f_.f.f_)>>{
                {f, &targets, nullptr}};
        }
    };

    // the chunks of hpx::replace_if without projection, and of hpx::replace
    // (see replace_function)
    template <typename Result, typename Policy, typename F, typename T,
        typename Proj>
        requires(names_tile_backend_v<Policy> &&
            std::is_same_v<Proj, hpx::identity> && !std::is_array_v<T>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<
            hpx::parallel::detail::replace_if_iteration<Policy, F, T, Proj>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& it = loop.f_.f;
            auto const& pred = detail::unwrap_function(it.f_);
            using function = replace_function<std::decay_t<decltype(pred)>, T>;
            return replace_chunk_kernel<typename function::type, T,
                tiles_rule_t<Policy, F>>{
                {function::get(pred, it.new_value_.get()), &targets, nullptr},
                it.new_value_.get()};
        }
    };

    // the chunks of hpx::replace_copy_if without projection, and of
    // hpx::replace_copy (see replace_function)
    template <typename Result, typename Policy, typename F, typename T,
        typename Proj>
        requires(names_tile_backend_v<Policy> &&
            std::is_same_v<Proj, hpx::identity> && !std::is_array_v<T>)
    struct kernel_of<hpx::parallel::util::detail::partitioner_iteration<Result,
        hpx::threads::detail::function_with_size<hpx::parallel::detail::
                replace_copy_if_iteration<Policy, F, T, Proj>>>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& it = loop.f_.f;
            auto const& pred = detail::unwrap_function(it.f_);
            using function = replace_function<std::decay_t<decltype(pred)>, T>;
            return replace_copy_chunk_kernel<typename function::type, T,
                tiles_rule_t<Policy, F>>{
                {function::get(pred, it.new_value_.get()), &targets, nullptr},
                it.new_value_.get()};
        }
    };
}}    // namespace hpx::tensix::experimental::detail
#endif
