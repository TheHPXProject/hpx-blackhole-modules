//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/tensix_algorithms/algorithms.hpp
///
/// Lets tensix_executor run the parallel algorithms hpx::for_each_n and
/// hpx::for_each, see tensix_device.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/block_layout.hpp>
#include <hpx/async_tensix/device_ptr.hpp>
#include <hpx/async_tensix/kernel/kernel_list.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/kernel/zip_ptr.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/modules/algorithms.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/datastructures.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/functional.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/modules/thread_support.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/tensix_algorithms/block_allocator.hpp>
#include <hpx/tensix_algorithms/target_ptr.hpp>
#include <hpx/tensix_algorithms/transfer.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <limits>
#include <type_traits>
#include <utility>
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

    // The chunk function that an algorithm gives to an executor, without the
    // task size it may come with
    HPX_CXX_CORE_EXPORT template <typename F>
    constexpr F const& chunk_function(F const& f) noexcept
    {
        return f;
    }

    HPX_CXX_CORE_EXPORT template <typename F>
    constexpr F const& chunk_function(
        hpx::threads::detail::function_with_size<F> const& sized) noexcept
    {
        return sized.f;
    }

    // A function object, and the vector whose halo is updated after it, see
    // update_halo_after
    HPX_CXX_CORE_EXPORT template <typename F>
    struct halo_update_function
    {
        HPX_NO_UNIQUE_ADDRESS F function;
        block_layout const* layout;    // of the vector, or nullptr

        template <typename T>
        constexpr void operator()(T&& t) const
        {
            function(HPX_FORWARD(T, t));
        }
    };

    HPX_CXX_CORE_EXPORT template <typename F>
    struct is_halo_update_function : std::false_type
    {
    };

    HPX_CXX_CORE_EXPORT template <typename F>
    struct is_halo_update_function<halo_update_function<F>> : std::true_type
    {
    };

    // Whether an iterator is a zip_iterator whose iterators are all those of
    // vectors with block_allocator
    HPX_CXX_CORE_EXPORT template <typename Iterator>
    inline constexpr bool is_target_zip_iterator_v = false;

    template <typename... Iterators>
    inline constexpr bool
        is_target_zip_iterator_v<hpx::util::zip_iterator<Iterators...>> =
            (is_target_iterator_v<Iterators> && ...);

    template <typename... Iterators>
    inline constexpr bool is_target_zip_iterator_v<
        hpx::util::zip_iterator<hpx::tuple<Iterators...>>> =
        (is_target_iterator_v<Iterators> && ...);

    // The kernel that runs a function object for one chunk of hpx::for_each or
    // hpx::for_each_n
    HPX_CXX_CORE_EXPORT template <typename F>
    struct loop_kernel
    {
        using result_type = void;

        F function;
        std::vector<target> const* targets;    // of the executor
        block_layout const* halo;              // update this one, or nullptr

        // the first iterator, the number of elements, and how many there are
        // in the chunks before this one
        template <typename Iterator>
        command make_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            command c = make_loop_command(chunk);
            if (halo != nullptr)
            {
                add_halo_update(c, first_index(hpx::get<0>(chunk)),
                    hpx::get<1>(chunk), hpx::get<2>(chunk));
            }
            return c;
        }
        static void get_result(std::uint32_t const*) {}

    protected:
        // the index of the element of an iterator, in its vector
        template <typename Iterator>
        static std::uint64_t first_index(Iterator const& it)
        {
            if constexpr (is_target_iterator_v<Iterator>)
                return detail::get_target_ptr(it).index();
            else if constexpr (is_target_zip_iterator_v<Iterator>)
                return first_index(hpx::get<0>(it.get_iterator_tuple()));
            else
                return static_cast<std::uint64_t>(*it);
        }

        // \param before  the number of elements in the chunks before this one
        void add_halo_update(command& c, std::uint64_t const first,
            std::size_t const count, std::size_t const before) const
        {
            // The chunks have to be the blocks of the vector: a core without a
            // chunk would not copy its elements.
            std::size_t const block = before / halo->block_size();
            if (before != block * halo->block_size() ||
                count != halo->size_of(block) || first != before)
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "tensix::update_halo_after",
                    "the algorithm must run for all elements of the vector, "
                    "call update_halo otherwise");
            }
            if (halo->targets() != *targets)
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "tensix::update_halo_after",
                    "the vector is on other Tensix cores than those of the "
                    "executor");
            }

            if (halo->has_halo_copies())
            {
                c.operation |= update_halo_flag;
                c.results[0] = halo->halo_copies_address();
            }
        }

        template <typename Iterator>
        command make_loop_command(
            hpx::tuple<Iterator, std::size_t, std::size_t> const& chunk) const
        {
            std::size_t const count = hpx::get<1>(chunk);
            std::size_t const before = hpx::get<2>(chunk);
            if constexpr (is_target_iterator_v<Iterator>)
            {
                return make_element_command(
                    detail::get_target_ptr(hpx::get<0>(chunk)), count, before);
            }
            else if constexpr (is_target_zip_iterator_v<Iterator>)
            {
                return hpx::invoke_fused(
                    [&](auto const&... its) {
                        return make_zip_command(
                            count, before, detail::get_target_ptr(its)...);
                    },
                    hpx::get<0>(chunk).get_iterator_tuple());
            }
            else
            {
                static_assert(std::is_integral_v<
                                  std::decay_t<decltype(*hpx::get<0>(chunk))>>,
                    "algorithms on Tensix cores need the iterators of a "
                    "hpx::compute::vector with block_allocator, a "
                    "hpx::util::zip_iterator over such iterators, or iterators "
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

        template <typename T>
        command make_element_command(target_ptr<T> const& p,
            std::size_t const count, std::size_t const before) const
        {
            std::size_t const block = get_block(p, count, before);
            auto const* const layout = p.layout();
            return make_command(
                for_each_element<F, device_ptr<T>>{
                    device_ptr<T>(layout->address()), function},
                p.index(), count, block * layout->block_size());
        }

        // The first iterator decides which block the chunk is. The others may
        // start at other elements, also at those in the halo of that block, so
        // each has the address of its own first element, and the indices start
        // at 0.
        template <typename T, typename... Ts>
        command make_zip_command(std::size_t const count,
            std::size_t const before, target_ptr<T> const& p,
            target_ptr<Ts> const&... ps) const
        {
            std::size_t const block = get_block(p, count, before);
            auto const pointers =
                detail::pack_arguments(get_block_ptr(p, block, count),
                    get_block_ptr(ps, block, count)...);
            using pointer = zip_ptr<device_ptr<T>, device_ptr<Ts>...>;
            return make_command(
                for_each_element<F, pointer>{pointer{pointers}, function},
                count);
        }

        // the address of an element in this block, or in its halo
        template <typename T>
        device_ptr<T> get_block_ptr(target_ptr<T> const& p,
            std::size_t const block, std::size_t const count) const
        {
            auto const* const layout = p.layout();
            auto const first = static_cast<std::ptrdiff_t>(p.index()) -
                static_cast<std::ptrdiff_t>(block * layout->block_size());
            auto const halo = static_cast<std::ptrdiff_t>(layout->halo());
            if (block >= layout->blocks() || first < -halo ||
                first + static_cast<std::ptrdiff_t>(count) >
                    static_cast<std::ptrdiff_t>(layout->size_of(block)) + halo)
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "tensix_executor",
                    "an iterator of the zip_iterator leaves the elements that "
                    "the Tensix core has, see the parameter halo of "
                    "block_allocator");
            }
            check_target(*layout, block);
            return device_ptr<T>(layout->address()) + first;
        }

        // the block of the vector that this chunk is, or is a part of
        template <typename T>
        std::size_t get_block(target_ptr<T> const& p, std::size_t const count,
            std::size_t const before) const
        {
            // The chunk has to be in the block of the core that runs it. If a
            // chunk of several starts with a block, all the others do.
            auto const* const layout = p.layout();
            std::size_t const first = p.index();
            std::size_t const size = layout->block_size();
            std::size_t const block = first / size;
            if (first - block * size + count > size ||
                (targets->size() != 1 &&
                    (first != before || first != block * size)))
            {
                throw_not_all();
            }
            check_target(*layout, block);
            return block;
        }

        void check_target(
            block_layout const& layout, std::size_t const block) const
        {
            if (layout.targets()[block] !=
                (*targets)[targets->size() == 1 ? 0 : block])
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "tensix_executor",
                    "the elements are on other Tensix cores than those of "
                    "the executor");
            }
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

            static_assert(function_layout<G>::before == block_arguments);
            return add_function(command{function_operation<G>(),
                                    {static_cast<std::uint32_t>(first),
                                        static_cast<std::uint32_t>(count),
                                        static_cast<std::uint32_t>(origin)},
                                    command_status::success, {}},
                g);
        }

        // for zip_ptr, whose elements are in the memory of a core: their number
        // is small
        template <typename G>
        static command make_command(G const& g, std::size_t const count)
        {
            static_assert(function_layout<G>::before == 1);
            return add_function(command{function_operation<G>(),
                                    {static_cast<std::uint32_t>(count)},
                                    command_status::success, {}},
                g);
        }

        template <typename G>
        static command add_function(command c, G const& g)
        {
            std::memcpy(
                c.arguments + function_layout<G>::before, &g, sizeof(G));
            return c;
        }

        [[noreturn]] static void throw_not_all()
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter, "tensix_executor",
                "algorithms on several Tensix cores must start at index 0, and "
                "run for all elements of the vectors");
        }
    };

    // The kernel for the chunks of an algorithm. Iteration is the function
    // object of the algorithm that runs one chunk (for_each_iteration and the
    // others), without a task size. Each algorithm that runs on Tensix cores
    // has a specialization.
    template <typename Result, typename Iteration>
    struct chunk_kernel_of
    {
        // depends on Iteration, so that it fails only if it is used
        static_assert(sizeof(Iteration) == 0,
            "tensix_executor can't run this algorithm, or not with these "
            "arguments (for instance a projection)");
    };

    // What the algorithms give to an executor. This is the only place that
    // knows of the task size around an iteration, so an algorithm can give one
    // or not. The partitioners may name the function object as a reference
    // (they forward an lvalue); the loop holds a copy either way.
    template <typename Result, typename F>
    struct kernel_of<
        hpx::parallel::util::detail::partitioner_iteration<Result, F>>
    {
        template <typename Loop>
        static auto call(Loop const& loop, std::vector<target> const& targets)
        {
            auto const& iteration = detail::chunk_function(loop.f_);
            return chunk_kernel_of<Result,
                std::decay_t<decltype(iteration)>>::call(iteration, targets);
        }
    };

    // the chunks of hpx::for_each and hpx::for_each_n without projection
    template <typename Policy, typename F>
    struct chunk_kernel_of<void,
        hpx::parallel::detail::for_each_iteration<Policy, F, hpx::identity>>
    {
        template <typename Iteration>
        static auto call(
            Iteration const& iteration, std::vector<target> const& targets)
        {
            auto const& f = detail::unwrap_function(iteration.f_);
            if constexpr (is_halo_update_function<
                              std::decay_t<decltype(f)>>::value)
            {
                auto const& g = detail::unwrap_function(f.function);
                return loop_kernel<std::decay_t<decltype(g)>>{
                    g, &targets, f.layout};
            }
            else
            {
                return loop_kernel<std::decay_t<decltype(f)>>{
                    f, &targets, nullptr};
            }
        }
    };
}}    // namespace hpx::tensix::experimental::detail

namespace hpx::tensix::experimental {

    /// \brief Updates the halo of a vector as a part of a parallel algorithm:
    ///        each Tensix core copies its elements for the neighboring cores
    ///        right after it has run its part of the algorithm.
    ///
    /// \code
    ///     hpx::for_each_n(policy, first, v.size(), update_halo_after(v, f));
    /// \endcode
    /// does the same as
    /// \code
    ///     hpx::for_each_n(policy, first, v.size(), f);
    ///     update_halo(v);
    /// \endcode
    /// but needs no commands for the copies, and only one wait or future.
    ///
    /// \param v  the vector that \a f changes. The algorithm has to run for all
    ///           of its elements, on the same Tensix cores. It must not read
    ///           neighbors from this vector, as they may already be the new
    ///           ones.
    /// \param f  the function object for the algorithm. Wrappers like
    ///           hpx::nano_task can be inside or outside.
    HPX_CXX_CORE_EXPORT template <typename T, typename F>
    auto update_halo_after(
        hpx::compute::vector<T, block_allocator<T>> const& v, F&& f)
    {
        return detail::halo_update_function<std::decay_t<F>>{HPX_FORWARD(F, f),
            v.data() == nullptr ? nullptr : v.data().layout()};
    }
}    // namespace hpx::tensix::experimental
