//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Kernels for the compute processors of a Tensix core, for compute_kernels.cpp:
// the datapar loops on the tiles of a core's memory. Addresses are those in it.
//
// COMPUTE_KERNELS_CONTROL: every kernel makes a mistake at its end, for the
// negative control.

#pragma once

#include <hpx/async_tensix/kernel/compute.hpp>
#include <hpx/async_tensix/kernel/kernel_list.hpp>
#include <hpx/tensix_algorithms/datapar/find.hpp>
#include <hpx/tensix_algorithms/datapar/for_each.hpp>
#include <hpx/tensix_algorithms/datapar/reduce.hpp>
#include <hpx/tensix_algorithms/datapar/transform.hpp>

#include <cstdint>
#include <functional>

namespace tiles {

    namespace tensix = hpx::tensix::experimental;
    namespace datapar = ::tensix::experimental::datapar;

    // the number of elements that a kernel handles: the control leaves out the
    // last one
    constexpr std::uint32_t length(std::uint32_t const count)
    {
#if defined(COMPUTE_KERNELS_CONTROL)
        return count == 0 ? 0 : count - 1;
#else
        return count;
#endif
    }

    struct nothing
    {
        std::uint32_t unused = 0;

        void operator()() const {}
    };

    // out[i] = in[i] * scale + shift
    struct transform
    {
        std::uint32_t in, count, out;
        float scale, shift;

        void operator()() const
        {
            datapar::transform_n(tensix::core_pointer<float const>(in),
                length(count), tensix::core_pointer<float>(out),
                [f = *this](auto const& v) { return v * f.scale + f.shift; });
        }
    };

    // out[i] = (a[i] + b[i]) * scale
    struct transform2
    {
        std::uint32_t a, count, b, out;
        float scale;

        void operator()() const
        {
            datapar::transform_n(tensix::core_pointer<float const>(a),
                length(count), tensix::core_pointer<float const>(b),
                tensix::core_pointer<float>(out),
                [f = *this](auto const& x, auto const& y) {
                    return (x + y) * f.scale;
                });
        }
    };

    // v[i] = v[i] * scale + shift
    struct for_each
    {
        std::uint32_t data, count;
        float scale, shift;

        void operator()() const
        {
            datapar::for_each_n(tensix::core_pointer<float>(data),
                length(count),
                [f = *this](auto& v) { v = v * f.scale + f.shift; });
        }
    };

    // init + v[0] + v[1] + ...
    struct sum
    {
        std::uint32_t data, count;
        float init;

        float operator()() const
        {
            return datapar::reduce_n(tensix::core_pointer<float const>(data),
                length(count), init, std::plus<>());
        }
    };

    struct maximum
    {
        std::uint32_t data, count;
        float init;

        float operator()() const
        {
            return datapar::reduce_n(tensix::core_pointer<float const>(data),
                length(count), init, ::tensix::experimental::maximum());
        }
    };

    // the index of the first element that is larger, or count
    struct find_larger
    {
        std::uint32_t data, count;
        float limit;

        std::uint32_t operator()() const
        {
            auto const* const first = tensix::core_pointer<float const>(data);
            auto const* const last = datapar::find_if_n(first, count,
                [f = *this](auto const& v) { return v > f.limit; });
            return static_cast<std::uint32_t>(last - first) + count -
                length(count);
        }
    };

    HPX_TENSIX_KERNELS(
        nothing, transform, transform2, for_each, sum, maximum, find_larger);
}    // namespace tiles
