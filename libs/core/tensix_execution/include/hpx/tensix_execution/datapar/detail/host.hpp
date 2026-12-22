//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A host model of the Tensix backend. Dst is an array of tile
// slots; the slot allocation, the dest sections and the deferred stores are
// the same as on the device, so that running the loops with it shows
// how many slots and sections they need, and whether the results are right.
// Lane i of a pack is element i in memory: the unpacker reads 1,024
// contiguous values as the 4 faces of a tile, and the packer writes them back
// in the same order, so element-wise operations never see the tile layout.

#pragma once

#include <hpx/tensix_execution/datapar/detail/dst_slots.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>

namespace tensix::experimental::backend {

    inline constexpr std::uint32_t invalid = detail::invalid_slot;
    inline TENSIX_SIMD_CORE_LOCAL float dst[detail::dst_slots][1024];

    // statistics, for the host tests (of the thread that runs the loops)
    struct counters_t
    {
        unsigned long loads = 0, stores = 0, sfpu_passes = 0, lane_reads = 0,
                      scalar_stores = 0;
    };
    inline TENSIX_SIMD_CORE_LOCAL counters_t counters;

    inline std::uint32_t acquire() noexcept
    {
        bool opens;
        return detail::take_slot(opens);
    }

    inline void release(std::uint32_t s) noexcept
    {
        if (detail::give_slot(s))
        {
            // the packer: all pending stores of the section
            for (std::uint32_t i = 0; i != detail::allocator.num_pending; ++i)
            {
                auto const& p = detail::allocator.pending[i];
                std::memcpy(p.address, dst[p.slot],
                    p.count == 0 ? sizeof(dst[0]) : p.count * sizeof(float));
            }
            detail::close_section();
        }
    }

    inline float eval(op o, float a, float b) noexcept
    {
        switch (o)
        {
        case op::add:
            return a + b;
        case op::sub:
            return a - b;
        case op::mul:
            return a * b;
        case op::div:
            return a / b;
        case op::min:
            return std::min(a, b);
        case op::max:
            return std::max(a, b);
        case op::lt:
            return a < b ? 1.0f : 0.0f;
        case op::le:
            return a <= b ? 1.0f : 0.0f;
        case op::gt:
            return a > b ? 1.0f : 0.0f;
        case op::ge:
            return a >= b ? 1.0f : 0.0f;
        case op::eq:
            return a == b ? 1.0f : 0.0f;
        case op::ne:
            return a != b ? 1.0f : 0.0f;
        case op::land:
            return a * b;
        case op::lor:
            return std::max(a, b);
        case op::lxor:
            return a != b ? 1.0f : 0.0f;
        case op::neg:
            return -a;
        case op::abs:
            return std::fabs(a);
        case op::sqrt:
            return std::sqrt(a);
        case op::lnot:
            return 1.0f - a;
        case op::copy:
            return a;
        }
        return 0.0f;
    }

    inline void load(std::uint32_t s, float const* p) noexcept
    {
        ++counters.loads;
        std::memcpy(dst[s], p, sizeof(dst[0]));
    }
    inline void store(std::uint32_t s, float* p) noexcept
    {
        ++counters.stores;
        detail::add_store(s, p);
    }

    // The first n elements. The other lanes are unspecified (on the device
    // what follows the range in L1): NaN here, so that a loop that uses them
    // fails its tests.
    inline void load_n(std::uint32_t s, float const* p, std::size_t n) noexcept
    {
        ++counters.loads;
        std::fill(std::copy_n(p, n, dst[s]), dst[s] + 1024,
            std::numeric_limits<float>::quiet_NaN());
    }
    inline void store_n(std::uint32_t s, float* p, std::size_t n) noexcept
    {
        ++counters.stores;
        detail::add_store(s, p, static_cast<std::uint32_t>(n));
    }
    inline void scalar_store(float* p, float v) noexcept
    {
        ++counters.scalar_stores;
        *p = v;
    }
    inline void fill(std::uint32_t s, float v) noexcept
    {
        ++counters.sfpu_passes;
        std::fill_n(dst[s], 1024, v);
    }
    inline void iota(std::uint32_t s) noexcept
    {
        ++counters.loads;
        for (int i = 0; i != 1024; ++i)
            dst[s][i] = float(i);
    }
    inline void unary(op o, std::uint32_t r, std::uint32_t a) noexcept
    {
        ++counters.sfpu_passes;
        for (int i = 0; i != 1024; ++i)
            dst[r][i] = eval(o, dst[a][i], 0.0f);
    }
    inline void binary(
        op o, std::uint32_t r, std::uint32_t a, std::uint32_t b) noexcept
    {
        ++counters.sfpu_passes;
        for (int i = 0; i != 1024; ++i)
            dst[r][i] = eval(o, dst[a][i], dst[b][i]);
    }
    inline void binary_scalar(
        op o, std::uint32_t r, std::uint32_t a, float b, bool reversed) noexcept
    {
        ++counters.sfpu_passes;
        for (int i = 0; i != 1024; ++i)
            dst[r][i] =
                reversed ? eval(o, b, dst[a][i]) : eval(o, dst[a][i], b);
    }
    inline void select(std::uint32_t r, std::uint32_t m, std::uint32_t t,
        std::uint32_t f) noexcept
    {
        ++counters.sfpu_passes;
        for (int i = 0; i != 1024; ++i)
            dst[r][i] = dst[m][i] > 0.5f ? dst[t][i] : dst[f][i];
    }
    inline void fma(std::uint32_t r, std::uint32_t a, std::uint32_t b,
        std::uint32_t c) noexcept
    {
        ++counters.sfpu_passes;
        for (int i = 0; i != 1024; ++i)
            dst[r][i] = std::fma(dst[a][i], dst[b][i], dst[c][i]);
    }
    inline float lane_get(std::uint32_t s, std::size_t i) noexcept
    {
        ++counters.lane_reads;
        return dst[s][i];
    }
    inline void lane_set(std::uint32_t s, std::size_t i, float v) noexcept
    {
        dst[s][i] = v;
    }
    inline float reduce_sum(std::uint32_t s) noexcept
    {
        ++counters.lane_reads;
        float r = 0;
        for (float v : dst[s])
            r += v;
        return r;
    }
    inline float reduce_product(std::uint32_t s) noexcept
    {
        ++counters.lane_reads;
        return std::accumulate(
            dst[s], dst[s] + 1024, 1.0f, std::multiplies<>());
    }
    inline float reduce_min(std::uint32_t s) noexcept
    {
        ++counters.lane_reads;
        return *std::min_element(dst[s], dst[s] + 1024);
    }
    inline float reduce_max(std::uint32_t s) noexcept
    {
        ++counters.lane_reads;
        return *std::max_element(dst[s], dst[s] + 1024);
    }
    inline int find_first_set(std::uint32_t s) noexcept
    {
        ++counters.lane_reads;
        for (int i = 0; i != 1024; ++i)
            if (dst[s][i] > 0.5f)
                return i;
        return -1;
    }
    inline int find_last_set(std::uint32_t s) noexcept
    {
        ++counters.lane_reads;
        for (int i = 1023; i >= 0; --i)
            if (dst[s][i] > 0.5f)
                return i;
        return -1;
    }
}    // namespace tensix::experimental::backend
