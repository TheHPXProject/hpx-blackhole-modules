//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run by test_datapar_kernels.py in tt-llk's test harness, which gives it the
// input and checks that the output equals it.
//
// The datapar loops of count_if, find_if, mismatch, min_element, max_element
// and minmax_element against the same searches one by one from L1 on all three
// processors. The range has every whole number from 0 to n - 1 once, in no
// order (n is a power of two), for the minima and maxima divided by 16, so that
// every value is there 16 times. As in reduce.cpp the kernel then copies the
// input to the output, right only if all results agree. Every processor
// compares, as each of them goes on with the results.
//
// TEST_OPERATION: 0 count_if, 1 find_if, 2 mismatch, 3 min_element and
// max_element, 4 minmax_element, 5 min_element with another order. TEST_CONTROL
// 1 changes the expected results by one, the negative control: every case must
// fail.

#include <cstdint>
#include <initializer_list>

#include "ckernel.h"
#include "llk_defs.h"

// Globals
std::uint32_t unp_cfg_context = 0;
std::uint32_t pack_sync_tile_dst_ptr = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#include "params.h"

#include <hpx/tensix_algorithms/datapar/count.hpp>
#include <hpx/tensix_algorithms/datapar/find.hpp>
#include <hpx/tensix_algorithms/datapar/minmax.hpp>
#include <hpx/tensix_algorithms/datapar/mismatch.hpp>
#include <hpx/tensix_algorithms/datapar/transform.hpp>

static_assert(
    is_fp32_dest_acc_en, "run with DestAccumulation.Yes (FP32 in Dst)");

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int NUM_BLOCKS = params.NUM_BLOCKS;
    std::uint32_t const NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    Operand const& buffer_A = params.buffer_A;
    Operand const& buffer_Res = params.buffer_Res;
#endif
    namespace te = tensix::experimental;
    namespace dp = te::datapar;

    std::uint32_t const num_tiles = NUM_BLOCKS * NUM_TILES_IN_BLOCK;
    std::uint32_t const n = num_tiles * 1024;

    te::backend::init();
    // the tile that iota loads, written by the program in HPX's
    // executor; here by all three, with the same values
    te::backend::write_lane_indices();

    if (num_tiles < 2 || (n & (n - 1)) != 0 ||
        buffer_A[1] - buffer_A[0] != 4096 ||
        buffer_Res[1] - buffer_Res[0] != 4096)
        return;    // the output stays as it is: the case fails

    // All three processors write the same values, and the unpacker starts after
    // TRISC1 and TRISC0 have read back their last one.
    constexpr std::uint32_t shift = TEST_OPERATION >= 3 ? 4 : 0;
    auto const number = [n](std::uint32_t i) {
        return ((i * 2654435761u + 12345u) & (n - 1)) >> shift;
    };
    // for 5 on both sides of 0
    float const middle =
        TEST_OPERATION == 5 ? static_cast<float>(n / 32) : 0.0f;
    auto volatile* const out = reinterpret_cast<float volatile*>(buffer_Res[0]);
    for (std::uint32_t i = 0; i != n; ++i)
        out[i] = static_cast<float>(number(i)) - middle;
    static_cast<void>(out[n - 1]);
    te::backend::broadcast_from_math(0);
    auto const* const x = reinterpret_cast<float const*>(buffer_Res[0]);

    // the range starts 3 elements after the buffer: 1 element alone, tiles,
    // the last 1,020 elements alone
    std::uint32_t const m = n - 3;
    constexpr std::uint32_t control = TEST_CONTROL;
    bool ok = true;

#if TEST_OPERATION == 0
    for (std::uint32_t const limit :
        std::initializer_list<std::uint32_t>{0, 1, n / 3, n - 1, n})
    {
        std::uint32_t expected = control;
        for (std::uint32_t i = 3; i != n; ++i)
            expected += number(i) < limit ? 1 : 0;
        float const value = static_cast<float>(limit);
        ok = ok && dp::count_if_n(x + 3, m, [value](auto const& v) {
            return v < value;
        }) == expected;
    }
#elif TEST_OPERATION <= 2
    // alone, the first and last lanes of tiles, a lane in each face, alone
    for (std::uint32_t const at :
        std::initializer_list<std::uint32_t>{0, 1, 2, 1024, 1025, 1025 + 255,
            1025 + 256, 1025 + 600, 1025 + 1000, m - 1021, m - 1020, m - 1})
    {
        float const value = static_cast<float>(number(at + 3));
#if TEST_OPERATION == 1
        ok = ok && dp::find_if_n(x + 3, m, [value](auto const& v) {
            return v == value;
        }) == x + 3 + at + control;
#else
        // (all pairs are equal, the predicate is false for one of them)
        auto const r = dp::mismatch_n(
            x + 3, m, x + 3, [value](auto const& a, auto const& b) {
                return a + b != 2 * value;
            });
        ok = ok && r.in1 == x + 3 + at + control && r.in2 == r.in1;
#endif
    }
#if TEST_OPERATION == 1
    // none, and the first of many
    ok = ok && dp::find_if_n(x + 3, m, [](auto const& v) {
        return v < 0.0f;
    }) == x + n;
    std::uint32_t first = 3;
    while (number(first) >= n / 1024)
        ++first;
    ok = ok && dp::find_if_n(x + 3, m, [n](auto const& v) {
        return v < static_cast<float>(n / 1024);
    }) == x + first;
#else
    // the default predicate: all equal, then the first pair that isn't (the
    // ranges are 4 elements apart, both are aligned at the same element)
    ok =
        ok && dp::equal_n(x + 3, m, x + 3) && !dp::equal_n(x + 3, m - 4, x + 7);
#endif
#else
    // one by one; the order for 5: by the squares
    auto const less = [](auto const& a, auto const& b) {
#if TEST_OPERATION == 5
        return a * a < b * b;
#else
        return a < b;
#endif
    };
    std::uint32_t smallest = 3, largest = 3, last_largest = 3;
    for (std::uint32_t i = 4; i != n; ++i)
    {
        if (less(x[i], x[smallest]))
            smallest = i;
        if (less(x[largest], x[i]))
            largest = i;
        if (!less(x[i], x[last_largest]))
            last_largest = i;
    }
#if TEST_OPERATION == 3
    ok = dp::min_element_n(x + 3, m) == x + smallest + control &&
        dp::max_element_n(x + 3, m) == x + largest;
#elif TEST_OPERATION == 4
    auto const r = dp::minmax_element_n(x + 3, m);
    ok = r.min == x + smallest + control && r.max == x + last_largest;
#else
    ok = dp::min_element_n(x + 3, m, less) == x + smallest + control;
#endif
    static_cast<void>(largest);
    static_cast<void>(last_largest);
#endif

    float const factor = ok ? 0.5f : 0.25f;
    dp::transform_n(reinterpret_cast<float const*>(buffer_A[0]), n,
        reinterpret_cast<float*>(buffer_Res[0]),
        [factor](auto const& v) { return (v + v) * factor; });
}
