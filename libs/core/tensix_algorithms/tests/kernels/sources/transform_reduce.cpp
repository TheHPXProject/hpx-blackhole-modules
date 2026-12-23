//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run by test_datapar_kernels.py in tt-llk's test harness, which gives it the
// input and checks that the output equals it.
//
// The datapar loops of transform_reduce
// (hpx/tensix_algorithms/datapar/transform_reduce.hpp) on the Tensix
// coprocessor against the same calculation one by one from L1 on all three
// processors, without Dst. As in reduce.cpp the kernel then copies the input to
// the output, right only if the two results agree.
//
// The second range is the input backwards, minus 0.5f, so that wrong pairs give
// another result. TEST_OPERATION: 0 sum of v * v - 0.25f, one input; 1 sum of
// the products, two inputs (the defaults); 2 sum of the squared differences,
// two inputs; 3 maximum of the differences, two inputs, has to agree exactly.
// TEST_CONTROL 1 changes the result without Dst, the negative control: every
// case must fail.
//
// The ranges start 3 elements after the buffers, so that the loop does 1
// element alone to reach the 16-byte alignment, then tiles, then the last 1,020
// elements one by one; the first 3 are added after.

#include <cstdint>
#include <functional>

#include "ckernel.h"
#include "llk_defs.h"

// Globals
std::uint32_t unp_cfg_context = 0;
std::uint32_t pack_sync_tile_dst_ptr = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#include "params.h"

#include <hpx/tensix_algorithms/datapar/transform.hpp>
#include <hpx/tensix_algorithms/datapar/transform_reduce.hpp>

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

    if (num_tiles < 2 || buffer_A[1] - buffer_A[0] != 4096 ||
        buffer_Res[1] - buffer_Res[0] != 4096)
        return;    // the output stays as it is: the case fails

    // All three processors write the same values, and the unpacker starts after
    // TRISC1 and TRISC0 have read back their last one.
    auto const* const a = reinterpret_cast<float const*>(buffer_A[0]);
    auto volatile* const out = reinterpret_cast<float volatile*>(buffer_Res[0]);
    for (std::uint32_t i = 0; i != n; ++i)
        out[i] = a[n - 1 - i] - 0.5f;
    static_cast<void>(out[n - 1]);
    te::backend::broadcast_from_math(0);
    auto const* const x = reinterpret_cast<float const*>(buffer_Res[0]);

#if TEST_OPERATION == 0
    std::plus<> const op;
    float const init = 0.0f;
    auto const convert = [](auto const& v) { return v * v - 0.25f; };
    auto const run = [&](std::uint32_t first, std::uint32_t count, float r) {
        return dp::transform_reduce_n(x + first, count, r, op, convert);
    };
    auto const value = [&](std::uint32_t i) { return convert(x[i]); };
#elif TEST_OPERATION == 1
    std::plus<> const op;
    float const init = 0.0f;
    auto const run = [&](std::uint32_t first, std::uint32_t count, float r) {
        return dp::transform_reduce_n(a + first, count, x + first, r);
    };
    auto const value = [&](std::uint32_t i) { return a[i] * x[i]; };
#else
#if TEST_OPERATION == 2
    std::plus<> const op;
    float const init = 0.0f;
    auto const convert = [](auto const& v, auto const& w) {
        auto d = v - w;
        d *= d;
        return d;
    };
#else
    te::maximum const op;
    float const init = -1e6f;
    std::minus<> const convert;
#endif
    auto const run = [&](std::uint32_t first, std::uint32_t count, float r) {
        return dp::transform_reduce_n(
            a + first, count, x + first, r, op, convert);
    };
    auto const value = [&](std::uint32_t i) { return convert(a[i], x[i]); };
#endif

    // on the coprocessor, and one by one from L1; the orders differ
    float const result = run(0, 3, run(3, n - 3, init));

    float expected = init;
    float magnitude = 0.0f;
    for (std::uint32_t i = 0; i != n; ++i)
    {
        float const v = value(i);
        expected = op(expected, v);
        magnitude += v < 0.0f ? -v : v;
    }
    float const tolerance = TEST_OPERATION == 3 ? 0.0f : 2e-6f * magnitude;
    if (TEST_CONTROL)
        expected += 1.0f + (expected < 0.0f ? -expected : expected);

    float const difference =
        result < expected ? expected - result : result - expected;
    float const factor = difference <= tolerance ? 0.5f : 0.25f;

    dp::transform_n(a, n, reinterpret_cast<float*>(buffer_Res[0]),
        [factor](auto const& v) { return (v + v) * factor; });
}
