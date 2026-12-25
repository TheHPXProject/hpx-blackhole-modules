//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run by test_datapar_kernels.py in tt-llk's test harness, which gives it the
// input and checks that the output equals it.
//
// The datapar loop of reduce (hpx/tensix_algorithms/datapar/reduce.hpp) reduces
// values made from the harness's input on the Tensix coprocessor: an
// accumulator tile in Dst, reduced at the end by the SFPU. All three processors
// also reduce the same values one by one from L1, without Dst. The harness only
// checks an output buffer against the input, so the kernel copies the input to
// the output with the transform loop, (v + v) * factor, with factor 0.5f if the
// two results agree and 0.25f if not: a wrong reduction fails every case.
// TEST_OPERATION: 0 sum, 1 product, 2 minimum, 3 maximum (the last two have to
// agree exactly). TEST_CONTROL 1 changes the result without Dst, the negative
// control: every case must fail.
//
// The range starts 3 elements after the buffer, so that the loop combines 1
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

#include <hpx/tensix_algorithms/datapar/reduce.hpp>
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
    namespace dp = tensix::experimental::datapar;

    std::uint32_t const num_tiles = NUM_BLOCKS * NUM_TILES_IN_BLOCK;

    tensix::experimental::backend::init();
    // the tile that iota loads, written by the program in HPX's
    // executor; here by all three, with the same values
    tensix::experimental::backend::write_lane_indices();

    auto const* const a = reinterpret_cast<float const*>(buffer_A[0]);
    auto* const r = reinterpret_cast<float*>(buffer_Res[0]);
    bool const contiguous = buffer_A[1] - buffer_A[0] == 4096 &&
        buffer_Res[1] - buffer_Res[0] == 4096;

    // The values that are reduced, in the output buffer until the end. All
    // three processors write the same ones, and the unpacker starts after
    // TRISC1 and TRISC0 have read back their last one. For the product: close
    // to 1 and -1, so that the product of all neither vanishes nor overflows.
    std::uint32_t const n = num_tiles * 1024;
    if (!contiguous || num_tiles < 2)
        return;    // the output stays as it is: the case fails
    auto volatile* const out = reinterpret_cast<float volatile*>(buffer_Res[0]);
    for (std::uint32_t i = 0; i != n; ++i)
    {
#if TEST_OPERATION == 1
        float const v = 1.0f + ((i & 1) != 0 ? a[i] : -a[i]) * 0.015625f;
        out[i] = i % 7 == 3 ? -v : v;
#else
        out[i] = a[i] - 0.5f;
#endif
    }
    static_cast<void>(out[n - 1]);
    tensix::experimental::backend::broadcast_from_math(0);
    auto const* const x = reinterpret_cast<float const*>(buffer_Res[0]);

    // on the coprocessor, and one by one from L1; the orders differ
#if TEST_OPERATION == 0
    std::plus<> const reduce_op;
    float const init = 0.0f;
#elif TEST_OPERATION == 1
    std::multiplies<> const reduce_op;
    float const init = 1.0f;
#elif TEST_OPERATION == 2
    tensix::experimental::minimum const reduce_op;
    float const init = 1e6f;
#else
    tensix::experimental::maximum const reduce_op;
    float const init = -1e6f;
#endif
    float result = dp::reduce_n(x + 3, n - 3, init, reduce_op);
    result = dp::reduce_n(x, 3, result, reduce_op);

    float expected = init;
    [[maybe_unused]] float magnitude = 0.0f;
    for (std::uint32_t i = 0; i != n; ++i)
    {
        expected = reduce_op(expected, x[i]);
        magnitude += x[i] < 0.0f ? -x[i] : x[i];
    }
    float const size = expected < 0.0f ? -expected : expected;
#if TEST_OPERATION == 0
    float const tolerance = 1e-6f * magnitude;
#elif TEST_OPERATION == 1
    float const tolerance = 1e-4f * size;
#else
    float const tolerance = 0.0f;
#endif
    if (TEST_CONTROL)
        expected += 1.0f + size;

    float const difference =
        result < expected ? expected - result : result - expected;
    float const factor = difference <= tolerance ? 0.5f : 0.25f;

    auto const op = [factor](auto const& v) { return (v + v) * factor; };
    dp::transform_n(a, n, r, op);
}
