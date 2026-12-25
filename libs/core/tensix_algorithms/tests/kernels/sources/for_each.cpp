//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run by test_datapar_kernels.py in tt-llk's test harness, which gives it the
// input and checks that the output equals it.
//
// The datapar loop of for_each (hpx/tensix_algorithms/datapar/for_each.hpp)
// changes its range in place, and the harness compares the output buffer with
// the input: the kernel puts half of the input into the output buffer, and
// for_each doubles it there. A loop that misses an element, or changes one
// twice, fails.
//
// The range starts 3 elements after the buffer, so that the loop does one
// element alone to reach the 16-byte alignment, then tiles, then the last 1,020
// elements one by one; a second call does the first 3. The negative control,
// TEST_CONTROL 1, must fail every case.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"

// Globals
std::uint32_t unp_cfg_context = 0;
std::uint32_t pack_sync_tile_dst_ptr = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#include "params.h"

#include <hpx/tensix_algorithms/datapar/for_each.hpp>

static_assert(
    is_fp32_dest_acc_en, "run with DestAccumulation.Yes (FP32 in Dst)");

constexpr float test_factor = TEST_CONTROL ? 0.25f : 0.5f;

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int NUM_BLOCKS = params.NUM_BLOCKS;
    std::uint32_t const NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    Operand const& buffer_A = params.buffer_A;
    Operand const& buffer_Res = params.buffer_Res;
#endif
    namespace dp = tensix::experimental::datapar;

    std::uint32_t const n = NUM_BLOCKS * NUM_TILES_IN_BLOCK * 1024;

    tensix::experimental::backend::init();
    // the tile that iota loads, written by the program in HPX's
    // executor; here by all three, with the same values
    tensix::experimental::backend::write_lane_indices();

    // All three processors write the same values, and the unpacker starts after
    // TRISC1 and TRISC0 have read back their last one.
    auto const* const a = reinterpret_cast<float const*>(buffer_A[0]);
    auto volatile* const out = reinterpret_cast<float volatile*>(buffer_Res[0]);
    for (std::uint32_t i = 0; i != n; ++i)
        out[i] = a[i] * 0.5f;
    static_cast<void>(out[n - 1]);
    tensix::experimental::backend::broadcast_from_math(0);

    auto* const r = reinterpret_cast<float*>(buffer_Res[0]);
    auto const f = [](auto& v) { v = v * (4.0f * test_factor); };
    float* const end = dp::for_each_n(r + 3, n - 3, f);
    if (end == r + n)
        dp::for_each_n(r, 3, f);
}
