//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run by test_datapar_kernels.py in tt-llk's test harness, which gives it the
// input and checks that the output equals it.
//
// The datapar loop of transform with two inputs
// (hpx/tensix_algorithms/datapar/transform.hpp): both inputs are the harness's
// input buffer, and the operator's result, (a + b) * 0.5f, equals it exactly,
// so that the harness's datacopy check applies. Each tile step takes three
// tiles of Dst (the two inputs and one temporary, used twice).
//
// The range starts 3 elements after the buffers, so that the loop does one
// element alone to reach the 16-byte alignment, then tiles that straddle the
// harness's tiles, then the last 1,020 elements one by one; the first 3 are a
// second call that is all single elements. TEST_CONTROL 1 is the negative
// control: every case must fail.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"

// Globals
std::uint32_t unp_cfg_context = 0;
std::uint32_t pack_sync_tile_dst_ptr = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#include "params.h"

#include <hpx/tensix_algorithms/datapar/transform.hpp>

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

    std::uint32_t const num_tiles = NUM_BLOCKS * NUM_TILES_IN_BLOCK;

    tensix::experimental::backend::init();
    // the tile that iota loads, written by the program in HPX's
    // executor; here by all three, with the same values
    tensix::experimental::backend::write_lane_indices();

    auto const op = [](auto const& a, auto const& b) {
        return (a + b) * test_factor;
    };

    auto const* const a = reinterpret_cast<float const*>(buffer_A[0]);
    auto* const r = reinterpret_cast<float*>(buffer_Res[0]);
    bool const contiguous = buffer_A[1] - buffer_A[0] == 4096 &&
        buffer_Res[1] - buffer_Res[0] == 4096;

    if (contiguous && num_tiles >= 2)
    {
        std::uint32_t const n = num_tiles * 1024;
        dp::transform_n(a + 3, n - 3, a + 3, r + 3, op);
        dp::transform_n(a, 3, a, r, op);
    }
    else
    {
        for (std::uint32_t t = 0; t != num_tiles; ++t)
        {
            auto const* const at = reinterpret_cast<float const*>(buffer_A[t]);
            dp::transform_n(
                at, 1024, at, reinterpret_cast<float*>(buffer_Res[t]), op);
        }
    }
}
