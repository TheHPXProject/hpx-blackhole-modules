//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run by test_datapar_kernels.py in tt-llk's test harness, which gives it the
// input and checks that the output equals it.
//
// The datapar loops of fill and copy (hpx/tensix_algorithms/datapar/fill.hpp,
// copy.hpp). TEST_OPERATION 0 fills the output buffer except for its first 3
// and last 5 elements. 1 copies the first half of the output buffer to the
// second half, bit patterns of all kinds: normal numbers of all exponents, both
// zeros, infinities, NaN, denormals only with TEST_OPERATION 2, which copies
// too. TRISC2 waits for its packer, then compares every element with what it
// has to be, the ones around the range too. At the end the kernel copies the
// input to the output with copy_n, and TRISC2 changes the first element after
// that if the comparison failed. TEST_CONTROL 1 expects one element to be
// different, the negative control: every case must fail.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"

// Globals
std::uint32_t unp_cfg_context = 0;
std::uint32_t pack_sync_tile_dst_ptr = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#include "params.h"

#include <hpx/tensix_algorithms/datapar/copy.hpp>
#include <hpx/tensix_algorithms/datapar/fill.hpp>

static_assert(
    is_fp32_dest_acc_en, "run with DestAccumulation.Yes (FP32 in Dst)");

namespace te = tensix::experimental;
namespace dp = te::datapar;

// a pattern for element i
inline std::uint32_t pattern(std::uint32_t i)
{
    std::uint32_t const v = i * 2654435761u;
    switch (i % 37)
    {
    case 5:
        return 0x00000000u;
    case 11:
        return 0x80000000u;
    case 17:
        return 0x7f800000u;
    case 23:
        return 0xff800000u;
    case 29:
        return 0x7fc00000u | (v >> 12);
    case 31:
        return 0xffc00000u | (v >> 12);
    default:
        break;
    }
    // exponent 0: a zero or a denormal; 255: infinity or NaN
    std::uint32_t const exponent = (v >> 23) & 0xffu;
#if TEST_OPERATION == 2
    if (exponent == 255)
#else
    if (exponent == 0 || exponent == 255)
#endif
        return v ^ 0x40000000u;
    return v;
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int NUM_BLOCKS = params.NUM_BLOCKS;
    std::uint32_t const NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    Operand const& buffer_A = params.buffer_A;
    Operand const& buffer_Res = params.buffer_Res;
#endif
    std::uint32_t const num_tiles = NUM_BLOCKS * NUM_TILES_IN_BLOCK;
    std::uint32_t const n = num_tiles * 1024;

    te::backend::init();
    // the tile that iota loads, written by the program in HPX's
    // executor; here by all three, with the same values
    te::backend::write_lane_indices();

    if (num_tiles < 2 || buffer_A[1] - buffer_A[0] != 4096 ||
        buffer_Res[1] - buffer_Res[0] != 4096)
        return;    // the output stays as it is: the case fails

    // what is there before: all three processors write the same values, and
    // the unpacker starts after TRISC1 and TRISC0 have read back their last one
    auto volatile* const out =
        reinterpret_cast<std::uint32_t volatile*>(buffer_Res[0]);
    std::uint32_t const half = n / 2;
    for (std::uint32_t i = 0; i != n; ++i)
        out[i] = TEST_OPERATION != 0 && i < half ? pattern(i) : 0xbf800000u;
    static_cast<void>(out[n - 1]);
    te::backend::broadcast_from_math(0);

    auto* const r = reinterpret_cast<float*>(buffer_Res[0]);
#if TEST_OPERATION == 0
    [[maybe_unused]] bool ok = dp::fill_n(r + 3, n - 8, 0.7f) == r + n - 5;
#else
    auto const end =
        dp::copy_n(static_cast<float const*>(r) + 3, half - 8, r + half + 3);
    [[maybe_unused]] bool ok = end.in == r + half - 5 && end.out == r + n - 5;
#endif

#if defined(LLK_TRISC_PACK)
    // the packer has written everything
    TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
    ckernel::tensix_sync();
    std::uint32_t const control = TEST_CONTROL ? n - 2000 : n;
    for (std::uint32_t i = 0; i != n; ++i)
    {
#if TEST_OPERATION == 0
        std::uint32_t expected =
            i >= 3 && i < n - 5 ? 0x3f333333u : 0xbf800000u;
#else
        std::uint32_t expected = i < half ? pattern(i) :
            i >= half + 3 && i < n - 5    ? pattern(i - half) :
                                            0xbf800000u;
#endif
        if (i == control)
            expected ^= 1;
        ok = ok && out[i] == expected;
    }
#endif

    // the other two processors wait here until TRISC2 has compared
#if defined(LLK_TRISC_PACK)
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 1);
#elif defined(LLK_TRISC_MATH)
    static_cast<void>(ckernel::mailbox_read(ckernel::ThreadId::PackThreadId));
#endif
    te::backend::broadcast_from_math(0);

    dp::copy_n(reinterpret_cast<float const*>(buffer_A[0]), n, r);
#if defined(LLK_TRISC_PACK)
    TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
    ckernel::tensix_sync();
    if (!ok)
        out[0] = 0xc2c80000u;    // -100
#endif
}
