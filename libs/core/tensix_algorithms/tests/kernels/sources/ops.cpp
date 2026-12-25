//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run by test_datapar_kernels.py in tt-llk's test harness, which gives it the
// input and checks that the output equals it.
//
// Checks the operations of the tile pack (tensix_execution, datapar/simd.hpp)
// on two tiles of the harness's input, shifted to both signs: each result is
// read back lane by lane from Dst, at 12 places in all four faces, and compared
// with the same operation on the scalars in L1. A check must also refuse the
// expected value plus one, so that one that can't fail counts as failed. Every
// check is a dest section, so both halves of Dst are read. The output is the
// input if all checks hold; otherwise it is the input times 1 + 2 * n, n the
// number of the first check that failed, and every case of the harness fails.
// TEST_CONTROL 1 makes the last check wrong, the negative control.
// TEST_OPERATION (1 to 14) selects the checks: all of them don't fit into the
// 32 KB for code of a processor.

#include <cstddef>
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

namespace {

    namespace te = tensix::experimental;
    using tile = te::simd<float, te::simd_abi::tile>;

    float const* a;
    float const* b;
    int number = 0;
    int failed = 0;

    float magnitude(float v)
    {
        return v < 0.0f ? -v : v;
    }

    bool close(float v, float expected)
    {
        return magnitude(v - expected) <= 2e-6f * magnitude(expected) + 1e-30f;
    }

    void record(bool ok)
    {
        ++number;
        if (!ok && failed == 0)
            failed = number;
    }

    [[maybe_unused]] void check_value(float v, float expected)
    {
        record(close(v, expected) &&
            !close(v, expected + 1.0f + 0.01f * magnitude(expected)));
    }

    __attribute__((noinline)) float const* shifted(
        std::uint32_t from, std::uint32_t to, float offset)
    {
        auto const* const in = reinterpret_cast<float const*>(from);
        auto volatile* const out = reinterpret_cast<float volatile*>(to);
#pragma GCC unroll 1
        for (int i = 0; i != 1024; ++i)
            out[i] = in[i] - offset;
        static_cast<void>(out[1023]);
        return reinterpret_cast<float const*>(to);
    }

    constexpr std::uint16_t lanes[] = {
        0, 1, 17, 100, 255, 256, 300, 511, 512, 777, 1000, 1023};

    constexpr std::size_t num_lanes = sizeof(lanes) / sizeof(lanes[0]);

    // compares the lanes of a tile, or of a mask (1 or 0), in Dst
    [[maybe_unused]] __attribute__((noinline)) void check_lanes(
        std::uint32_t slot, float const* expected)
    {
        bool ok = true;
#pragma GCC unroll 1
        for (std::size_t n = 0; n != num_lanes; ++n)
        {
            float const v = te::backend::lane_get(slot, lanes[n]);
            float const e = expected[n];
            ok =
                ok && close(v, e) && !close(v, e + 1.0f + 0.01f * magnitude(e));
        }
        record(ok);
    }

    // f on the tiles against g on the scalars
    template <typename F, typename G>
    __attribute__((noinline)) void check(F f, G g)
    {
        float expected[num_lanes];
#pragma GCC unroll 1
        for (std::size_t n = 0; n != num_lanes; ++n)
            expected[n] = static_cast<float>(g(a[lanes[n]], b[lanes[n]]));

        tile const x(a, te::vector_aligned_tag{});
        tile const y(b, te::vector_aligned_tag{});
        auto const r = f(x, y);
        check_lanes(r.native(), expected);
    }
}    // namespace

#define CHECK(expr)                                                            \
    check([]([[maybe_unused]] auto const& x,                                   \
              [[maybe_unused]] auto const& y) { return expr; },                \
        []([[maybe_unused]] float x, [[maybe_unused]] float y) {               \
            return expr;                                                       \
        })

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int NUM_BLOCKS = params.NUM_BLOCKS;
    std::uint32_t const NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    Operand const& buffer_A = params.buffer_A;
    Operand const& buffer_Res = params.buffer_Res;
#endif
    std::uint32_t const num_tiles = NUM_BLOCKS * NUM_TILES_IN_BLOCK;

    te::backend::init();
    // the tile that iota loads, written by the program in HPX's
    // executor; here by all three, with the same values
    te::backend::write_lane_indices();
    // The harness's values are all positive: the checks use two tiles of them
    // moved to both sides of 0, kept in the output buffer until the end. All
    // three processors write the same values; the unpacker starts after
    // TRISC1 and TRISC0 have read back their last ones.
    a = shifted(buffer_A[0], buffer_Res[0], 0.5f);
    b = shifted(buffer_A[1], buffer_Res[1], 0.625f);
    te::backend::broadcast_from_math(0);

#if TEST_OPERATION == 1      // arithmetic of tiles
    CHECK(x + y);            // 1
    CHECK(x - y);            // 2
    CHECK(x * y);            // 3
    CHECK(x / y);            // 4
#elif TEST_OPERATION == 2    // with a scalar
    CHECK(x + 3.0f);    // 1
    CHECK(x - 3.0f);    // 2
    CHECK(3.0f - x);    // 3
    CHECK(x * 0.7f);    // 4
#elif TEST_OPERATION == 3
    CHECK(x / 0.7f);              // 1
    CHECK(3.0f / x);              // 2
    CHECK((x + y) * 0.5f - x);    // 3
    CHECK(-x);                    // 4
#elif TEST_OPERATION == 4    // comparisons of tiles
    CHECK(x < y);     // 1
    CHECK(x <= y);    // 2
    CHECK(x > y);     // 3
    CHECK(x >= y);    // 4
#elif TEST_OPERATION == 5
    check([](tile const& x, tile const& y) { return x == y; },
        [](float x, float y) { return !(x < y) && !(y < x); });    // 1
    check([](tile const& x, tile const& y) { return x != y; },
        [](float x, float y) { return x < y || y < x; });    // 2
    check([](tile const& x, tile const&) { return x == x; },
        [](float, float) { return true; });    // 3
    check([](tile const& x, tile const&) { return x != x; },
        [](float, float) { return false; });    // 4
#elif TEST_OPERATION == 6    // comparisons with a scalar
    CHECK(x < 0.25f);     // 1
    CHECK(0.25f < x);     // 2
    CHECK(x >= 0.25f);    // 3
    CHECK(0.25f >= x);    // 4
#elif TEST_OPERATION == 7 || TEST_OPERATION == 11    // masks
#if TEST_OPERATION == 7
    check([](tile const& x, tile const& y) { return !(x < y); },
        [](float x, float y) { return !(x < y); });    // 1
#endif
    {
        // (x < y) op (x < 0): the tiles of data are gone before the check
        float const zero = 0.0f;
        auto const masks = [zero](auto combine, auto scalar) {
            float expected[num_lanes];
#pragma GCC unroll 1
            for (std::size_t n = 0; n != num_lanes; ++n)
            {
                float const u = a[lanes[n]], v = b[lanes[n]];
                expected[n] = scalar(u < v, u < zero) ? 1.0f : 0.0f;
            }
            tile x(a, te::vector_aligned_tag{});
            auto const m = [&] {
                tile const y(b, te::vector_aligned_tag{});
                return x < y;
            }();
            auto const k = x < zero;
            auto const r = combine(m, k);
            check_lanes(r.native(), expected);
        };
#if TEST_OPERATION == 7
        masks([](auto const& m, auto const& k) { return m && k; },
            [](bool m, bool k) { return m && k; });    // 2
#endif
#if TEST_OPERATION == 11
        masks([](auto const& m, auto const& k) { return m || k; },
            [](bool m, bool k) { return m || k; });    // 1
        masks([](auto const& m, auto const& k) { return m ^ k; },
            [](bool m, bool k) { return m != k; });    // 2
#endif
    }
#elif TEST_OPERATION == 8     // three tiles, one value
    check([](tile const& x, tile const& y) { return te::choose(x < y, x, y); },
        [](float x, float y) { return x < y ? x : y; });    // 1
    check([](tile const& x, tile const& y) { return te::fma(x, y, x); },
        [](float x, float y) { return x * y + x; });    // 2
    check([](tile const&, tile const&) { return tile(2.5f); },
        [](float, float) { return 2.5f; });    // 3
#elif TEST_OPERATION == 9     // min, max, abs, sqrt
    check([](tile const& x, tile const& y) { return (te::min) (x, y); },
        [](float x, float y) { return x < y ? x : y; });    // 1
    check([](tile const& x, tile const& y) { return (te::max) (x, y); },
        [](float x, float y) { return x < y ? y : x; });    // 2
    check([](tile const& x, tile const&) { return te::abs(x); },
        [](float x, float) { return magnitude(x); });    // 3
    check([](tile const& x, tile const&) { return te::sqrt(x * x); },
        [](float x, float) { return magnitude(x); });    // 4
#elif TEST_OPERATION == 10    // reductions
    {
        float sum = 0.0f, size = 0.0f, lo = a[0], hi = a[0];
        int count = 0, first = -1, last = -1;
        for (int i = 0; i != 1024; ++i)
        {
            sum += a[i];
            size += magnitude(a[i]);
            lo = a[i] < lo ? a[i] : lo;
            hi = hi < a[i] ? a[i] : hi;
            if (a[i] < b[i])
            {
                ++count;
                first = first < 0 ? i : first;
                last = i;
            }
        }
        {
            tile const x(a, te::vector_aligned_tag{});
            float const s = te::reduce(x);
            float const d = magnitude(s - sum);
            record(d <= 1e-6f * size && d + 1.0f > 1e-6f * size);    // 1
            check_value(te::hmin(x), lo);                            // 2
            check_value(te::hmax(x), hi);                            // 3
            check_value(x[1023], a[1023]);    // x is unchanged          4
        }
        tile const x(a, te::vector_aligned_tag{});
        tile const y(b, te::vector_aligned_tag{});
        auto const m = x < y;
        record(te::popcount(m) == count);            // 5
        record(te::any_of(m) == (count != 0));       // 6
        record(te::all_of(m) == (count == 1024));    // 7
        record(te::find_first_set(m) == first);      // 8
        record(te::find_last_set(m) == last);        // 9
    }
#elif TEST_OPERATION == 12    // the mask takes the tile of a temporary
    CHECK(x * 2.0f < y);            // 1
    CHECK(x < y * 2.0f);            // 2
    CHECK(x * 2.0f >= y * 3.0f);    // 3
    CHECK(x * 2.0f > 0.25f);        // 4
#elif TEST_OPERATION == 13
    CHECK(x * 2.0f <= y);    // 1
    CHECK(x > y * 2.0f);     // 2
#elif TEST_OPERATION == 14
    check([](tile const& x, tile const& y) { return !(x * 2.0f == y); },
        [](float x, float y) { return x * 2.0f < y || y < x * 2.0f; });    // 1
    check([](tile const& x, tile const&) { return x * 2.0f != x + x; },
        [](float, float) { return false; });    // 2
#endif
    if (TEST_CONTROL)
        record(false);

    float const factor = 0.5f + static_cast<float>(failed);
    auto const op = [factor](auto const& v) { return (v + v) * factor; };
    for (std::uint32_t t = 0; t != num_tiles; ++t)
    {
        te::datapar::transform_n(reinterpret_cast<float const*>(buffer_A[t]),
            1024, reinterpret_cast<float*>(buffer_Res[t]), op);
    }
}
