//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The datapar loops of fill and copy for the Tensix cores, with the host model
// of the tile pack, against hpx::fill and hpx::copy: every length around the
// size of a tile and around the tiles of one section, and every alignment. The
// elements around the range must not change.

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/tensix_algorithms/datapar/copy.hpp>
#include <hpx/tensix_algorithms/datapar/fill.hpp>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace dp = tensix::experimental::datapar;

// a pointer into storage that is aligned for a tile, plus offset elements
float* aligned_at(std::vector<float>& storage, std::size_t offset)
{
    constexpr std::uintptr_t alignment = 16;
    auto const address = reinterpret_cast<std::uintptr_t>(storage.data());
    auto const aligned = (address + alignment - 1) / alignment * alignment;
    return reinterpret_cast<float*>(aligned) + offset;
}

void test_fill(std::size_t n, std::size_t offset)
{
    // one element before the range and some after it
    std::vector<float> storage(n + 16, -1.0f), expected_storage(n + 16, -1.0f);
    float* const first = aligned_at(storage, offset + 4);
    float* const expected = aligned_at(expected_storage, offset + 4);

    hpx::fill(hpx::execution::seq, expected, expected + n, 2.5f);
    HPX_TEST(dp::fill_n(first, n, 2.5f) == first + n);
    HPX_TEST(hpx::equal(hpx::execution::seq, first - 1, first + n + 1,
        expected - 1, expected + n + 1));

    HPX_TEST(dp::fill(first, first + n, 3.5f) == first + n);
    hpx::fill(hpx::execution::seq, expected, expected + n, 3.5f);
    HPX_TEST(hpx::equal(hpx::execution::seq, first - 1, first + n + 1,
        expected - 1, expected + n + 1));
}

void test_copy(std::size_t n, std::size_t in, std::size_t out)
{
    std::vector<float> input_storage(n + 16), storage(n + 16, -1.0f),
        expected_storage(n + 16, -1.0f);
    float* const first = aligned_at(input_storage, in + 4);
    float* const dest = aligned_at(storage, out + 4);
    float* const expected = aligned_at(expected_storage, out + 4);
    std::iota(first, first + n, 0.5f);

    hpx::copy(hpx::execution::seq, first, first + n, expected);
    auto const r = dp::copy_n(first, n, dest);
    HPX_TEST(r.in == first + n);
    HPX_TEST(r.out == dest + n);
    HPX_TEST(hpx::equal(hpx::execution::seq, dest - 1, dest + n + 1,
        expected - 1, expected + n + 1));

    std::iota(first, first + n, 1.5f);
    hpx::copy(hpx::execution::seq, first, first + n, expected);
    HPX_TEST(dp::copy(first, first + n, dest).out == dest + n);
    HPX_TEST(hpx::equal(hpx::execution::seq, dest - 1, dest + n + 1,
        expected - 1, expected + n + 1));
}

int hpx_main()
{
    for (std::size_t const n : {0, 1, 3, 4, 1023, 1024, 1025, 2047, 2048, 5000,
             8191, 8192, 9216, 9220, 65543})
    {
        for (std::size_t const offset : {0, 1, 2, 3, 4})
        {
            test_fill(n, offset);
            for (std::size_t const out : {0, 1, 3, 4})
            {
                test_copy(n, offset, out);
            }
        }
    }

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv), 0);
    return hpx::util::report_errors();
}
