//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The datapar loop of for_each for the Tensix cores, with the host model of
// the tile pack, against hpx::for_each: every length around the size of a
// tile, and every alignment of the first element

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/tensix_algorithms/datapar/for_each.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace dp = tensix::experimental::datapar;

// for a float and for a pack alike
struct scale_and_shift
{
    template <typename V>
    void operator()(V& v) const
    {
        v = v * 3.0f - 2.0f;
    }
};

// a pointer into storage that is aligned for a tile, plus offset elements
float* aligned_at(std::vector<float>& storage, std::size_t offset)
{
    constexpr std::uintptr_t alignment = 16;
    auto const address = reinterpret_cast<std::uintptr_t>(storage.data());
    auto const aligned = (address + alignment - 1) / alignment * alignment;
    return reinterpret_cast<float*>(aligned) + offset;
}

void test_for_each_n(std::size_t n, std::size_t offset)
{
    std::vector<float> storage(n + 8), expected_storage(n + 8);
    float* const first = aligned_at(storage, offset);
    float* const expected = aligned_at(expected_storage, offset);
    std::iota(first, first + n, -100.5f);
    std::copy(first, first + n, expected);

    hpx::for_each(
        hpx::execution::seq, expected, expected + n, scale_and_shift{});
    float* const last = dp::for_each_n(first, n, scale_and_shift{});

    HPX_TEST(last == first + n);
    HPX_TEST(std::equal(first, first + n, expected));
}

void test_for_each()
{
    std::vector<float> storage(2048 + 8);
    float* const first = aligned_at(storage, 1);
    std::fill(first, first + 2048, 1.0f);

    float* const last =
        dp::for_each(first, first + 2048, [](auto& v) { v = v + v; });

    HPX_TEST(last == first + 2048);
    HPX_TEST(
        std::all_of(first, first + 2048, [](float x) { return x == 2.0f; }));
}

int hpx_main()
{
    for (std::size_t const n :
        {0, 1, 3, 4, 1023, 1024, 1025, 2047, 2048, 5000, 65543})
    {
        for (std::size_t const offset : {0, 1, 2, 3, 4})
        {
            test_for_each_n(n, offset);
        }
    }
    test_for_each();

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv), 0);
    return hpx::util::report_errors();
}
