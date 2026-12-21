//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The datapar loops of transform for the Tensix cores, with one and with two
// inputs, with the host model of the tile pack, against hpx::transform: every
// length around the size of a tile, and the ranges aligned alike and
// differently

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/tensix_algorithms/datapar/transform.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace dp = tensix::experimental::datapar;

constexpr std::size_t lengths[] = {
    0, 1, 3, 4, 1023, 1024, 1025, 2047, 2048, 5000, 65543};
constexpr std::size_t offsets[] = {0, 1, 3, 4};

// for floats and for packs alike
struct scale_and_shift
{
    template <typename V>
    V operator()(V const& v) const
    {
        return v * 3.0f - 2.0f;
    }
};

struct mix
{
    template <typename V>
    V operator()(V const& a, V const& b) const
    {
        return a * 2.0f + b;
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

void test_transform_n(std::size_t n, std::size_t in, std::size_t out)
{
    std::vector<float> input_storage(n + 8), storage(n + 8),
        expected_storage(n + 8);
    float* const first = aligned_at(input_storage, in);
    float* const dest = aligned_at(storage, out);
    float* const expected = aligned_at(expected_storage, out);
    std::iota(first, first + n, -100.5f);

    hpx::transform(
        hpx::execution::seq, first, first + n, expected, scale_and_shift{});
    auto const r = dp::transform_n(first, n, dest, scale_and_shift{});

    HPX_TEST(r.in == first + n);
    HPX_TEST(r.out == dest + n);
    HPX_TEST(std::equal(dest, dest + n, expected));
}

void test_transform_n2(
    std::size_t n, std::size_t in1, std::size_t in2, std::size_t out)
{
    std::vector<float> input1_storage(n + 8), input2_storage(n + 8),
        storage(n + 8), expected_storage(n + 8);
    float* const first1 = aligned_at(input1_storage, in1);
    float* const first2 = aligned_at(input2_storage, in2);
    float* const dest = aligned_at(storage, out);
    float* const expected = aligned_at(expected_storage, out);
    std::iota(first1, first1 + n, -100.5f);
    std::iota(first2, first2 + n, 7.25f);

    hpx::transform(
        hpx::execution::seq, first1, first1 + n, first2, expected, mix{});
    auto const r = dp::transform_n(first1, n, first2, dest, mix{});

    HPX_TEST(r.in1 == first1 + n);
    HPX_TEST(r.in2 == first2 + n);
    HPX_TEST(r.out == dest + n);
    HPX_TEST(std::equal(dest, dest + n, expected));
}

// in place, and the forms that take an end
void test_transform()
{
    std::vector<float> storage(2048 + 8);
    float* const first = aligned_at(storage, 1);
    std::fill(first, first + 2048, 1.0f);

    auto const r = dp::transform(
        first, first + 2048, first, [](auto const& v) { return v + v; });
    HPX_TEST(r.in == first + 2048);
    HPX_TEST(r.out == first + 2048);
    HPX_TEST(
        std::all_of(first, first + 2048, [](float x) { return x == 2.0f; }));

    auto const r2 = dp::transform(first, first + 2048, first, first,
        [](auto const& a, auto const& b) { return a * b; });
    HPX_TEST(r2.out == first + 2048);
    HPX_TEST(
        std::all_of(first, first + 2048, [](float x) { return x == 4.0f; }));
}

int hpx_main()
{
    for (std::size_t const n : lengths)
    {
        for (std::size_t const in : {0, 1, 2, 3, 4})
        {
            for (std::size_t const out : offsets)
            {
                test_transform_n(n, in, out);
                for (std::size_t const in2 : offsets)
                {
                    test_transform_n2(n, in, in2, out);
                }
            }
        }
    }
    test_transform();

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv), 0);
    return hpx::util::report_errors();
}
