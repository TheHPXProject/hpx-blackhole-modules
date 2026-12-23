//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The datapar loops of transform_reduce for the Tensix cores, with one and with
// two inputs, with the host model of the tile pack, against
// hpx::transform_reduce: every length around the size of a tile, and the
// ranges aligned alike and differently. The values are small whole numbers, so
// that every order of the operations gives the same, exact result.

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/numeric.hpp>
#include <hpx/tensix_algorithms/datapar/transform_reduce.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace te = tensix::experimental;
namespace dp = te::datapar;

// a pointer into storage that is aligned for a tile, plus offset elements
float* aligned_at(std::vector<float>& storage, std::size_t offset)
{
    constexpr std::uintptr_t alignment = 16;
    auto const address = reinterpret_cast<std::uintptr_t>(storage.data());
    auto const aligned = (address + alignment - 1) / alignment * alignment;
    return reinterpret_cast<float*>(aligned) + offset;
}

// whole numbers from -7 to 7
void fill(float* first, std::size_t n, std::uint32_t state)
{
    hpx::generate(hpx::execution::seq, first, first + n, [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int>((state >> 8) % 15) - 7);
    });
}

// for floats and for packs alike
struct shifted_square
{
    template <typename V>
    V operator()(V const& v) const
    {
        return v * v - 3.0f;
    }
};

struct squared_difference
{
    template <typename V>
    V operator()(V const& a, V const& b) const
    {
        auto d = a - b;
        d *= d;
        return d;
    }
};

float larger(float a, float b)
{
    return a < b ? b : a;
}

void test_one_input(std::size_t n, std::size_t offset)
{
    std::vector<float> storage(n + 8);
    float* const first = aligned_at(storage, offset);
    fill(first, n, 12345);

    float const sum = hpx::transform_reduce(hpx::execution::seq, first,
        first + n, 0.5f, std::plus<>(), shifted_square());
    HPX_TEST_EQ(
        dp::transform_reduce_n(first, n, 0.5f, std::plus<>(), shifted_square()),
        sum);
    HPX_TEST_EQ(dp::transform_reduce(first, first + n, 0.5f, std::plus<float>(),
                    shifted_square()),
        sum);

    // reduced lane by lane
    auto const add = [](auto const& a, auto const& b) { return a + b; };
    HPX_TEST_EQ(
        dp::transform_reduce_n(first, n, 0.5f, add, shifted_square()), sum);

    HPX_TEST_EQ(dp::transform_reduce_n(
                    first, n, -100.0f, te::maximum(), shifted_square()),
        hpx::transform_reduce(hpx::execution::seq, first, first + n, -100.0f,
            &larger, shifted_square()));

    // a function object that returns its argument
    HPX_TEST_EQ(dp::transform_reduce_n(first, n, 0.5f, std::plus<>(),
                    [](auto const& v) { return v; }),
        hpx::reduce(hpx::execution::seq, first, first + n, 0.5f));

    // without an initial value, starting with the first element
    if (n != 0)
    {
        HPX_TEST_EQ(dp::transform_reduce_first_n<float>(
                        first, n, std::plus<>(), shifted_square()),
            hpx::transform_reduce(hpx::execution::seq, first + 1, first + n,
                shifted_square()(first[0]), std::plus<>(), shifted_square()));
        HPX_TEST_EQ(dp::transform_reduce_first_n<float>(
                        first, n, te::maximum(), shifted_square()),
            hpx::transform_reduce(hpx::execution::seq, first + 1, first + n,
                shifted_square()(first[0]), &larger, shifted_square()));
    }
}

void test_two_inputs(std::size_t n, std::size_t offset1, std::size_t offset2)
{
    std::vector<float> storage1(n + 8), storage2(n + 8);
    float* const first1 = aligned_at(storage1, offset1);
    float* const first2 = aligned_at(storage2, offset2);
    fill(first1, n, 12345);
    fill(first2, n, 54321);

    float const dot = hpx::transform_reduce(
        hpx::execution::seq, first1, first1 + n, first2, 0.5f);
    HPX_TEST_EQ(dp::transform_reduce_n(first1, n, first2, 0.5f), dot);
    HPX_TEST_EQ(dp::transform_reduce(first1, first1 + n, first2, 0.5f), dot);
    HPX_TEST_EQ(dp::transform_reduce_n(first1, n, first2, 0.5f,
                    std::plus<float>(), std::multiplies<float>()),
        dot);

    HPX_TEST_EQ(dp::transform_reduce_n(first1, n, first2, 0.5f, std::plus<>(),
                    squared_difference()),
        hpx::transform_reduce(hpx::execution::seq, first1, first1 + n, first2,
            0.5f, std::plus<>(), squared_difference()));

    HPX_TEST_EQ(dp::transform_reduce_n(
                    first1, n, first2, -100.0f, te::maximum(), std::minus<>()),
        hpx::transform_reduce(hpx::execution::seq, first1, first1 + n, first2,
            -100.0f, &larger, std::minus<>()));

    // without an initial value, starting with the first pair
    if (n != 0)
    {
        HPX_TEST_EQ(dp::transform_reduce_first_n<float>(first1, n, first2),
            hpx::transform_reduce(hpx::execution::seq, first1 + 1, first1 + n,
                first2 + 1, first1[0] * first2[0]));
    }
}

int hpx_main()
{
    for (std::size_t const n :
        {0, 1, 3, 4, 1023, 1024, 1025, 2047, 2048, 5000, 65543})
    {
        for (std::size_t const offset : {0, 1, 2, 3, 4})
        {
            test_one_input(n, offset);
            for (std::size_t const offset2 : {0, 1, 3, 4})
            {
                test_two_inputs(n, offset, offset2);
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
