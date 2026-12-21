//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The datapar loops of count, find, mismatch and equal for the Tensix cores,
// with the host model of the tile pack, against HPX's algorithms: every length
// around the size of a tile, the ranges aligned alike and differently, and the
// element that is searched at every kind of place

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/tensix_algorithms/datapar/count.hpp>
#include <hpx/tensix_algorithms/datapar/find.hpp>
#include <hpx/tensix_algorithms/datapar/mismatch.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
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

// whole numbers from 0 to 9
void fill(float* first, std::size_t n)
{
    std::uint32_t state = 12345;
    hpx::generate(hpx::execution::seq, first, first + n, [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) % 10);
    });
}

// the places in a range of n elements where something is put, n for none
std::vector<std::size_t> places(std::size_t n)
{
    std::vector<std::size_t> result = {0, 1, 2, 3, 4, 5, 1023, 1024, 1025, 1026,
        1027, 1028, 2047, 2051, n / 2, n - 2, n - 1, n};
    result.erase(std::remove_if(result.begin(), result.end(),
                     [n](std::size_t at) { return at > n; }),
        result.end());
    return result;
}

void test_count(std::size_t n, std::size_t offset)
{
    std::vector<float> storage(n + 8);
    float* const first = aligned_at(storage, offset);
    fill(first, n);

    auto const large = [](auto const& v) { return v > 6.0f; };
    auto const expected = static_cast<std::size_t>(
        hpx::count_if(hpx::execution::seq, first, first + n, large));
    HPX_TEST_EQ(dp::count_if_n(first, n, large), expected);
    HPX_TEST_EQ(dp::count_if(first, first + n, large), expected);
    HPX_TEST_EQ(dp::count(first, first + n, 3.0f),
        static_cast<std::size_t>(
            hpx::count(hpx::execution::seq, first, first + n, 3.0f)));
    HPX_TEST_EQ(
        dp::count_if_n(first, n, [](auto const& v) { return v >= 0.0f; }), n);
    HPX_TEST_EQ(dp::count(first, first + n, 42.0f), std::size_t(0));
}

void test_find(std::size_t n, std::size_t offset)
{
    std::vector<float> storage(n + 8);
    float* const first = aligned_at(storage, offset);
    float const* const cfirst = first;
    float const* const clast = cfirst + n;

    for (std::size_t const at : places(n))
    {
        fill(first, n);
        if (at != n)
        {
            // twice, the first one counts
            first[at] = 42.0f;
            first[at + (n - at) / 2] = 42.0f;
        }
        auto const expected =
            hpx::find(hpx::execution::seq, cfirst, clast, 42.0f);
        HPX_TEST(expected == cfirst + at);
        HPX_TEST(dp::find(cfirst, clast, 42.0f) == expected);

        auto const pred = [](auto const& v) { return v > 10.0f; };
        HPX_TEST(dp::find_if_n(cfirst, n, pred) == expected);
        HPX_TEST(dp::find_if(cfirst, clast, pred) == expected);
    }
}

void test_mismatch(std::size_t n, std::size_t offset1, std::size_t offset2)
{
    std::vector<float> storage1(n + 8), storage2(n + 8);
    float* const first1 = aligned_at(storage1, offset1);
    float* const first2 = aligned_at(storage2, offset2);
    float const* const cfirst1 = first1;
    float const* const cfirst2 = first2;
    fill(first1, n);

    for (std::size_t const at : places(n))
    {
        hpx::copy(hpx::execution::seq, first1, first1 + n, first2);
        if (at != n)
        {
            first2[at] += 1.0f;
            first2[n - 1] += 1.0f;
        }
        auto const expected = hpx::mismatch(
            hpx::execution::seq, cfirst1, cfirst1 + n, cfirst2, cfirst2 + n);
        HPX_TEST(expected.first == cfirst1 + at);

        auto const r = dp::mismatch_n(cfirst1, n, cfirst2);
        HPX_TEST(r.in1 == expected.first);
        HPX_TEST(r.in2 == expected.second);
        HPX_TEST(
            dp::mismatch(cfirst1, cfirst1 + n, cfirst2, std::equal_to<float>())
                .in1 == expected.first);

        HPX_TEST_EQ(dp::equal_n(cfirst1, n, cfirst2), at == n);
        HPX_TEST_EQ(dp::equal(cfirst1, cfirst1 + n, cfirst2), at == n);

        // another predicate
        HPX_TEST(dp::equal(cfirst1, cfirst1 + n, cfirst2, std::less_equal<>()));
        HPX_TEST(
            dp::mismatch_n(cfirst1, n, cfirst2, std::greater_equal<>()).in1 ==
            expected.first);
    }
}

int hpx_main()
{
    for (std::size_t const n :
        {0, 1, 3, 4, 1023, 1024, 1025, 1028, 2047, 2048, 5000, 65543})
    {
        for (std::size_t const offset : {0, 1, 2, 3, 4})
        {
            test_count(n, offset);
            test_find(n, offset);
            for (std::size_t const offset2 : {0, 1, 3, 4})
            {
                test_mismatch(n, offset, offset2);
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
