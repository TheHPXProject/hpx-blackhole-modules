//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The datapar loops of min_element, max_element and minmax_element for the
// Tensix cores, with the host model of the tile pack, against HPX's
// algorithms: every length around the size of a tile and every alignment, with
// many equal elements (the first or the last one counts), and with one smallest
// and one largest element at every kind of place

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/tensix_algorithms/datapar/minmax.hpp>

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

// whole numbers from -50 to 49
void fill(float* first, std::size_t n)
{
    std::uint32_t state = 12345;
    hpx::generate(hpx::execution::seq, first, first + n, [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) % 100) - 50.0f;
    });
}

// by the square: neither std::less nor std::greater, and x and -x are equal
struct smaller_square
{
    template <typename V>
    auto operator()(V const& a, V const& b) const
    {
        return a * a < b * b;
    }
};

template <typename Comp, typename ValueComp>
void test_comparison(
    float const* first, std::size_t n, Comp comp, ValueComp value_comp)
{
    float const* const last = first + n;
    auto const smallest =
        hpx::min_element(hpx::execution::seq, first, last, value_comp);
    auto const largest =
        hpx::max_element(hpx::execution::seq, first, last, value_comp);
    auto const both =
        hpx::minmax_element(hpx::execution::seq, first, last, value_comp);

    HPX_TEST(dp::min_element_n(first, n, comp) == smallest);
    HPX_TEST(dp::min_element(first, last, comp) == smallest);
    HPX_TEST(dp::max_element_n(first, n, comp) == largest);
    HPX_TEST(dp::max_element(first, last, comp) == largest);
    HPX_TEST(dp::minmax_element_n(first, n, comp).min == both.min);
    HPX_TEST(dp::minmax_element(first, last, comp).max == both.max);
}

void test_all(float const* first, std::size_t n)
{
    test_comparison(first, n, std::less<>(), std::less<>());
    test_comparison(first, n, std::greater<>(), std::greater<>());
    test_comparison(first, n, std::less<float>(), std::less<>());
    test_comparison(first, n, smaller_square(), smaller_square());
    HPX_TEST(dp::min_element_n(first, n) ==
        hpx::min_element(hpx::execution::seq, first, first + n));
}

void test_minmax(std::size_t n, std::size_t offset)
{
    std::vector<float> storage(n + 8);
    float* const first = aligned_at(storage, offset);
    fill(first, n);
    test_all(first, n);

    for (std::size_t const at :
        {std::size_t(0), std::size_t(3), std::size_t(1026), n / 2, n - 1})
    {
        if (at >= n)
            continue;
        float const old = first[at];
        for (float const value : {-75.0f, 75.0f})
        {
            first[at] = value;
            test_all(first, n);
        }
        first[at] = old;
    }
}

int hpx_main()
{
    for (std::size_t const n :
        {0, 1, 3, 4, 1023, 1024, 1025, 1028, 2047, 2048, 5000, 65543})
    {
        for (std::size_t const offset : {0, 1, 2, 3, 4})
        {
            test_minmax(n, offset);
        }
    }

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv), 0);
    return hpx::util::report_errors();
}
