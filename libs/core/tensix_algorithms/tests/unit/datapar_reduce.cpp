//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The datapar loop of reduce for the Tensix cores, with the host model of the
// tile pack, against hpx::reduce: every length around the size of a tile and
// every alignment of the first element, with std::plus<> (the pack's
// reduction of a sum) and with another operation (reduced lane by lane). The
// values are whole numbers, so that every order of the additions gives the
// same, exact sum.

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/numeric.hpp>
#include <hpx/tensix_algorithms/datapar/reduce.hpp>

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

// whole numbers from -50 to 50
void fill(float* first, std::size_t n)
{
    std::uint32_t state = 12345;
    hpx::generate(hpx::execution::seq, first, first + n, [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int>(state >> 8) % 101 - 50);
    });
}

void test_reduce_n(std::size_t n, std::size_t offset)
{
    std::vector<float> storage(n + 8);
    float* const first = aligned_at(storage, offset);
    fill(first, n);

    float const expected =
        hpx::reduce(hpx::execution::seq, first, first + n, 0.5f, std::plus<>());
    HPX_TEST_EQ(dp::reduce_n(first, n, 0.5f), expected);
    HPX_TEST_EQ(dp::reduce_n(first, n, 0.5f, std::plus<>()), expected);

    // not std::plus<>: the accumulator tile is reduced lane by lane
    auto const add = [](auto const& a, auto const& b) { return a + b; };
    HPX_TEST_EQ(dp::reduce_n(first, n, 0.5f, add), expected);

    // without an initial value, starting with the first element
    if (n != 0)
    {
        float const from_first = hpx::reduce(
            hpx::execution::seq, first + 1, first + n, first[0], std::plus<>());
        HPX_TEST_EQ(dp::reduce_first_n(first, n), from_first);
        HPX_TEST_EQ(dp::reduce_first_n(first, n, add), from_first);
        HPX_TEST_EQ(dp::reduce_first_n(first, n, te::minimum()),
            *hpx::min_element(hpx::execution::seq, first, first + n));
        HPX_TEST_EQ(dp::reduce_first_n(first, n, te::maximum()),
            *hpx::max_element(hpx::execution::seq, first, first + n));
    }
}

// op against the same operation on values
template <typename Op, typename ValueOp>
void test_operation(
    float const* first, std::size_t n, float init, Op op, ValueOp value_op)
{
    HPX_TEST_EQ(dp::reduce_n(first, n, init, op),
        hpx::reduce(hpx::execution::seq, first, first + n, init, value_op));
}

void test_operations(std::size_t n, std::size_t offset)
{
    std::vector<float> storage(n + 8);
    float* const first = aligned_at(storage, offset);
    fill(first, n);

    test_operation(first, n, 0.5f, std::plus<float>(), std::plus<float>());

    // init first the result, then not
    auto const smaller = [](float a, float b) { return b < a ? b : a; };
    auto const larger = [](float a, float b) { return a < b ? b : a; };
    for (float const init : {-100.0f, 100.0f})
    {
        test_operation(first, n, init, te::minimum(), smaller);
        test_operation(first, n, init, te::maximum(), larger);
    }

    // the largest and the smallest value at one place each
    for (std::size_t const at : {std::size_t(0), n / 2, n - 1})
    {
        if (n == 0)
            break;
        float const old = first[at];
        first[at] = -75.0f;
        test_operation(first, n, 100.0f, te::minimum(), smaller);
        first[at] = 75.0f;
        test_operation(first, n, -100.0f, te::maximum(), larger);
        first[at] = old;
    }

    // powers of two: exact in every order, and few enough not to overflow
    std::size_t i = 0;
    hpx::generate(hpx::execution::seq, first, first + n, [&i] {
        ++i;
        float const sign = i % 7 == 3 ? -1.0f : 1.0f;
        return i % 997 == 0 ? (i % 2 == 0 ? 2.0f : 0.5f) : sign;
    });
    test_operation(first, n, 3.0f, std::multiplies<>(), std::multiplies<>());
    test_operation(
        first, n, 3.0f, std::multiplies<float>(), std::multiplies<>());
}

void test_reduce()
{
    std::vector<float> storage(5000 + 8);
    float* const first = aligned_at(storage, 2);
    fill(first, 5000);

    HPX_TEST_EQ(dp::reduce(first, first + 5000, 0.0f),
        hpx::reduce(hpx::execution::seq, first, first + 5000, 0.0f));
}

int hpx_main()
{
    for (std::size_t const n :
        {0, 1, 3, 4, 1023, 1024, 1025, 2047, 2048, 5000, 65543})
    {
        for (std::size_t const offset : {0, 1, 2, 3, 4})
        {
            test_reduce_n(n, offset);
            test_operations(n, offset);
        }
    }
    test_reduce();

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv), 0);
    return hpx::util::report_errors();
}
