//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// HPX's vectorized algorithms with tensix_executor: hpx::transform (one and
// two inputs) with par_simd runs each chunk as a datapar loop on the core that has its
// elements, against std::transform on the CPU. The values are small whole
// numbers, so every result is exact.
//
//   without options    threads stand in for the cores and run the kernels with
//                      the host model of the tile pack

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/tensix_algorithms.hpp>
#include <hpx/modules/testing.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if defined(HPX_TENSIX_HAVE_DATAPAR_BACKEND)
#include <hpx/tensix_algorithms/datapar_algorithms.hpp>

#include "datapar_algorithms.hpp"

namespace ht = hpx::tensix::experimental;

template <typename T>
using vector = hpx::compute::vector<T, ht::block_allocator<T>>;

static_assert(std::is_same_v<
    hpx::parallel::traits::executor_datapar_backend_t<ht::tensix_executor>,
    ht::tile_backend>);

std::unique_ptr<ht::tensix_core> make_core()
{
    using handler = ht::call_program<
        app::datapar::transform_chunk<float, float, app::scale_shift>,
        app::datapar::transform2_chunk<float, float, float, app::multiply_add>>;
    return std::make_unique<ht::tensix_core>(
        std::make_unique<ht::simulated_memory<handler>>(handler()));
}

// where the results differ first, if they do
bool same(std::vector<float> const& result, std::vector<float> const& expected,
    std::size_t const cores, char const* what)
{
    auto const [r, e] =
        std::mismatch(result.begin(), result.end(), expected.begin());
    if (r == result.end())
        return true;
    std::cout << what << ", " << result.size() << " elements on " << cores
              << " cores: element " << (r - result.begin()) << " is " << *r
              << " instead of " << *e << std::endl;
    return false;
}

std::vector<float> values(std::size_t const n, std::mt19937& random)
{
    std::uniform_int_distribution<int> d(-500, 500);
    std::vector<float> v(n);
    std::generate(
        v.begin(), v.end(), [&] { return static_cast<float>(d(random)); });
    return v;
}

void test_transform(std::size_t const cores, std::mt19937& random)
{
    using hpx::execution::experimental::num_cores;
    auto const policy = hpx::execution::par_simd
                            .on(ht::tensix_executor(ht::get_local_targets()))
                            .with(num_cores(cores));
    ht::block_allocator<float> const alloc(policy);
    HPX_TEST_EQ(alloc.target().size(), cores);

    for (std::size_t const n :
        {std::size_t(1), std::size_t(31), std::size_t(1024), std::size_t(1025),
            std::size_t(4 * 1024 + 7), std::size_t(9 * 1024 + 5)})
    {
        std::vector<float> const x = values(n, random);
        vector<float> in(n, alloc);
        vector<float> out(n, alloc);
        hpx::copy(x.begin(), x.end(), in.begin());

        app::scale_shift const f{static_cast<float>(1 + random() % 4) * 0.5f,
            static_cast<float>(random() % 9) + 1.0f};
        auto const last =
            hpx::transform(policy, in.begin(), in.end(), out.begin(), f);
        HPX_TEST(last == out.end());

        std::vector<float> expected(n);
        std::transform(x.begin(), x.end(), expected.begin(), f);
        std::vector<float> result(n);
        hpx::copy(out.begin(), out.end(), result.begin());
        HPX_TEST(same(result, expected, cores, "transform"));

        // two inputs, the output over the first one
        std::vector<float> const y = values(n, random);
        vector<float> in2(n, alloc);
        hpx::copy(y.begin(), y.end(), in2.begin());
        app::multiply_add const g{static_cast<float>(random() % 9)};
        auto const last2 = hpx::transform(
            policy, out.begin(), out.end(), in2.begin(), out.begin(), g);
        HPX_TEST(last2 == out.end());

        std::transform(
            expected.begin(), expected.end(), y.begin(), expected.begin(), g);
        hpx::copy(out.begin(), out.end(), result.begin());
        HPX_TEST(same(result, expected, cores, "binary transform"));
    }
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    std::mt19937 random(vm["seed"].as<unsigned>());
    {
        std::vector<std::unique_ptr<ht::tensix_core>> cores;
        for (unsigned i = 0; i != vm["cores"].as<unsigned>(); ++i)
        {
            cores.push_back(make_core());
            test_transform(cores.size(), random);
        }
    }
    return hpx::local::finalize();
}
#else
int hpx_main(hpx::program_options::variables_map&)
{
    // HPX without backends that executors can name
    return hpx::local::finalize();
}
#endif

int main(int argc, char* argv[])
{
    using namespace hpx::program_options;
    options_description desc;
    // clang-format off
    desc.add_options()
        ("cores", value<unsigned>()->default_value(3), "use this many cores")
        ("seed", value<unsigned>()->default_value(4711), "");
    // clang-format on
    hpx::local::init_params params;
    params.desc_cmdline = desc;
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv, params), 0);
    return hpx::util::report_errors();
}
