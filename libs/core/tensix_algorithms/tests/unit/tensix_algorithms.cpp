//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Parallel algorithms and vectors on a Tensix core, see test_cores.hpp for
// where they run.

#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/modules/tensix_algorithms.hpp>
#include <hpx/modules/testing.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../../../async_tensix/tests/common/test_cores.hpp"
#include "../../../async_tensix/tests/common/test_kernels.hpp"

using iterator = hpx::util::counting_iterator<std::size_t>;
inline auto const policy = hpx::execution::par.on(tensix::tensix_device);

static_assert(hpx::is_execution_policy_v<decltype(policy)>);
static_assert(!hpx::is_async_execution_policy_v<decltype(policy)>);
static_assert(
    hpx::is_async_execution_policy_v<decltype(policy(hpx::execution::task))>);

template <typename T>
using allocator = tensix::block_allocator<T>;
template <typename T>
using vector = hpx::compute::vector<T, allocator<T>>;

static_assert(std::random_access_iterator<vector<float>::iterator>);
static_assert(std::random_access_iterator<vector<float>::const_iterator>);
static_assert(std::random_access_iterator<vector<particle>::iterator>);
static_assert(std::random_access_iterator<tensix::target_ptr<float>>);
static_assert(std::is_convertible_v<tensix::target_ptr<float>,
    tensix::target_ptr<float const>>);
static_assert(!std::is_convertible_v<tensix::target_ptr<float const>,
    tensix::target_ptr<float>>);

// for function objects that only read
template <typename T>
tensix::device_ptr<T const> const_data(vector<T> const& v)
{
    return v.data().device_ptr();
}

// the memory of the application
template <typename T>
std::vector<T> to_host(vector<T> const& v)
{
    std::vector<T> values(v.size());
    hpx::copy(v.begin(), v.end(), values.begin());
    return values;
}

// runs f, which has to throw this error
template <typename F>
void expect_error(hpx::error const error, char const* text, F&& f)
{
    bool caught = false;
    try
    {
        f();
    }
    catch (hpx::exception const& e)
    {
        caught = true;
        HPX_TEST_EQ(e.get_error(), error);
        HPX_TEST_NEQ(std::string(e.what()).find(text), std::string::npos);
    }
    HPX_TEST(caught);
}

///////////////////////////////////////////////////////////////////////////////
void test_for_each_index()
{
    constexpr std::uint32_t n = 1000;
    vector<std::uint32_t> v(n);

    auto const last = hpx::for_each_n(
        policy, iterator(0), v.size(), set_index{v.data().device_ptr(), 5u});
    HPX_TEST(last == iterator(n));

    // only a part, and with the size of a task
    hpx::for_each(policy, iterator(10), iterator(20),
        hpx::nano_task(set_index{v.data().device_ptr(), 1000u}));

    // nothing
    hpx::for_each_n(
        policy, iterator(3), 0, set_index{v.data().device_ptr(), 7777u});

    std::vector<std::uint32_t> const result = to_host(v);
    for (std::uint32_t i = 0; i != n; ++i)
        HPX_TEST_EQ(result[i], i + (i >= 10 && i < 20 ? 1000u : 5u));
}

// the same algorithms as senders, on a tensix_scheduler
void test_scheduler(tensix::tensix_executor const& cores)
{
    namespace ex = hpx::execution::experimental;
    namespace tt = hpx::this_thread::experimental;

    ex::explicit_scheduler_executor const exec{tensix::tensix_scheduler(cores)};
    auto const task = hpx::execution::par(hpx::execution::task).on(exec);

    constexpr std::size_t n = 1000;
    vector<std::uint32_t> v(
        n, 1u, allocator<std::uint32_t>(hpx::execution::par.on(cores)));

    auto s = hpx::for_each(task, v.begin(), v.end(), multiply_element{3});
    static_assert(ex::is_sender_v<decltype(s)>);
    HPX_TEST(hpx::get<0>(*tt::sync_wait(std::move(s))) == v.end());

    // in a chain: the next algorithm starts when the first one has ended
    auto chain = hpx::for_each_n(task, v.begin(), n, increment_element{}) |
        ex::let_value([&](auto const&) {
            return hpx::for_each_n(task, v.begin(), n, multiply_element{2});
        });
    hpx::future<vector<std::uint32_t>::iterator> f =
        ex::make_future(std::move(chain));
    HPX_TEST(f.get() == v.end());

    // with the arguments from another sender
    auto last =
        tt::sync_wait(ex::just(v.begin(), v.size(), increment_element{}) |
            hpx::for_each_n(task));
    HPX_TEST(hpx::get<0>(*last) == v.end());

    // nothing to do
    tt::sync_wait(
        hpx::for_each(task, v.begin(), v.begin(), increment_element{}));

    std::vector<std::uint32_t> const result = to_host(v);
    HPX_TEST(std::ranges::all_of(
        result, [](std::uint32_t const x) { return x == 9u; }));
}

void test_for_each_element()
{
    vector<std::uint32_t> v(100, 1u);

    auto const last = hpx::for_each(
        policy, v.begin(), v.end(), hpx::nano_task(multiply_element{3}));
    HPX_TEST(last == v.end());
    HPX_TEST(hpx::for_each_n(policy, v.begin() + 10, 5, increment_element{}) ==
        v.begin() + 15);
    hpx::for_each(policy, v.data() + 20, v.data() + 22, increment_element{});
    hpx::for_each(
        policy(hpx::execution::task), v.begin(), v.end(), multiply_element{2})
        .get();
    hpx::for_each(policy, v.begin(), v.begin(), increment_element{});

    std::vector<std::uint32_t> const result = to_host(v);
    for (std::size_t i = 0; i != result.size(); ++i)
    {
        bool const incremented = (i >= 10 && i < 15) || i == 20 || i == 21;
        HPX_TEST_EQ(result[i], incremented ? 8u : 6u);
    }

    vector<particle> particles(10, particle{{1.0f, 2.0f}, 4.0f});
    hpx::for_each(
        policy, particles.begin(), particles.end(), move_particle{0.5f});
    particle const p = particles[9];
    HPX_TEST_EQ(p.position[0], 3.0f);
    HPX_TEST_EQ(p.position[1], 1.5f);
    HPX_TEST_EQ(p.mass, 4.0f);
}

void test_task()
{
    std::vector<float> a(100);
    for (std::size_t i = 0; i != a.size(); ++i)
        a[i] = static_cast<float>(i);

    vector<float> const from(a.begin(), a.end());
    vector<float> middle(a.size());
    vector<float> to(a.size());

    // commands run in the order in which they are sent
    auto const task = policy(hpx::execution::task);
    auto f1 = hpx::for_each_n(task, iterator(0), a.size(),
        add_scaled{const_data(from), const_data(from),
            middle.data().device_ptr(), {1.0f, 0.0f, 0.0f, 2.0f}});
    auto f2 = hpx::for_each_n(task, iterator(0), a.size(),
        add_scaled{const_data(middle), const_data(from), to.data().device_ptr(),
            {0.5f, 0.0f, 0.0f, 1.0f}});
    HPX_TEST(f1.get() == iterator(a.size()));
    f2.get();

    std::vector<float> const result = to_host(to);
    for (std::size_t i = 0; i != a.size(); ++i)
        HPX_TEST_EQ(result[i], 2.5f * a[i]);
}

template <typename Pointer>
struct unknown_function
{
    Pointer data;

    void operator()(std::uint32_t) const {}
};

void test_executor()
{
    tensix::tensix_executor exec(tensix::get_local_targets().front());
    vector<std::uint32_t> v(10);
    auto const data = v.data().device_ptr();
    hpx::for_each_n(policy.on(exec), iterator(0), 10, set_index{data, 1u});
    hpx::for_each_n(policy(hpx::execution::task).on(exec), iterator(5), 5,
        set_index{data, 2u})
        .get();

    std::vector<std::uint32_t> const result = to_host(v);
    for (std::uint32_t i = 0; i != 10; ++i)
        HPX_TEST_EQ(result[i], i + (i < 5 ? 1 : 2));

    expect_error(hpx::error::kernel_error, "know", [&] {
        hpx::for_each_n(policy, iterator(0), 10, unknown_function{data});
    });
    expect_error(hpx::error::bad_parameter, "31 bits", [&] {
        hpx::for_each_n(
            policy, iterator(0x7fffffff), 1, unknown_function{data});
    });
}

///////////////////////////////////////////////////////////////////////////////
void test_vector()
{
    // the constructors
    vector<std::uint32_t> zeros(5);
    HPX_TEST(to_host(zeros) == std::vector<std::uint32_t>(5, 0u));
    vector<std::uint32_t> v(5, 7u);
    HPX_TEST(to_host(v) == std::vector<std::uint32_t>(5, 7u));
    vector<std::uint32_t> const copied(v);
    HPX_TEST_NEQ(
        copied.data().device_ptr().address(), v.data().device_ptr().address());
    vector<std::uint32_t> const list({1u, 2u, 3u}, allocator<std::uint32_t>());
    HPX_TEST(to_host(list) == (std::vector<std::uint32_t>{1u, 2u, 3u}));

    // single elements
    v[2] = 5u;
    v[3] = v[2];
    v.front() = list[1];
    *(v.end() - 1) = 9u;
    HPX_TEST(to_host(v) == (std::vector<std::uint32_t>{2u, 7u, 5u, 5u, 9u}));
    HPX_TEST(to_host(copied) == std::vector<std::uint32_t>(5, 7u));
    HPX_TEST_EQ(std::as_const(v)[4], 9u);

    zeros = copied;
    HPX_TEST(to_host(zeros) == to_host(copied));
    zeros.assign(3, 4u);
    HPX_TEST(to_host(zeros) == std::vector<std::uint32_t>(3, 4u));

    // elements of several words, also more than fit in a command
    vector<particle> const particles(9, particle{{1.0f, 2.0f}, 3.0f});
    for (particle const& p : to_host(particles))
    {
        HPX_TEST_EQ(p.position[0], 1.0f);
        HPX_TEST_EQ(p.position[1], 2.0f);
        HPX_TEST_EQ(p.mass, 3.0f);
    }
    using words = std::array<std::uint32_t, tensix::max_fill_words + 1>;
    words const many{{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}};
    vector<words> const large(3, many);
    HPX_TEST(to_host(large) == std::vector<words>(3, many));

    vector<std::uint32_t> none(0);
    HPX_TEST(none.empty());
    HPX_TEST(none.begin() == none.end());
}

void test_memory()
{
    // all of the memory, several times
    constexpr std::size_t size = (tensix::l1_size - tensix::data_address) / 16;
    for (int i = 0; i != 3; ++i)
    {
        std::vector<vector<float>> parts;
        for (int k = 0; k != 4; ++k)
            parts.emplace_back(size);

        expect_error(hpx::error::out_of_memory, "full",
            [] { vector<float> const one_more(1); });

        // the gap can be used again
        auto const address = parts[1].data().device_ptr();
        parts[1] = vector<float>();
        HPX_TEST(parts[1].empty());
        vector<float> other(size);
        HPX_TEST(other.data().device_ptr() == address);
        parts[2] = std::move(other);
        HPX_TEST(parts[2].data().device_ptr() == address);
        HPX_TEST(other.empty());
    }
}

// Algorithms that run on several cores at once
void test_num_cores(std::size_t const cores)
{
    using hpx::execution::experimental::num_cores;

    for (std::size_t wanted = 1; wanted <= cores + 1; ++wanted)
    {
        auto const some = policy.with(num_cores(wanted));
        std::size_t const used = (std::min) (wanted, cores);
        HPX_TEST_EQ(hpx::execution::experimental::processing_units_count(
                        some.parameters(), some.executor()),
            used);
        allocator<std::uint32_t> const alloc(some);
        HPX_TEST_EQ(alloc.target().size(), used);
        auto const same =
            policy.on(tensix::tensix_executor(tensix::get_local_targets()))
                .with(num_cores(wanted));
        HPX_TEST(alloc == allocator<std::uint32_t>(same));

        // also fewer elements than cores, and blocks of different sizes
        for (std::uint32_t const n : {1u, 2u, 3u, 4u, 5u, 7u, 100u, 1001u})
        {
            vector<std::uint32_t> from(n, allocator<std::uint32_t>(some, 1));
            vector<std::uint32_t> to(n, alloc);
            HPX_TEST_EQ(from.size(), std::size_t(n));

            auto const last = hpx::for_each_n(
                some, iterator(0), n, set_index{from.data().device_ptr(), 4u});
            HPX_TEST(last == iterator(n));
            HPX_TEST(hpx::for_each(some, from.begin(), from.end(),
                         increment_element{}) == from.end());
            update_halo(from);
            hpx::for_each_n(same(hpx::execution::task), iterator(0), n,
                add_neighbors{const_data(from), to.data().device_ptr(), n})
                .get();

            std::vector<std::uint32_t> const result = to_host(to);
            for (std::uint32_t i = 0; i != n; ++i)
            {
                std::uint32_t const expected = 10 * (i + 5) +
                    (i == 0 ? 0 : i + 4) + (i == n - 1 ? 0 : i + 6);
                HPX_TEST_EQ(result[i], expected);
                HPX_TEST_EQ(to[i], expected);
            }
        }

        // copies, also of parts, that aren't divided like the blocks
        std::vector<std::uint32_t> values(60);
        for (std::size_t i = 0; i != values.size(); ++i)
            values[i] = static_cast<std::uint32_t>(i * i);
        vector<std::uint32_t> const squares(
            values.begin(), values.end(), allocator<std::uint32_t>(some, 2));
        HPX_TEST(to_host(squares) == values);

        vector<std::uint32_t> parts(60, 1u, alloc);
        std::list<int> const numbers = {-1, -2, -3};
        hpx::copy(squares.begin() + 3, squares.end() - 3, parts.begin() + 5);
        hpx::copy(numbers.begin(), numbers.end(), parts.begin() + 24);
        hpx::copy_n(values.begin(), 2, parts.begin());
        std::vector<std::uint32_t> expected(60, 1u);
        std::copy(values.begin() + 3, values.end() - 3, expected.begin() + 5);
        std::copy(numbers.begin(), numbers.end(), expected.begin() + 24);
        std::copy_n(values.begin(), 2, expected.begin());
        HPX_TEST(to_host(parts) == expected);

        std::vector<std::uint32_t> result(60);
        hpx::copy(
            hpx::execution::par, parts.begin(), parts.end(), result.begin());
        HPX_TEST(result == expected);
        std::list<std::uint32_t> some_of_them(8);
        hpx::copy(parts.begin() + 22, parts.begin() + 30, some_of_them.begin());
        HPX_TEST(std::equal(some_of_them.begin(), some_of_them.end(),
            expected.begin() + 22, expected.begin() + 30));

        if (used == 1)
            continue;

        // the chunks of a part wouldn't be the blocks of the vector
        // (at least two elements on each core, and fewer on the last one)
        std::size_t const size = 4 * used - 2;
        vector<std::uint32_t> v(size, alloc);
        auto const data = v.data().device_ptr();
        expect_error(hpx::error::bad_parameter, "index 0", [&] {
            hpx::for_each_n(some, iterator(1), size - 1, set_index{data, 0u});
        });
        expect_error(hpx::error::bad_parameter, "index 0", [&] {
            hpx::for_each(some, v.begin() + 1, v.end(), increment_element{});
        });
        expect_error(hpx::error::bad_parameter, "index 0", [&] {
            hpx::for_each(some(hpx::execution::task), v.begin(),
                v.begin() + size / 2, increment_element{})
                .get();
        });

        // an algorithm on one core only reaches the elements there
        auto const first = policy.with(num_cores(1));
        hpx::for_each(first, v.begin(), v.begin() + 2, increment_element{});
        HPX_TEST_EQ(v[1], 1u);
        expect_error(hpx::error::bad_parameter, "index 0", [&] {
            hpx::for_each(first, v.begin(), v.end(), increment_element{});
        });
        expect_error(hpx::error::bad_parameter, "other Tensix cores", [&] {
            hpx::for_each(first, v.end() - 1, v.end(), increment_element{});
        });
        hpx::for_each(policy.on(tensix::tensix_executor(alloc.target().back())),
            v.end() - 1, v.end(), increment_element{});
        HPX_TEST_EQ(v[size - 1], 1u);
        HPX_TEST_EQ(v[size - 2], 0u);

        // the halo doesn't fit
        expect_error(hpx::error::bad_parameter, "neighbor", [&] {
            vector<std::uint32_t> const w(
                2 * used - 1, allocator<std::uint32_t>(some, 2));
        });

        // an error on all cores
        expect_error(hpx::error::kernel_error, "know", [&] {
            hpx::for_each_n(some, iterator(0), size, unknown_function{data});
        });
    }
}

// Cores copy words to each other, see halo_copies
void test_copy_to_core()
{
    auto const targets = tensix::get_local_targets();
    if (targets.size() == 1)
        return;

    tensix::tensix_core& first = targets.front().native_handle().get_device();
    tensix::tensix_core& last = targets.back().native_handle().get_device();
    HPX_TEST(first.can_reach(last));
    HPX_TEST_NEQ(first.position(), last.position());

    // before the other memory, whose blocks are smaller than what is used
    vector<std::uint32_t> const copies(
        targets.size() * sizeof(tensix::halo_copies) / 4);
    std::uint32_t const copies_base = copies.data().device_ptr().address();

    // all places within 16 bytes, and sizes around those of one request and of
    // the buffer, with 8 words before and after them
    constexpr std::uint32_t max = 5000;
    vector<std::uint32_t> const memory(max + 24);
    std::uint32_t const base = memory.data().device_ptr().address();
    std::vector<std::uint32_t> values(max + 24);
    for (std::uint32_t i = 0; i != values.size(); ++i)
        values[i] = 7 * i + 1;
    first.write(base, values.data(), values.size());

    tensix::tensix_executor const exec(targets.front());
    for (std::uint32_t const n : {1u, 3u, 4u, 5u, 1020u, 1021u, 4096u, max})
    {
        for (std::uint32_t from = 0; from != 4; ++from)
        {
            for (std::uint32_t to = 8; to != 12; ++to)
            {
                std::vector<std::uint32_t> expected(n + 20, 3u);
                last.write(base, expected.data(), expected.size());

                // count, position, to, from, bytes
                std::uint32_t const words[] = {
                    1, last.position(), base + 4 * to, base + 4 * from, 4 * n};
                first.write(copies_base, words, std::size(words));
                hpx::sync(exec, tensix::update_halo_operation, copies_base);

                std::vector<std::uint32_t> result(n + 20);
                last.read(base, result.data(), result.size());
                std::copy_n(values.begin() + from, n, expected.begin() + to);
                HPX_TEST(result == expected);
            }
        }
    }
}

// Halos of several elements, and of elements with several words
void test_halo()
{
    auto const targets = tensix::get_local_targets();
    for (std::size_t const halo : {1, 2, 5, 1500})
    {
        std::size_t const size = halo + 7;    // of a block
        std::size_t const n = size * targets.size() - 1;

        std::vector<particle> values(n);
        for (std::size_t i = 0; i != n; ++i)
        {
            auto const x = static_cast<float>(i);
            values[i] = particle{{x, -x}, 0.5f * x};
        }
        vector<particle> v(
            values.begin(), values.end(), allocator<particle>(targets, halo));
        update_halo(v);

        std::uint32_t const begin = v.data().device_ptr().address();
        auto const bytes = static_cast<std::uint32_t>(halo * sizeof(particle));
        std::vector<particle> copies(halo);
        auto const read = [&](std::size_t const c, std::uint32_t const from) {
            targets[c].native_handle().get_device().read(from,
                reinterpret_cast<std::uint32_t*>(copies.data()), bytes / 4);
        };
        auto const same = [&](std::size_t const first) {
            for (std::size_t i = 0; i != halo; ++i)
            {
                if (copies[i].position[0] != values[first + i].position[0] ||
                    copies[i].position[1] != values[first + i].position[1] ||
                    copies[i].mass != values[first + i].mass)
                {
                    return false;
                }
            }
            return true;
        };
        for (std::size_t c = 1; c != targets.size(); ++c)
        {
            read(c, begin - bytes);
            HPX_TEST(same(c * size - halo));
            read(c - 1,
                begin + static_cast<std::uint32_t>(size * sizeof(particle)));
            HPX_TEST(same(c * size));
        }
    }
}

// The elements before the first and after the last one
void test_outer_halo()
{
    auto const all = tensix::get_local_targets();
    for (std::size_t cores = 1; cores <= all.size(); ++cores)
    {
        using hpx::execution::experimental::num_cores;
        auto const some = policy.with(num_cores(cores));
        for (std::uint32_t const n : {2u, 4u, 5u, 100u, 1001u})
        {
            // also with blocks that are smaller than the others, or empty
            vector<std::uint32_t> from(n, allocator<std::uint32_t>(some, 1));
            vector<std::uint32_t> to(n, allocator<std::uint32_t>(some, 1));
            hpx::for_each_n(
                some, iterator(0), n, set_index{from.data().device_ptr(), 4u});
            update_halo(some, from);
            std::uint32_t const before = 1000000;
            std::uint32_t const after = 2000000;
            set_outer_halo(from, &before, &after);

            hpx::for_each_n(some, hpx::util::counting_iterator<std::int32_t>(0),
                n, sum_neighbors{const_data(from), to.data().device_ptr()});
            std::vector<std::uint32_t> const result = to_host(to);
            for (std::uint32_t i = 0; i != n; ++i)
            {
                HPX_TEST_EQ(result[i],
                    (i == 0 ? before : i + 3) + 10 * (i + 4) +
                        (i == n - 1 ? after : i + 5));
            }
        }
    }

    // several elements on each side, with one less on the last core
    std::size_t const n = 8 * all.size() - 1;
    std::vector<std::uint32_t> const before = {1u, 2u, 3u};
    std::vector<std::uint32_t> const after = {4u, 5u, 6u};
    vector<std::uint32_t> v(n, 9u, allocator<std::uint32_t>(all, 3));
    set_outer_halo(v, before.data(), after.data());
    HPX_TEST(to_host(v) == std::vector<std::uint32_t>(n, 9u));
    std::vector<std::uint32_t> words(3);
    std::uint32_t const begin = v.data().device_ptr().address();
    all.front().native_handle().get_device().read(begin - 12, words.data(), 3);
    HPX_TEST(words == before);
    all.back().native_handle().get_device().read(
        static_cast<std::uint32_t>(begin + 4 * 7), words.data(), 3);
    HPX_TEST(words == after);

    vector<std::uint32_t> nothing;
    set_outer_halo(nothing, before.data(), after.data());
}

// Steps that depend on each other, without waiting in between
void test_halo_task()
{
    auto const targets = tensix::get_local_targets();
    auto const task = policy(hpx::execution::task);
    for (std::uint32_t const n : {5u, 64u, 1001u})
    {
        std::vector<std::uint32_t> expected(n);
        for (std::uint32_t i = 0; i != n; ++i)
            expected[i] = i * i;

        vector<std::uint32_t> u[2] = {
            vector<std::uint32_t>(expected.begin(), expected.end(),
                allocator<std::uint32_t>(targets, 1)),
            vector<std::uint32_t>(n, allocator<std::uint32_t>(targets, 1))};
        update_halo(policy, u[0]);

        hpx::shared_future<void> ready = hpx::make_ready_future();
        for (int t = 0; t != 50; ++t)
        {
            auto const step = [&u, task, n, t](hpx::shared_future<void> f) {
                f.get();
                auto& to = u[(t + 1) % 2];
                auto f1 = hpx::for_each_n(task, iterator(0), n,
                    add_neighbors{
                        const_data(u[t % 2]), to.data().device_ptr(), n});
                auto f2 = update_halo(task, to);
                return hpx::future<void>(hpx::when_all(f1, f2));
            };
            ready = hpx::future<void>(hpx::dataflow(step, ready));

            std::vector<std::uint32_t> const old = expected;
            for (std::uint32_t i = 0; i != n; ++i)
                expected[i] = (i == 0 ? 0 : old[i - 1]) + 10 * old[i] +
                    (i == n - 1 ? 0 : old[i + 1]);
        }
        ready.get();
        HPX_TEST(to_host(u[0]) == expected);
    }

    vector<std::uint32_t> nothing;
    update_halo(task, nothing).get();
    vector<std::uint32_t> empty(0, allocator<std::uint32_t>(targets, 1));
    update_halo(empty);
}

// Algorithms that update the halo of the vector they change
void test_update_halo_after()
{
    auto const all = tensix::get_local_targets();
    for (std::size_t cores = 1; cores <= all.size(); ++cores)
    {
        using hpx::execution::experimental::num_cores;
        auto const some = policy.with(num_cores(cores));
        auto const task = some(hpx::execution::task);
        auto const exec = tensix::tensix_executor(
            std::vector<tensix::target>(all.begin(), all.begin() + cores));
        for (std::uint32_t const n : {5u, 8u, 64u, 1001u})
        {
            std::vector<std::uint32_t> expected(n);
            for (std::uint32_t i = 0; i != n; ++i)
                expected[i] = i + 3;

            vector<std::uint32_t> u[2] = {
                vector<std::uint32_t>(n, allocator<std::uint32_t>(some, 1)),
                vector<std::uint32_t>(n, allocator<std::uint32_t>(some, 1))};
            hpx::for_each_n(some, iterator(0), n,
                tensix::update_halo_after(
                    u[0], set_index{u[0].data().device_ptr(), 3u}));

            // each step needs the neighbors of the one before
            for (int t = 0; t != 20; ++t)
            {
                auto& to = u[(t + 1) % 2];
                add_neighbors const f{
                    const_data(u[t % 2]), to.data().device_ptr(), n};
                if (t % 4 == 0)
                {
                    hpx::for_each_n(task, iterator(0), n,
                        hpx::nano_task(tensix::update_halo_after(to, f)))
                        .get();
                }
                else if (t % 4 == 1)
                {
                    hpx::for_each_n(some, iterator(0), n,
                        tensix::update_halo_after(to, hpx::nano_task(f)));
                }
                else if (t % 4 == 2)
                {
                    hpx::for_each(policy.on(exec), iterator(0), iterator(n),
                        tensix::update_halo_after(to, f));
                }
                else
                {
                    // without a halo first, and then for the elements
                    hpx::for_each_n(some, iterator(0), n, f);
                    hpx::for_each(some, to.begin(), to.end(),
                        tensix::update_halo_after(to, increment_element{}));
                }

                std::vector<std::uint32_t> const old = expected;
                for (std::uint32_t i = 0; i != n; ++i)
                {
                    expected[i] = (i == 0 ? 0 : old[i - 1]) + 10 * old[i] +
                        (i == n - 1 ? 0 : old[i + 1]) + (t % 4 == 3 ? 1 : 0);
                }
            }
            HPX_TEST(to_host(u[0]) == expected);
        }

        // one command for each core does both
        auto const commands = [&](std::size_t const core) {
            std::uint32_t submitted = 0;
            all[core].native_handle().get_device().read(
                tensix::mailbox_address, &submitted, 1);
            return submitted;
        };
        {
            vector<std::uint32_t> v(
                4 * cores, allocator<std::uint32_t>(some, 1));
            std::vector<std::uint32_t> before(cores);
            for (std::size_t c = 0; c != cores; ++c)
                before[c] = commands(c);
            hpx::for_each_n(some, iterator(0), 4 * cores,
                tensix::update_halo_after(
                    v, set_index{v.data().device_ptr(), 0u}));
            for (std::size_t c = 0; c != cores; ++c)
                HPX_TEST_EQ(commands(c), before[c] + 1);
        }

        // the largest function object, and a halo of several elements
        auto const n = static_cast<std::uint32_t>(10 * cores - 1);
        vector<float> a(n, 2.0f, allocator<float>(some));
        vector<float> b(n, 3.0f, allocator<float>(some));
        vector<float> to(n, allocator<float>(some, 3));
        hpx::for_each_n(some, iterator(0), n,
            tensix::update_halo_after(to,
                add_scaled{const_data(a), const_data(b), to.data().device_ptr(),
                    {1.0f, 0.0f, 0.0f, 2.0f}}));
        HPX_TEST(to_host(to) == std::vector<float>(n, 8.0f));
        std::uint32_t const begin = to.data().device_ptr().address();
        for (std::size_t c = 1; c != cores; ++c)
        {
            float before[3] = {};
            all[c].native_handle().get_device().read(
                begin - 12, reinterpret_cast<std::uint32_t*>(before), 3);
            HPX_TEST(
                before[0] == 8.0f && before[1] == 8.0f && before[2] == 8.0f);
        }

        // no halo, no elements, no vector
        vector<std::uint32_t> plain(10, 1u, allocator<std::uint32_t>(some));
        hpx::for_each(some, plain.begin(), plain.end(),
            tensix::update_halo_after(plain, increment_element{}));
        HPX_TEST(to_host(plain) == std::vector<std::uint32_t>(10, 2u));
        vector<std::uint32_t> const nothing;
        hpx::for_each(some, plain.begin(), plain.end(),
            tensix::update_halo_after(nothing, increment_element{}));
        HPX_TEST(to_host(plain) == std::vector<std::uint32_t>(10, 3u));

        // only a part of the vector
        vector<std::uint32_t> v(4 * cores, allocator<std::uint32_t>(some, 1));
        expect_error(hpx::error::bad_parameter, "all elements", [&] {
            hpx::for_each_n(some, iterator(0), 4 * cores - 1,
                tensix::update_halo_after(
                    v, set_index{v.data().device_ptr(), 0u}));
        });
        if (cores != all.size())
        {
            expect_error(hpx::error::bad_parameter, "other Tensix cores", [&] {
                vector<std::uint32_t> const w(4 * all.size(),
                    allocator<std::uint32_t>(
                        std::vector<tensix::target>(all.end() - 1, all.end()),
                        1));
                hpx::for_each_n(policy.with(num_cores(1)), iterator(0),
                    4 * all.size(),
                    tensix::update_halo_after(
                        w, set_index{v.data().device_ptr(), 0u}));
            });
        }

        // an error reaches the application
        expect_error(hpx::error::kernel_error, "know", [&] {
            hpx::for_each_n(some, iterator(0), 4 * cores,
                tensix::update_halo_after(
                    v, unknown_function{v.data().device_ptr()}));
        });
    }
}

///////////////////////////////////////////////////////////////////////////////
// One step on a plate of n * n points. The loop includes the left and the right
// edge, whose factor is 0, so that it is one loop and not one for each row.
template <typename Policy, typename Vector>
void plate_step(Policy const& p, Vector const& u, Vector& next, Vector const& k,
    std::ptrdiff_t const n)
{
    auto const middle = u.begin() + n;
    hpx::for_each_n(p,
        hpx::util::zip_iterator(next.begin() + n, middle, middle - n,
            middle + n, middle - 1, middle + 1, k.begin() + n),
        n * (n - 2), heat_plate{});
}

template <typename Policy, typename Vector>
void plate_steps(Policy const& p, Vector& u, Vector& next, Vector const& k,
    std::ptrdiff_t const n, int const steps)
{
    for (int i = 0; i != steps; i += 2)
    {
        plate_step(p, u, next, k, n);
        plate_step(p, next, u, k, n);
    }
}

void test_zip_plate()
{
    constexpr std::ptrdiff_t n = 32;
    constexpr int steps = 20;

    // the upper edge is hot, the others are cold
    std::vector<float> start(n * n, 20.0f);
    std::vector<float> factors(n * n, 0.25f);
    for (std::ptrdiff_t i = 0; i != n; ++i)
    {
        for (std::ptrdiff_t const edge :
            {(n - 1) * n + i, i * n, i * n + n - 1, i})
        {
            start[edge] = edge < n ? 100.0f : 0.0f;
            factors[edge] = 0.0f;
        }
    }

    std::vector<float> expected = start;
    std::vector<float> next = start;
    plate_steps(hpx::execution::seq, expected, next, factors, n, steps);
    HPX_TEST(expected != start);

    // the same call on the CPUs and on the Tensix core, with the same bits
    auto const on_cpus = [&](auto const& p) {
        std::vector<float> u = start;
        std::vector<float> v = start;
        plate_steps(p, u, v, factors, n, steps);
        HPX_TEST(u == expected);
    };
    on_cpus(hpx::execution::par);
#if defined(HPX_HAVE_DATAPAR)
    on_cpus(hpx::execution::simd);
    on_cpus(hpx::execution::par_simd);
#endif

    vector<float> u(start.begin(), start.end());
    vector<float> v(start.begin(), start.end());
    vector<float> const k(factors.begin(), factors.end());
    plate_steps(policy, u, v, k, n, steps);
    HPX_TEST(to_host(u) == expected);

    // an iterator that leaves its vector
    expect_error(hpx::error::bad_parameter, "zip_iterator", [&] {
        auto const first = std::as_const(u).begin();
        hpx::for_each_n(policy,
            hpx::util::zip_iterator(v.begin(), first, first - 1, first + 1), n,
            heat_rod{0.25f});
    });
    expect_error(hpx::error::bad_parameter, "zip_iterator", [&] {
        auto const first = std::as_const(u).begin();
        hpx::for_each_n(policy,
            hpx::util::zip_iterator(v.begin() + 1, first + 1, first, first + 2),
            n * n - 1, heat_rod{0.25f});
    });
}

// One step on a block of n * n * n points, for all of them: the points of its
// surface have the factor 0.
template <typename Policy, typename Iterator, typename OutIterator, typename F>
void block_step(Policy const& p, Iterator const u, OutIterator const next,
    Iterator const k, std::ptrdiff_t const n, F&& f)
{
    hpx::for_each_n(p,
        hpx::util::zip_iterator(
            next, u, u - n * n, u + n * n, u - n, u + n, u - 1, u + 1, k),
        n * n * n, HPX_FORWARD(F, f));
}

// As many iterators as possible. With several cores, a core needs a whole plane
// of points from each of its neighbors, and updates it with the same command.
void test_zip_block(std::size_t const max_cores)
{
    using hpx::execution::experimental::num_cores;

    constexpr std::ptrdiff_t n = 6;
    constexpr std::ptrdiff_t plane = n * n;
    constexpr int steps = 6;

    // the lower side is hot, the others are cold
    std::vector<float> start(n * plane, 20.0f);
    std::vector<float> factors(n * plane, 0.125f);
    for (std::ptrdiff_t i = 0; i != n * plane; ++i)
    {
        std::ptrdiff_t const at[] = {i / plane, i / n % n, i % n};
        if (std::any_of(std::begin(at), std::end(at),
                [](std::ptrdiff_t const x) { return x == 0 || x == n - 1; }))
        {
            start[i] = at[0] == 0 ? 100.0f : 0.0f;
            factors[i] = 0.0f;
        }
    }

    // on the CPUs, with room for the planes before and after the block
    std::vector<float> const outside(plane, 0.0f);
    std::vector<float> u[2];
    u[0] = outside;
    u[0].insert(u[0].end(), start.begin(), start.end());
    u[0].insert(u[0].end(), outside.begin(), outside.end());
    u[1] = u[0];
    std::vector<float> const from = u[0];

    auto const on_cpus = [&](auto const& p) {
        u[0] = u[1] = from;
        for (int i = 0; i != steps; ++i)
        {
            block_step(p, u[i % 2].cbegin() + plane,
                u[(i + 1) % 2].begin() + plane, factors.cbegin(), n,
                heat_block{});
        }
        return std::vector<float>(
            u[steps % 2].begin() + plane, u[steps % 2].end() - plane);
    };
    std::vector<float> const expected = on_cpus(hpx::execution::seq);
    HPX_TEST(expected != start);
    HPX_TEST(on_cpus(hpx::execution::par) == expected);
#if defined(HPX_HAVE_DATAPAR)
    HPX_TEST(on_cpus(hpx::execution::simd) == expected);
#endif

    for (std::size_t cores = 1; cores <= max_cores; ++cores)
    {
        auto const some = policy.with(num_cores(cores));
        allocator<float> const alloc(some, plane);
        vector<float> v[2] = {vector<float>(start.begin(), start.end(), alloc),
            vector<float>(start.begin(), start.end(), alloc)};
        vector<float> const k(
            factors.begin(), factors.end(), allocator<float>(some));
        for (auto& w : v)
        {
            tensix::set_outer_halo(w, outside.data(), outside.data());
            tensix::update_halo(w);
        }

        for (int i = 0; i != steps; ++i)
        {
            auto& to = v[(i + 1) % 2];
            block_step(some, std::as_const(v[i % 2]).begin(), to.begin(),
                k.begin(), n, tensix::update_halo_after(to, heat_block{}));
        }
        HPX_TEST(to_host(v[steps % 2]) == expected);
    }
}

// With several cores, the neighbors of an element may be in the halo.
void test_zip_rod(std::size_t const max_cores)
{
    using hpx::execution::experimental::num_cores;

    constexpr std::size_t n = 101;
    constexpr int steps = 6;
    float const ends[] = {100.0f, 0.0f};

    // the rod with its two ends
    std::vector<float> expected(n + 2, 20.0f);
    expected.front() = ends[0];
    expected.back() = ends[1];
    std::vector<float> other = expected;
    for (int i = 0; i != steps; ++i)
    {
        auto const first = expected.cbegin() + 1;
        hpx::for_each_n(hpx::execution::seq,
            hpx::util::zip_iterator(
                other.begin() + 1, first, first - 1, first + 1),
            n, heat_rod{0.25f});
        std::swap(expected, other);
    }
    expected = std::vector<float>(expected.begin() + 1, expected.end() - 1);

    for (std::size_t cores = 1; cores <= max_cores; ++cores)
    {
        auto const some = policy.with(num_cores(cores));
        vector<float> u[2] = {
            vector<float>(n, 20.0f, allocator<float>(some, 1)),
            vector<float>(n, 20.0f, allocator<float>(some, 1))};
        for (auto& v : u)
        {
            tensix::set_outer_halo(v, &ends[0], &ends[1]);
            tensix::update_halo(v);
        }

        for (int i = 0; i != steps; ++i)
        {
            auto const first = std::as_const(u[i % 2]).begin();
            auto& to = u[(i + 1) % 2];
            hpx::for_each_n(some,
                hpx::util::zip_iterator(
                    to.begin(), first, first - 1, first + 1),
                n, tensix::update_halo_after(to, heat_rod{0.25f}));
        }
        HPX_TEST(to_host(u[steps % 2]) == expected);

        if (cores != 1)
        {
            expect_error(hpx::error::bad_parameter, "all elements", [&] {
                auto const first = std::as_const(u[0]).begin();
                hpx::for_each_n(some,
                    hpx::util::zip_iterator(
                        u[1].begin(), first, first - 1, first + 1),
                    n - 1, tensix::update_halo_after(u[1], heat_rod{0.25f}));
            });
        }
    }
}

// Memory that is in use on only some of the cores
void test_common_memory()
{
    auto const targets = tensix::get_local_targets();
    {
        vector<float> const first(8, targets.front());
        vector<float> const last(100, targets.back());
        vector<float> const everywhere(10);
        std::uint32_t const begin = everywhere.data().device_ptr().address();
        HPX_TEST_LTE(first.data().device_ptr().address() + 8 * 4, begin);
        HPX_TEST_LTE(last.data().device_ptr().address() + 100 * 4, begin);
    }
    vector<float> const v(10);
    HPX_TEST_EQ(v.data().device_ptr().address(), tensix::data_address);
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    expect_error(hpx::error::invalid_status, "no tensix_core",
        [] { vector<float> const v(1); });

    vector<float> survivor;
    {
        std::vector<std::unique_ptr<tensix::tensix_core>> cores;
        cores.push_back(make_core(vm));
        test_for_each_index();
        test_for_each_element();
        test_task();
        test_zip_plate();
        test_executor();
        test_scheduler(tensix::tensix_executor());
        test_vector();
        test_memory();

        for (unsigned i = 1; i < vm["cores"].as<unsigned>(); ++i)
            cores.push_back(make_core(vm, i));
        HPX_TEST_EQ(tensix::get_local_targets().size(), cores.size());
        test_num_cores(cores.size());
        test_scheduler(tensix::tensix_executor());
        test_copy_to_core();
        test_halo();
        test_halo_task();
        test_update_halo_after();
        test_outer_halo();
        test_zip_rod(cores.size());
        test_zip_block(cores.size());
        test_common_memory();
        survivor = vector<float>(10);
    }
    survivor = vector<float>();    // after its core
    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    auto const desc = test_options();
    hpx::local::init_params params;
    params.desc_cmdline = desc;
    HPX_TEST_EQ(hpx::local::init(hpx_main, argc, argv, params), 0);
    return hpx::util::report_errors();
}
