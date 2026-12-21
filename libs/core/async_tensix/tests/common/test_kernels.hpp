//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The kernels of the tests, for the Tensix cores and for the application

#pragma once

#include <hpx/async_tensix/kernel/program.hpp>

#include <cstdint>

namespace tensix = hpx::tensix::experimental;

///////////////////////////////////////////////////////////////////////////////
// The kernels
struct two_values
{
    float sum;
    std::uint32_t count;
};

inline constexpr tensix::kernel<std::uint32_t(std::uint32_t, std::uint32_t)>
    add{1};
inline constexpr tensix::kernel<void(std::uint32_t, std::uint32_t)> append{2};
inline constexpr tensix::kernel<two_values(std::uint32_t, std::uint32_t, float)>
    scaled_sum{3};
inline constexpr tensix::kernel<void()> unknown{4};
inline constexpr tensix::kernel<void(std::uint32_t)> unknown_with_index{5};

// Function objects for the parallel algorithms. They are plain C++: the
// pointers are block_ptr<T> on the Tensix core (or T*, for algorithms that only
// use one), and device_ptr<T> in the application.
// Kernels written as function objects: their members are the arguments, and
// the same code runs on both sides
struct sum_below
{
    std::uint32_t n;

    std::uint32_t operator()() const
    {
        std::uint32_t sum = 0;
        for (std::uint32_t i = 0; i != n; ++i)
            sum += i;
        return sum;
    }
};

struct scale_both
{
    float a;
    float b;
    float factor;

    two_values operator()() const
    {
        return {factor * a + factor * b, 2};
    }
};

// A template of a kernel: its instances are different kernels, told apart by
// their template arguments
template <std::uint32_t Factor>
struct times
{
    std::uint32_t value;

    std::uint32_t operator()() const
    {
        return value * Factor;
    }
};

// A template of a kernel with a type as its argument: an integer type has
// another name on each side (std::uint32_t is 'unsigned int' on x86-64, 'long
// unsigned int' on the Tensix core), the kernel has to have one number
template <typename T>
struct plus_one
{
    T value;

    T operator()() const
    {
        return value + 1;
    }
};

template <typename Pointer>
struct set_index
{
    Pointer data;
    std::uint32_t base;

    void operator()(std::uint32_t i) const
    {
        data[i] = base + i;
    }
};

// reads the neighbors, which may be on another core
template <typename ConstPointer, typename Pointer>
struct add_neighbors
{
    ConstPointer from;
    Pointer to;
    std::uint32_t size;

    void operator()(std::uint32_t i) const
    {
        to[i] = (i == 0 ? 0 : from[i - 1]) + 10 * from[i] +
            (i == size - 1 ? 0 : from[i + 1]);
    }
};

// the same without checks for the ends, see set_outer_halo
template <typename ConstPointer, typename Pointer>
struct sum_neighbors
{
    ConstPointer from;
    Pointer to;

    void operator()(std::int32_t i) const
    {
        to[i] = from[i - 1] + 10 * from[i] + from[i + 1];
    }
};

// as many members as possible
template <typename ConstPointer, typename Pointer>
struct add_scaled
{
    ConstPointer a;
    ConstPointer b;
    Pointer to;
    float factors[4];

    void operator()(std::uint32_t i) const
    {
        to[i] = factors[0] * a[i] + factors[3] * b[i];
    }
};

// For algorithms whose iterators are those of a vector: get the element
struct multiply_element
{
    std::uint32_t factor;

    void operator()(std::uint32_t& value) const
    {
        value *= factor;
    }
};

struct increment_element
{
    void operator()(std::uint32_t& value) const
    {
        ++value;
    }
};

// an element of several words
struct particle
{
    float position[2];
    float mass;
};

struct move_particle
{
    float distance;

    void operator()(particle& p) const
    {
        p.position[0] += distance * p.mass;
        p.position[1] -= distance;
    }
};

// For algorithms with a zip_iterator: get a tuple of elements. The same function
// objects run on the CPUs, with values and with packs of them.

// next, the five points of the stencil (middle, north, south, west, east), and
// the factor, which is 0 where the values don't change
struct heat_plate
{
    template <typename Tuple>
    void operator()(Tuple&& t) const
    {
        auto const& middle = get<1>(t);
        get<0>(t) = middle +
            get<6>(t) *
                (get<2>(t) + get<3>(t) + get<4>(t) + get<5>(t) - 4.0f * middle);
    }
};

// the same for a block: next, the seven points of the stencil, and the factor.
// As many iterators as possible.
struct heat_block
{
    template <typename Tuple>
    void operator()(Tuple&& t) const
    {
        auto const& middle = get<1>(t);
        get<0>(t) = middle +
            get<8>(t) *
                (get<2>(t) + get<3>(t) + get<4>(t) + get<5>(t) + get<6>(t) +
                    get<7>(t) - 6.0f * middle);
    }
};

// next, middle, left, right
struct heat_rod
{
    float factor;

    template <typename Tuple>
    void operator()(Tuple&& t) const
    {
        auto const& middle = get<1>(t);
        get<0>(t) = middle + factor * (get<2>(t) - 2.0f * middle + get<3>(t));
    }
};

// runs a command on the Tensix core, or on the thread that stands in for it
template <template <typename> class Pointer>
struct test_program
{
    template <typename Environment>
    bool operator()(Environment const& env, tensix::command volatile& c) const
    {
        return add.run(
                   c, [](std::uint32_t a, std::uint32_t b) { return a + b; }) ||
            append.run(c,
                [&](std::uint32_t address, std::uint32_t value) {
                    // the number of values, and the values
                    auto* p = env.template pointer<std::uint32_t>(address);
                    p[++p[0]] = value;
                }) ||
            scaled_sum.run(c,
                [&](std::uint32_t address, std::uint32_t n, float factor) {
                    auto const* p = env.template pointer<float const>(address);
                    two_values r{0.0f, n};
                    for (std::uint32_t i = 0; i != n; ++i)
                        r.sum += factor * p[i];
                    return r;
                }) ||
            tensix::function_program<set_index<Pointer<std::uint32_t>>,
                add_neighbors<Pointer<std::uint32_t const>,
                    Pointer<std::uint32_t>>,
                sum_neighbors<Pointer<std::uint32_t const>,
                    Pointer<std::uint32_t>>,
                add_scaled<Pointer<float const>, Pointer<float>>,
                tensix::for_each_element<multiply_element,
                    Pointer<std::uint32_t>>,
                tensix::for_each_element<increment_element,
                    Pointer<std::uint32_t>>,
                tensix::for_each_element<move_particle, Pointer<particle>>,
                tensix::for_each_element<heat_plate,
                    tensix::zip_ptr<Pointer<float>, Pointer<float const>,
                        Pointer<float const>, Pointer<float const>,
                        Pointer<float const>, Pointer<float const>,
                        Pointer<float const>>>,
                tensix::for_each_element<heat_block,
                    tensix::zip_ptr<Pointer<float>, Pointer<float const>,
                        Pointer<float const>, Pointer<float const>,
                        Pointer<float const>, Pointer<float const>,
                        Pointer<float const>, Pointer<float const>,
                        Pointer<float const>>>,
                tensix::for_each_element<heat_rod,
                    tensix::zip_ptr<Pointer<float>, Pointer<float const>,
                        Pointer<float const>, Pointer<float const>>>>()(
                env, c) ||
            tensix::call_program<sum_below, scale_both>()(env, c);
    }
};
