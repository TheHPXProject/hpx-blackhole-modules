//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// How chip_memory reads device memory: every word arrives, at its place, and
// nothing else is written. Reads ordinary memory, so it needs no card. The
// vector loads are tested only where the compiler may use them (RISC-V with V).

#include <hpx/config.hpp>
#include <hpx/modules/testing.hpp>

#include "../../src/read_words.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

using hpx::tensix::experimental::detail::read_words;

namespace {

    // n words from the first-th word behind a 64-byte boundary, to a buffer
    // that is off by shift bytes
    void test_read(
        std::size_t const first, std::size_t const n, std::size_t const shift)
    {
        constexpr std::size_t guard = 64;
        constexpr std::byte untouched{0xa5};

        alignas(64) static std::uint32_t device[2048];
        for (std::size_t i = 0; i != 2048; ++i)
            device[i] = static_cast<std::uint32_t>((i + 1) * 2654435761u);

        std::vector<std::byte> to(guard + shift + 4 * n + guard, untouched);
        read_words(device + first, to.data() + guard + shift, n);

        std::size_t wrong = 0;
        for (std::size_t i = 0; i != n; ++i)
        {
            std::uint32_t value;
            std::memcpy(&value, to.data() + guard + shift + 4 * i, 4);
            wrong += value != device[first + i];
        }
        for (std::size_t i = 0; i != guard + shift; ++i)
            wrong += to[i] != untouched;
        for (std::size_t i = guard + shift + 4 * n; i != to.size(); ++i)
            wrong += to[i] != untouched;
        HPX_TEST_EQ(wrong, std::size_t(0));
    }
}    // namespace

int main()
{
    // All positions in a block, and sizes around one block and around the most
    // that 8 registers of 512 bits hold (128 words)
    for (std::size_t first = 0; first != 17; ++first)
    {
        for (std::size_t shift = 0; shift != 5; ++shift)
        {
            for (std::size_t n = 0; n != 300; ++n)
                test_read(first, n, shift);
            test_read(first, 2000, shift);
        }
    }

    return hpx::util::report_errors();
}
