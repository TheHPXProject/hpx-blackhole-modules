//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// How chip_memory writes device memory: every word arrives, at its place, and
// nothing else is written. Writes ordinary memory, so it needs no card. The
// vector stores are tested only where the compiler may use them (RISC-V with
// V).

#include <hpx/config.hpp>
#include <hpx/modules/testing.hpp>

#include "../../src/write_words.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

using hpx::tensix::experimental::detail::write_words;

namespace {

    // n words to the first-th word behind a 64-byte boundary, from a buffer
    // that is off by shift bytes
    void test_write(
        std::size_t const first, std::size_t const n, std::size_t const shift)
    {
        constexpr std::uint32_t untouched = 0xa5a5a5a5;
        constexpr std::size_t size = 2048;

        alignas(64) static std::uint32_t device[size];
        for (std::uint32_t& word : device)
            word = untouched;

        auto const value = [](std::size_t const i) {
            return static_cast<std::uint32_t>((i + 1) * 2654435761u);
        };
        std::vector<std::byte> from(shift + 4 * n);
        for (std::size_t i = 0; i != n; ++i)
        {
            std::uint32_t const word = value(i);
            std::memcpy(from.data() + shift + 4 * i, &word, 4);
        }
        write_words(device + first, from.data() + shift, n);

        std::size_t wrong = 0;
        for (std::size_t i = 0; i != size; ++i)
        {
            bool const written = i >= first && i < first + n;
            wrong += device[i] != (written ? value(i - first) : untouched);
        }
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
                test_write(first, n, shift);
            test_write(first, 2000, shift);
        }
    }

    return hpx::util::report_errors();
}
