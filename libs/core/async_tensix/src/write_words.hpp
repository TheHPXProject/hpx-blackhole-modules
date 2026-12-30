//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// How chip_memory writes the memory of a tile. Not installed: only the sources
// and a test use it. The counterpart of read_words.hpp.

#pragma once

#include <hpx/config.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace hpx::tensix::experimental::detail {

    // Copies n words of ordinary memory, which can have any alignment, to
    // device memory.
    //
    // A store doesn't wait for the network, but a 32-bit store still takes
    // about 50 ns. Vector stores write 64 bytes in about twice that: on the
    // card they reach 609 MB/s into a DRAM bank, 32-bit stores 77 MB/s. So
    // whole blocks of 64 bytes are written with vector stores, whose words may
    // arrive in any order.
    //
    // Everything smaller is written with single 32-bit stores, one after the
    // other. This goes by the size alone: registers, and what else needs such
    // stores, have to be written in pieces below 64 bytes. The pointers and
    // entries of the command queues are.
    inline void write_words(std::uint32_t volatile* to, std::byte const* from,
        std::size_t n) noexcept
    {
        auto const single_words = [&](std::size_t const count) {
            for (std::size_t i = 0; i != count; ++i)
            {
                std::uint32_t value;
                std::memcpy(&value, from + 4 * i, 4);
                to[i] = value;
            }
            from += 4 * count;
            to += count;
            n -= count;
        };

#if defined(__riscv_vector)
        constexpr std::size_t block = 16;
        std::size_t const in_block =
            reinterpret_cast<std::uintptr_t>(to) / 4 % block;
        std::size_t const before = in_block == 0 ? 0 : block - in_block;
        if (n >= before + block)
        {
            single_words(before);
            for (std::size_t left = n / block * block; left != 0;)
            {
                std::size_t const count = __riscv_vsetvl_e32m8(left);
                // as bytes, which need no alignment
                vuint8m8_t const values = __riscv_vle8_v_u8m8(
                    reinterpret_cast<std::uint8_t const*>(from), 4 * count);
                __riscv_vse32_v_u32m8(const_cast<std::uint32_t*>(to),
                    __riscv_vreinterpret_v_u8m8_u32m8(values), count);
                from += 4 * count;
                to += count;
                n -= count;
                left -= count;
            }
        }
#endif
        single_words(n);
    }
}    // namespace hpx::tensix::experimental::detail
