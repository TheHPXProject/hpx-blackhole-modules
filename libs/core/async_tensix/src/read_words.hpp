//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// How chip_memory reads the memory of a tile. Not installed: only the sources
// and a test use it.

#pragma once

#include <hpx/config.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace hpx::tensix::experimental::detail {

    // Copies n words of device memory to ordinary memory, which can have any
    // alignment.
    //
    // A 32-bit load waits for the network, about 0.4 us, and nothing else is
    // read meanwhile. Vector loads carry more in each access, and several of
    // them are under way at a time: on the card they read a DRAM bank at 548
    // MB/s, 32-bit loads at 8 MB/s. So whole blocks of 64 bytes are read with
    // vector loads, which may read all their words in any order.
    //
    // Everything smaller is read with single 32-bit loads, one after the other.
    // This goes by the size alone: registers, and what else needs such loads,
    // have to be read in pieces below 64 bytes. The pointers and entries of the
    // command queues are.
    inline void read_words(std::uint32_t const volatile* from, std::byte* to,
        std::size_t n) noexcept
    {
        auto const single_words = [&](std::size_t const count) {
            for (std::size_t i = 0; i != count; ++i)
            {
                std::uint32_t const value = from[i];
                std::memcpy(to + 4 * i, &value, 4);
            }
            from += count;
            to += 4 * count;
            n -= count;
        };

#if defined(__riscv_vector)
        constexpr std::size_t block = 16;
        std::size_t const in_block =
            reinterpret_cast<std::uintptr_t>(from) / 4 % block;
        std::size_t const before = in_block == 0 ? 0 : block - in_block;
        if (n >= before + block)
        {
            single_words(before);
            for (std::size_t left = n / block * block; left != 0;)
            {
                std::size_t const count = __riscv_vsetvl_e32m8(left);
                vuint32m8_t const values = __riscv_vle32_v_u32m8(
                    const_cast<std::uint32_t const*>(from), count);
                // as bytes, which need no alignment
                __riscv_vse8_v_u8m8(reinterpret_cast<std::uint8_t*>(to),
                    __riscv_vreinterpret_v_u32m8_u8m8(values), 4 * count);
                from += count;
                to += 4 * count;
                n -= count;
                left -= count;
            }
        }
#endif
        single_words(n);
    }
}    // namespace hpx::tensix::experimental::detail
