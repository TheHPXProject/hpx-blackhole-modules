//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>
#include <hpx/assert.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace hpx::parcelset::policies::blackhole {

    // std::memcpy to device memory (for instance, the memory of another device
    // mapped into this process). Both addresses have to be aligned to 8 bytes.
    // There, unaligned accesses may not be possible, and each access is a
    // transfer of its own: this uses the largest ones there are.
    inline void device_memcpy(
        void* to, void const* from, std::size_t const count) noexcept
    {
        HPX_ASSERT(reinterpret_cast<std::uintptr_t>(to) % 8 == 0);
        HPX_ASSERT(reinterpret_cast<std::uintptr_t>(from) % 8 == 0);

#if defined(__riscv)
        auto* t = static_cast<std::uint64_t*>(to);
        auto const* f = static_cast<std::uint64_t const*>(from);
        std::size_t words = count / 8;
#if defined(__riscv_vector)
        for (std::size_t n = 0; words != 0; words -= n, t += n, f += n)
        {
            n = __riscv_vsetvl_e64m8(words);
            __riscv_vse64_v_u64m8(t, __riscv_vle64_v_u64m8(f, n), n);
        }
#else
        for (/**/; words != 0; --words)
        {
            *static_cast<std::uint64_t volatile*>(t++) = *f++;
        }
#endif
        auto* tail = reinterpret_cast<unsigned char volatile*>(t);
        auto const* rest = reinterpret_cast<unsigned char const*>(f);
        for (std::size_t i = 0; i != count % 8; ++i)
        {
            tail[i] = rest[i];
        }
#else
        std::memcpy(to, from, count);
#endif
    }
}    // namespace hpx::parcelset::policies::blackhole
