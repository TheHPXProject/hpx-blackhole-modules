//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Tensix backend of tensix::experimental::simd, built on
// Tenstorrent's low-level kernels (tt-llk) and SFPI. Compiled once for each
// of the three compute processors; each implements its part of an operation
// and ignores the rest.
//
// Data formats: float in L1, FP32 in Dst (is_fp32_dest_acc_en), unpacked
// directly into Dst (unpack_to_dest) and packed from it: no FPU involved,
// the SFPU does all arithmetic, as in tt-llk's sfpu_binary_test.

#pragma once

#include <hpx/tensix_execution/datapar/detail/dst_slots.hpp>

#include <cstddef>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "tensix_types.h"

#if defined(LLK_TRISC_UNPACK)
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#endif

#if defined(LLK_TRISC_MATH)
#include "ckernel_sfpu.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_binary_sfpu.h"
#include "llk_math_eltwise_ternary_sfpu_params.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "sfpi.h"
#endif

#if defined(LLK_TRISC_PACK)
#include "llk_lib_pack_wrappers.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

// the tile size argument of the packer's configuration: 0.84.0's tests give
// 16 * 16, 0.85.0-rc1's datacopy test 16 * 16 * 4
#if !defined(TENSIX_SIMD_PACK_TILE_SIZE)
#define TENSIX_SIMD_PACK_TILE_SIZE (16 * 16 * 4)
#endif

namespace tensix::experimental::backend {

    inline constexpr std::uint32_t invalid = detail::invalid_slot;

    // 4 slots: DstSync::SyncHalf (math fills one half while the packer
    // empties the other); 8 slots: SyncFull, no overlap
    inline constexpr ckernel::DstSync dst_sync = detail::dst_slots > 4 ?
        ckernel::DstSync::SyncFull :
        ckernel::DstSync::SyncHalf;

    inline constexpr std::uint32_t f32 =
        static_cast<std::uint32_t>(DataFormat::Float32);

    // L1 address of a mailbox that TRISC1 uses to give values from Dst to
    // the other two (see lane_get). Placeholder: would come from the memory
    // map of the firmware.
    inline constexpr std::uintptr_t mailbox_address = 0x16000;

    struct mailbox
    {
        std::uint32_t volatile seq;
        float volatile value;
    };

    inline constinit std::uint32_t mailbox_seq = 0;

    ///////////////////////////////////////////////////////////////////////////
    // once per kernel, on each processor
    inline void init() noexcept
    {
#if defined(LLK_TRISC_UNPACK)
        _llk_unpack_hw_configure_<true>(
            f32, f32, f32, f32, FACE_R_DIM, FACE_R_DIM, 4, 4);
        _llk_unpack_A_init_<BroadcastType::NONE, false,
            EltwiseBinaryReuseDestType::NONE, true>(
            0, 0, ckernel::DEFAULT_TENSOR_SHAPE, f32, f32);
#elif defined(LLK_TRISC_MATH)
        _llk_math_pack_sync_init_<dst_sync, true>();
        _llk_math_hw_configure_<true>(f32, f32);
        _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, true,
            BroadcastType::NONE, false, PackMode::Default>(
            ckernel::DEFAULT_TENSOR_SHAPE, f32);
        ckernel::sfpu::_init_sfpu_config_reg();
        // the constant that division (sfpu_reciprocal_iter) needs
        ckernel::sfpu::sfpu_reciprocal_init<false>();
#elif defined(LLK_TRISC_PACK)
        _llk_pack_hw_configure_wrapper_<true, PackMode::Default>(
            f32, f32, TENSIX_SIMD_PACK_TILE_SIZE);
        _llk_pack_init_wrapper_<PackMode::Default, false>(f32);
        _llk_pack_dest_init_wrapper_<dst_sync, true, PackMode::Default>();
#endif
    }

    ///////////////////////////////////////////////////////////////////////////
    // slots and dest sections
    inline std::uint32_t acquire() noexcept
    {
        bool opens;
        std::uint32_t const s = detail::take_slot(opens);
#if defined(LLK_TRISC_MATH)
        if (opens)
            _llk_math_wait_for_dest_available_<dst_sync>();
#endif
        return s;
    }

    // the end of a dest section: out of line, as every destroyed pack may be
    // the last one (keeps the code within the 16 KB a TRISC has for it)
    __attribute__((noinline)) inline void close_section() noexcept
    {
#if defined(LLK_TRISC_MATH)
        _llk_math_dest_section_done_<dst_sync, true>();
#elif defined(LLK_TRISC_PACK)
        _llk_packer_wait_for_math_done_();
        for (std::uint32_t i = 0; i != detail::allocator.num_pending; ++i)
        {
            auto const& p = detail::allocator.pending[i];
            _llk_pack_<dst_sync, true, PackMode::Default>(p.slot,
                L1_ADDRESS(reinterpret_cast<std::uintptr_t>(p.address)));
        }
        _llk_pack_dest_section_done_<dst_sync, true>();
#endif
        detail::close_section();
    }

    inline void release(std::uint32_t s) noexcept
    {
        if (detail::give_slot(s))
            close_section();
    }

    ///////////////////////////////////////////////////////////////////////////
    // data movement
    __attribute__((noinline)) inline void load([[maybe_unused]] std::uint32_t s,
        [[maybe_unused]] float const* p) noexcept
    {
#if defined(LLK_TRISC_UNPACK)
        _llk_unpack_A_<BroadcastType::NONE, false,
            EltwiseBinaryReuseDestType::NONE, true>(
            L1_ADDRESS(reinterpret_cast<std::uintptr_t>(p)), f32, f32);
#elif defined(LLK_TRISC_MATH)
        // with unpack_to_dest only the handshake with the unpacker
        _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dst_sync, true,
            BroadcastType::NONE, true>(s, f32, f32);
#endif
    }

    inline void iota(std::uint32_t s) noexcept
    {
        // a constant tile of the lane indices, prepared in L1 by the loader
        // (placeholder address)
        load(s, reinterpret_cast<float const*>(0x17000));
    }

    inline void store(std::uint32_t s, float* p) noexcept
    {
        // all three record it, so that the slot isn't reused before the
        // packer has taken it; only TRISC2 packs at the end of the section
        detail::add_store(s, p);
    }

    inline void scalar_store(
        [[maybe_unused]] float* p, [[maybe_unused]] float v) noexcept
    {
#if defined(LLK_TRISC_PACK)
        *p = v;
#endif
    }

    ///////////////////////////////////////////////////////////////////////////
    // the SFPU: one pass over a tile is 4 faces x 8 rows of 32 lanes; LLK's
    // ternary dispatcher iterates the faces and advances the Dst address
#if defined(LLK_TRISC_MATH)
    // SFPI addresses a tile in Dst in steps of 32 rows (see tt-metal's
    // ckernel_sfpu_binary.h)
    inline constexpr std::uint32_t rows = 32;

    sfpi_inline sfpi::vFloat eval(op o, sfpi::vFloat a, sfpi::vFloat b)
    {
        sfpi::vFloat r = 0.0f;
        switch (o)
        {
        case op::add:
            r = a + b;
            break;
        case op::sub:
            r = a - b;
            break;
        case op::mul:
            r = a * b;
            break;
        case op::div:
            r = a * ckernel::sfpu::sfpu_reciprocal_iter<2>(b);
            break;
        case op::min:
            r = sfpi::min(a, b);
            break;
        case op::max:
            r = sfpi::max(a, b);
            break;
        case op::lt:
            v_if(a < b)
            {
                r = 1.0f;
            }
            v_endif;
            break;
        case op::le:
            v_if(a <= b)
            {
                r = 1.0f;
            }
            v_endif;
            break;
        case op::gt:
            v_if(a > b)
            {
                r = 1.0f;
            }
            v_endif;
            break;
        case op::ge:
            v_if(a >= b)
            {
                r = 1.0f;
            }
            v_endif;
            break;
        case op::eq:
            v_if(a == b)
            {
                r = 1.0f;
            }
            v_endif;
            break;
        case op::ne:
            v_if(a != b)
            {
                r = 1.0f;
            }
            v_endif;
            break;
        case op::land:
            r = a * b;
            break;
        case op::lor:
            r = sfpi::max(a, b);
            break;
        case op::lxor:
            v_if(a != b)
            {
                r = 1.0f;
            }
            v_endif;
            break;
        case op::neg:
            r = -a;
            break;
        case op::abs:
            r = sfpi::abs(a);
            break;
        case op::sqrt:
            r = ckernel::sfpu::_calculate_sqrt_body_<false>(a);
            break;
        case op::lnot:
            r = 1.0f - a;
            break;
        case op::copy:
            r = a;
            break;
        }
        return r;
    }

    template <typename F>
    inline void sfpu_pass(F&& f, std::uint32_t a, std::uint32_t b,
        std::uint32_t c, std::uint32_t out) noexcept
    {
        _llk_math_eltwise_ternary_sfpu_params_(f, a, b, c, out);
    }
#endif

    inline void fill(
        [[maybe_unused]] std::uint32_t s, [[maybe_unused]] float v) noexcept
    {
#if defined(LLK_TRISC_MATH)
        sfpu_pass(
            [v](std::uint32_t, std::uint32_t, std::uint32_t,
                std::uint32_t out) {
                sfpi::vFloat const c = v;
#pragma GCC unroll 8
                for (int d = 0; d < 8; ++d)
                {
                    sfpi::dst_reg[out * rows] = c;
                    sfpi::dst_reg++;
                }
            },
            s, s, s, s);
#endif
    }

    inline void unary([[maybe_unused]] op o, [[maybe_unused]] std::uint32_t r,
        [[maybe_unused]] std::uint32_t a) noexcept
    {
#if defined(LLK_TRISC_MATH)
        sfpu_pass(
            [o](std::uint32_t a, std::uint32_t, std::uint32_t,
                std::uint32_t out) {
#pragma GCC unroll 0
                for (int d = 0; d < 8; ++d)
                {
                    sfpi::vFloat const x = sfpi::dst_reg[a * rows];
                    sfpi::dst_reg[out * rows] = eval(o, x, x);
                    sfpi::dst_reg++;
                }
            },
            a, a, a, r);
#endif
    }

    inline void binary([[maybe_unused]] op o, [[maybe_unused]] std::uint32_t r,
        [[maybe_unused]] std::uint32_t a,
        [[maybe_unused]] std::uint32_t b) noexcept
    {
#if defined(LLK_TRISC_MATH)
        sfpu_pass(
            [o](std::uint32_t a, std::uint32_t b, std::uint32_t,
                std::uint32_t out) {
#pragma GCC unroll 0
                for (int d = 0; d < 8; ++d)
                {
                    sfpi::vFloat const x = sfpi::dst_reg[a * rows];
                    sfpi::vFloat const y = sfpi::dst_reg[b * rows];
                    sfpi::dst_reg[out * rows] = eval(o, x, y);
                    sfpi::dst_reg++;
                }
            },
            a, b, b, r);
#endif
    }

    inline void binary_scalar([[maybe_unused]] op o,
        [[maybe_unused]] std::uint32_t r, [[maybe_unused]] std::uint32_t a,
        [[maybe_unused]] float s, [[maybe_unused]] bool reversed) noexcept
    {
#if defined(LLK_TRISC_MATH)
        sfpu_pass(
            [o, s, reversed](std::uint32_t a, std::uint32_t, std::uint32_t,
                std::uint32_t out) {
                sfpi::vFloat const c = s;
#pragma GCC unroll 0
                for (int d = 0; d < 8; ++d)
                {
                    sfpi::vFloat const x = sfpi::dst_reg[a * rows];
                    sfpi::dst_reg[out * rows] =
                        reversed ? eval(o, c, x) : eval(o, x, c);
                    sfpi::dst_reg++;
                }
            },
            a, a, a, r);
#endif
    }

    inline void select([[maybe_unused]] std::uint32_t r,
        [[maybe_unused]] std::uint32_t m, [[maybe_unused]] std::uint32_t t,
        [[maybe_unused]] std::uint32_t f) noexcept
    {
#if defined(LLK_TRISC_MATH)
        sfpu_pass(
            [](std::uint32_t m, std::uint32_t t, std::uint32_t f,
                std::uint32_t out) {
#pragma GCC unroll 0
                for (int d = 0; d < 8; ++d)
                {
                    sfpi::vFloat const msk = sfpi::dst_reg[m * rows];
                    sfpi::vFloat v = sfpi::dst_reg[f * rows];
                    v_if(msk != 0.0f)
                    {
                        v = sfpi::dst_reg[t * rows];
                    }
                    v_endif;
                    sfpi::dst_reg[out * rows] = v;
                    sfpi::dst_reg++;
                }
            },
            m, t, f, r);
#endif
    }

    inline void fma([[maybe_unused]] std::uint32_t r,
        [[maybe_unused]] std::uint32_t a, [[maybe_unused]] std::uint32_t b,
        [[maybe_unused]] std::uint32_t c) noexcept
    {
#if defined(LLK_TRISC_MATH)
        sfpu_pass(
            [](std::uint32_t a, std::uint32_t b, std::uint32_t c,
                std::uint32_t out) {
#pragma GCC unroll 0
                for (int d = 0; d < 8; ++d)
                {
                    sfpi::vFloat const x = sfpi::dst_reg[a * rows];
                    sfpi::vFloat const y = sfpi::dst_reg[b * rows];
                    sfpi::vFloat const z = sfpi::dst_reg[c * rows];
                    sfpi::dst_reg[out * rows] = x * y + z;    // SFPMAD
                    sfpi::dst_reg++;
                }
            },
            a, b, c, r);
#endif
    }

    ///////////////////////////////////////////////////////////////////////////
    // values from Dst into the control flow: TRISC1 reads Dst (mapped into
    // its address space at 0xffbd8000 on Blackhole, see chapter 13), and
    // gives the value to TRISC0 and TRISC2 through a mailbox in L1. The lane
    // to address mapping of a tile in FP32 mode is not worked out here.
    inline float broadcast_from_math([[maybe_unused]] float v) noexcept
    {
        auto* mb = reinterpret_cast<mailbox*>(mailbox_address);
        ++mailbox_seq;
#if defined(LLK_TRISC_MATH)
        mb->value = v;
        mb->seq = mailbox_seq;    // (a fence is needed here on the device)
        return v;
#else
        while (mb->seq != mailbox_seq)
        {
        }
        return mb->value;
#endif
    }

    inline float lane_get([[maybe_unused]] std::uint32_t s,
        [[maybe_unused]] std::size_t i) noexcept
    {
        float v = 0.0f;
#if defined(LLK_TRISC_MATH)
        // wait for the SFPU to finish writing Dst, then read
        TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::SFPU1);
        auto const* dst = reinterpret_cast<float const volatile*>(0xffbd8000);
        v = dst[s * 1024 + i];
#endif
        return broadcast_from_math(v);
    }

    inline void lane_set([[maybe_unused]] std::uint32_t s,
        [[maybe_unused]] std::size_t i, [[maybe_unused]] float v) noexcept
    {
#if defined(LLK_TRISC_MATH)
        auto* dst = reinterpret_cast<float volatile*>(0xffbd8000);
        dst[s * 1024 + i] = v;
#endif
    }

    // Reductions: lane by lane on TRISC1 in this prototype (1,024 reads of
    // Dst). An SFPU reduction (tt-metal's ckernel_sfpu_reduce.h) would first
    // reduce the 32 rows to one.
    template <typename F>
    inline float reduce_impl(
        [[maybe_unused]] std::uint32_t s, [[maybe_unused]] F f) noexcept
    {
        float r = 0.0f;
#if defined(LLK_TRISC_MATH)
        TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::SFPU1);
        auto const* dst = reinterpret_cast<float const volatile*>(0xffbd8000);
        r = dst[s * 1024];
        for (std::uint32_t i = 1; i != 1024; ++i)
            r = f(r, dst[s * 1024 + i]);
#endif
        return broadcast_from_math(r);
    }
    inline float reduce_sum(std::uint32_t s) noexcept
    {
        return reduce_impl(s, [](float a, float b) { return a + b; });
    }
    inline float reduce_min(std::uint32_t s) noexcept
    {
        return reduce_impl(s, [](float a, float b) { return b < a ? b : a; });
    }
    inline float reduce_max(std::uint32_t s) noexcept
    {
        return reduce_impl(s, [](float a, float b) { return a < b ? b : a; });
    }
    inline int find_first_set(std::uint32_t s) noexcept
    {
        for (std::size_t i = 0; i != 1024; ++i)
            if (lane_get(s, i) > 0.5f)    // mask lanes are 0 or 1
                return static_cast<int>(i);
        return -1;
    }
    inline int find_last_set(std::uint32_t s) noexcept
    {
        for (std::size_t i = 1024; i-- != 0;)
            if (lane_get(s, i) > 0.5f)    // mask lanes are 0 or 1
                return static_cast<int>(i);
        return -1;
    }
}    // namespace tensix::experimental::backend
