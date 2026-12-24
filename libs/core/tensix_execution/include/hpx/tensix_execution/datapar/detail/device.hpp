//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Tensix backend of tensix::experimental::simd, built on Tenstorrent's
// kernels: tt-llk for the data movement, tt-metal's SFPU kernels (llk_api)
// for the arithmetic. Compiled once for each of the three compute processors;
// each implements its part of an operation and ignores the rest.
//
// The arithmetic calls the kernels of tt-metal's compute kernel API
// (api/compute/), with the arguments that API gives them, through the macros
// it uses itself (SFPU_BINARY_CALL and the others). The API's own headers
// need a tt-metal program around them (its circular buffers, DPRINT, the NoC),
// which a Tensix program of HPX doesn't have. The comments name the function
// of the API.
//
// Data formats: float in L1, FP32 in Dst (is_fp32_dest_acc_en), unpacked
// directly into Dst (unpack_to_dest) and packed from it: no FPU involved,
// the SFPU does all arithmetic, as in tt-llk's sfpu_binary_test.

#pragma once

#include <hpx/tensix_execution/datapar/detail/dst_slots.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>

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
// first: they declare functions that the headers of the kernels define
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_ternary_sfpu_macros.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

#include "ckernel_dest.h"
#include "ckernel_sfpu.h"
#include "ckernel_sfpu_abs.h"
#include "ckernel_sfpu_addcmul.h"
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_binary_comp.h"
#include "ckernel_sfpu_binary_max_min.h"
#include "ckernel_sfpu_binop_with_unary.h"
#include "ckernel_sfpu_copy_dest_values.h"
#include "ckernel_sfpu_fill.h"
#include "ckernel_sfpu_logical_not.h"
#include "ckernel_sfpu_negative.h"
#include "ckernel_sfpu_rdiv.h"
#include "ckernel_sfpu_reduce.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_tiled_prod.h"
#include "ckernel_sfpu_unary_comp.h"
#include "ckernel_sfpu_unary_max_min.h"
#include "ckernel_sfpu_where.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "sfpi.h"
#endif

#if defined(LLK_TRISC_PACK)
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

// Where the program keeps the tile of the lane indices (0 to 1023, in the order
// of memory, written once when it starts), and the tile through which a store
// of part of a tile goes (see store_n). Programs of async_tensix check that
// these are the addresses of its protocol (lane_index_address,
// partial_tile_address).
#if !defined(TENSIX_SIMD_LANE_INDEX_ADDRESS)
#define TENSIX_SIMD_LANE_INDEX_ADDRESS 0xB000
#endif
#if !defined(TENSIX_SIMD_PARTIAL_TILE_ADDRESS)
#define TENSIX_SIMD_PARTIAL_TILE_ADDRESS 0xC000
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
        _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, true,
            BroadcastType::NONE, false, PackMode::Default>(
            ckernel::DEFAULT_TENSOR_SHAPE, f32);
        // for reading Dst from the control flow (dst_address below)
        ckernel::configure_dest_access<ckernel::ThreadId::MathThreadId>(
            DataFormat::Float32);
#elif defined(LLK_TRISC_PACK)
        _llk_pack_hw_configure_<true, PackMode::Default>(
            f32, f32, TENSIX_SIMD_PACK_TILE_SIZE);
        // skips the strides, which the line above has set
        _llk_pack_init_<PackMode::Default, false, false, true>(
            f32, ckernel::FACE_R_DIM, ckernel::TILE_C_DIM, 4, 1, false);
        _llk_pack_dest_init_<dst_sync, true>();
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
    // the last one (keeps the code within the 32 KB a TRISC has for it)
    __attribute__((noinline)) inline void close_section() noexcept
    {
#if defined(LLK_TRISC_MATH)
        _llk_math_dest_section_done_<dst_sync, true>();
#elif defined(LLK_TRISC_PACK)
        _llk_packer_wait_for_math_done_();
        detail::pending_store const* partial = nullptr;
        for (std::uint32_t i = 0; i != detail::allocator.num_pending; ++i)
        {
            auto const& p = detail::allocator.pending[i];
            std::uintptr_t address =
                reinterpret_cast<std::uintptr_t>(p.address);
            if (p.count != 0)
            {
                partial = &p;
                address = TENSIX_SIMD_PARTIAL_TILE_ADDRESS;
            }
            _llk_pack_<dst_sync, true, PackMode::Default>(
                p.slot, L1_ADDRESS(address));
        }
        _llk_pack_dest_section_done_<dst_sync, true>();

        // part of a tile: once the packer has written the whole one, its first
        // elements are copied
        if (partial != nullptr)
        {
            ckernel::tensix_sync();
            ckernel::invalidate_data_cache();
            auto const* const from =
                reinterpret_cast<std::uint32_t const volatile*>(
                    TENSIX_SIMD_PARTIAL_TILE_ADDRESS);
            std::copy_n(from, partial->count,
                static_cast<std::uint32_t volatile*>(partial->address));
        }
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
        // the constant tile of the lane indices, which the program writes
        load(s, reinterpret_cast<float const*>(TENSIX_SIMD_LANE_INDEX_ADDRESS));
    }

    // The bits of float(i), without the conversion of the soft float: i is
    // below 2^24, so it is exact
    constexpr std::uint32_t float_bits_of(std::uint32_t i) noexcept
    {
        if (i == 0)
            return 0;
        std::uint32_t const e = std::bit_width(i) - 1;
        return ((127 + e) << 23) | ((i << (23 - e)) & 0x7fffff);
    }
    static_assert(float_bits_of(1) == 0x3f800000);
    static_assert(float_bits_of(3) == 0x40400000);
    static_assert(float_bits_of(1023) == 0x447fc000);

    // The tile that iota loads, written once by the program before its first
    // job (on one of the compute processors, the one that unpacks)
    inline void write_lane_indices() noexcept
    {
        auto* const lanes = reinterpret_cast<std::uint32_t volatile*>(
            TENSIX_SIMD_LANE_INDEX_ADDRESS);
        std::uint32_t i = 0;
        std::generate_n(lanes, 1024, [&i] { return float_bits_of(i++); });
        // the last write has arrived when it can be read back
        ckernel::store_blocking(lanes + 1023, float_bits_of(1023));
    }

    // The first n elements: the unpacker takes a whole tile, so the other
    // lanes have what follows them in L1, which must be memory of the core
    // (always, for the elements of the application: the programs of the
    // compute processors lie behind them).
    inline void load_n(std::uint32_t s, float const* p,
        [[maybe_unused]] std::size_t n) noexcept
    {
        load(s, p);
    }

    inline void store(std::uint32_t s, float* p) noexcept
    {
        // all three record it, so that the slot isn't reused before the
        // packer has taken it; only TRISC2 packs at the end of the section
        detail::add_store(s, p);
    }

    // the first n elements, see close_section
    inline void store_n(std::uint32_t s, float* p, std::size_t n) noexcept
    {
        detail::add_store(s, p, static_cast<std::uint32_t>(n));
    }

    inline void scalar_store(
        [[maybe_unused]] float* p, [[maybe_unused]] float v) noexcept
    {
#if defined(LLK_TRISC_PACK)
        *p = v;
#endif
    }

    ///////////////////////////////////////////////////////////////////////////
    // The SFPU. The kernels keep state between their initialization and their
    // call (constants, replay buffers), and the next kernel overwrites it:
    // every operation initializes its kernel first. The kernels for one tile
    // and those for a tile and a scalar work in place: the tile is copied
    // first if the result has a slot of its own.
    //
    // The operations are out of line: a TRISC has 32 KB for its program, and
    // each of them runs for hundreds of cycles.
#if defined(LLK_TRISC_MATH)
    inline constexpr bool approximate = false;
    inline constexpr bool fp32 = true;
    inline constexpr int iterations = 8;    // for each of the four faces
    inline constexpr int tile_iterations = 32;

// initialization without and with a function of the kernel
#define TENSIX_SIMD_UNARY_INIT(name)                                           \
    ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::name, fp32>()

#define TENSIX_SIMD_UNARY(fn, templates, slot, ...)                            \
    SFPU_UNARY_CALL(dst_sync, fp32, fn, templates, slot,                       \
        ckernel::VectorMode::RC, ##__VA_ARGS__)

#define TENSIX_SIMD_BINARY_TILES(fn, templates, a, b, r)                       \
    SFPU_BINARY_CALL(                                                          \
        dst_sync, fp32, fn, templates, a, b, r, ckernel::VectorMode::RC)

    // copy_dest_values
    [[gnu::noinline]] inline void copy_tile(
        std::uint32_t r, std::uint32_t a) noexcept
    {
        if (r == a)
            return;
        SFPU_BINARY_INIT_FN_NO_ARGS(
            unused, ckernel::sfpu::copy_dest_value_init);
        TENSIX_SIMD_BINARY_TILES(copy_dest_value,
            (DataFormat::Float32, approximate, iterations), a, r, 0);
    }

    // add_binary_tile, sub_binary_tile
    template <ckernel::BinaryOp Op>
    [[gnu::noinline]] inline void add_sub_tiles(
        std::uint32_t r, std::uint32_t a, std::uint32_t b) noexcept
    {
        SFPU_BINARY_INIT_FN(
            unused, ckernel::sfpu::sfpu_binary_init, (approximate, Op));
        TENSIX_SIMD_BINARY_TILES(calculate_sfpu_binary,
            (approximate, Op, iterations, fp32), a, b, r);
    }

    // mul_binary_tile
    [[gnu::noinline]] inline void mul_tiles(
        std::uint32_t r, std::uint32_t a, std::uint32_t b) noexcept
    {
        constexpr auto mul = ckernel::BinaryOp::MUL;
        SFPU_BINARY_INIT_FN(
            unused, ckernel::sfpu::sfpu_binary_init, (approximate, mul));
        TENSIX_SIMD_BINARY_TILES(calculate_sfpu_binary_mul,
            (approximate, mul, iterations, fp32), a, b, r);
    }

    // div_binary_tile
    [[gnu::noinline]] inline void div_tiles(
        std::uint32_t r, std::uint32_t a, std::uint32_t b) noexcept
    {
        constexpr auto div = ckernel::BinaryOp::DIV;
        SFPU_BINARY_INIT_FN(
            unused, ckernel::sfpu::sfpu_binary_init, (approximate, div));
        TENSIX_SIMD_BINARY_TILES(calculate_sfpu_binary_div,
            (approximate, div, iterations, fp32), a, b, r);
    }

    // binary_max_tile, binary_min_tile
    template <bool IsMax>
    [[gnu::noinline]] inline void max_min_tiles(
        std::uint32_t r, std::uint32_t a, std::uint32_t b) noexcept
    {
        SFPU_BINARY_INIT_FN(max, ckernel::sfpu::binary_max_min_init, (IsMax));
        TENSIX_SIMD_BINARY_TILES(
            calculate_binary_max_min, (IsMax, iterations), a, b, r);
    }

    // eq_binary_tile, ne_binary_tile, lt_binary_tile, ...: 1 or 0
    template <::SfpuType Op>
    [[gnu::noinline]] inline void compare_tiles(
        std::uint32_t r, std::uint32_t a, std::uint32_t b) noexcept
    {
        ckernel::llk_math_eltwise_binary_sfpu_init<Op>();
        TENSIX_SIMD_BINARY_TILES(
            calculate_binary_comp_fp32, (approximate, iterations, Op), a, b, r);
    }

    // add_unary_tile, sub_unary_tile, mul_unary_tile, rsub_unary_tile
    template <int Op>
    [[gnu::noinline]] inline void scalar_arithmetic(
        std::uint32_t r, float s) noexcept
    {
        TENSIX_SIMD_UNARY_INIT(unused);
        TENSIX_SIMD_UNARY(calculate_binop_with_scalar,
            (approximate, Op, iterations, fp32), r,
            std::bit_cast<std::uint32_t>(s));
    }

    // unary_max_tile, unary_min_tile
    template <bool IsMax>
    [[gnu::noinline]] inline void scalar_max_min(
        std::uint32_t r, float s) noexcept
    {
        SFPU_UNARY_INIT_FN(
            unary_max, ckernel::sfpu::unary_max_min_init, (IsMax));
        TENSIX_SIMD_UNARY(calculate_unary_max_min,
            (IsMax, approximate, iterations), r,
            std::bit_cast<std::uint32_t>(s));
    }

    // sfpu_reduce: reduces the tile in place, the result is element 0
    template <ckernel::PoolType Pool>
    inline void reduce_tile(std::uint32_t s) noexcept
    {
        SFPU_UNARY_INIT_FN_ARGS(reduce, ckernel::sfpu::init_reduce,
            (Pool, DataFormat::Float32, fp32), 1);
        SFPU_UNARY_CALL(dst_sync, fp32, calculate_reduce,
            (Pool, ckernel::ReduceDim::REDUCE_COL, DataFormat::Float32, fp32),
            s, ckernel::VectorMode::RC_custom, 1, 1);
        SFPU_UNARY_CALL(dst_sync, fp32, calculate_reduce,
            (Pool, ckernel::ReduceDim::REDUCE_ROW, DataFormat::Float32, fp32),
            s, ckernel::VectorMode::RC_custom, 1, 1);
    }

    // tiled_prod_tile: multiplies the 32 vectors of the tile in place, the
    // last one has the products of its lanes
    inline void multiply_vectors(std::uint32_t s) noexcept
    {
        TENSIX_SIMD_UNARY_INIT(tiled_prod);
        SFPU_UNARY_CALL(dst_sync, fp32, calculate_tiled_prod, (approximate), s,
            ckernel::VectorMode::RC_custom);
    }
#endif

    // fill_tile
    inline void fill(
        [[maybe_unused]] std::uint32_t s, [[maybe_unused]] float v) noexcept
    {
#if defined(LLK_TRISC_MATH)
        TENSIX_SIMD_UNARY_INIT(fill);
        TENSIX_SIMD_UNARY(_calculate_fill_, (approximate, iterations), s, v);
#endif
    }

    // no kernel for the operation: a compile-time error if a call remains
    [[gnu::error("the tile pack has no kernel for this operation")]] void
    unsupported_operation() noexcept;

    // The operation is a constant in every call, and only its kernel is wanted
    // in the program: the functions with a switch over it are always inlined.
    [[gnu::always_inline]] inline void unary([[maybe_unused]] op o,
        [[maybe_unused]] std::uint32_t r,
        [[maybe_unused]] std::uint32_t a) noexcept
    {
#if defined(LLK_TRISC_MATH)
        copy_tile(r, a);
        switch (o)
        {
        case op::neg:    // negative_tile
            TENSIX_SIMD_UNARY_INIT(negative);
            TENSIX_SIMD_UNARY(
                _calculate_negative_, (approximate, iterations), r);
            break;
        case op::abs:    // abs_tile
            TENSIX_SIMD_UNARY_INIT(abs);
            TENSIX_SIMD_UNARY(
                calculate_abs, (approximate, iterations, fp32), r);
            break;
        case op::sqrt:    // sqrt_tile
            SFPU_UNARY_INIT_FN(sqrt, ckernel::sfpu::sqrt_init, (approximate));
            TENSIX_SIMD_UNARY(
                calculate_sqrt, (approximate, iterations, fp32, false), r);
            break;
        case op::lnot:    // logical_not_tile
            TENSIX_SIMD_UNARY_INIT(logical_not_unary);
            TENSIX_SIMD_UNARY(calculate_logical_not,
                (approximate, InstrModLoadStore::DEFAULT, iterations), r);
            break;
        case op::copy:
            break;
        default:
            unsupported_operation();    // not an operation on one tile
        }
#endif
    }

    [[gnu::always_inline]] inline void binary([[maybe_unused]] op o,
        [[maybe_unused]] std::uint32_t r, [[maybe_unused]] std::uint32_t a,
        [[maybe_unused]] std::uint32_t b) noexcept
    {
#if defined(LLK_TRISC_MATH)
        switch (o)
        {
        case op::add:
            add_sub_tiles<ckernel::BinaryOp::ADD>(r, a, b);
            break;
        case op::sub:
            add_sub_tiles<ckernel::BinaryOp::SUB>(r, a, b);
            break;
        case op::mul:
        case op::land:    // masks are 0 or 1
            mul_tiles(r, a, b);
            break;
        case op::div:
            div_tiles(r, a, b);
            break;
        case op::min:
            max_min_tiles<false>(r, a, b);
            break;
        case op::max:
        case op::lor:
            max_min_tiles<true>(r, a, b);
            break;
        case op::lt:
            compare_tiles<::SfpuType::lt>(r, a, b);
            break;
        case op::le:
            compare_tiles<::SfpuType::le>(r, a, b);
            break;
        case op::gt:
            compare_tiles<::SfpuType::gt>(r, a, b);
            break;
        case op::ge:
            compare_tiles<::SfpuType::ge>(r, a, b);
            break;
        case op::eq:
            compare_tiles<::SfpuType::eq>(r, a, b);
            break;
        case op::ne:
        case op::lxor:
            compare_tiles<::SfpuType::ne>(r, a, b);
            break;
        default:
            unsupported_operation();    // not an operation on two tiles
        }
#endif
    }

    // a op s, or s op a if reversed
    [[gnu::always_inline]] inline void binary_scalar([[maybe_unused]] op o,
        [[maybe_unused]] std::uint32_t r, [[maybe_unused]] std::uint32_t a,
        [[maybe_unused]] float s, [[maybe_unused]] bool reversed) noexcept
    {
#if defined(LLK_TRISC_MATH)
        copy_tile(r, a);

// unary_eq_tile, unary_ne_tile, unary_lt_tile, ...: 1 or 0
#define TENSIX_SIMD_COMPARE_SCALAR(name)                                       \
    TENSIX_SIMD_UNARY_INIT(name);                                              \
    TENSIX_SIMD_UNARY(calculate_##name, (approximate, iterations), r,          \
        std::bit_cast<std::uint32_t>(s))

        if (reversed)    // s < a is a > s
        {
            o = o == op::lt ? op::gt :
                o == op::gt ? op::lt :
                o == op::le ? op::ge :
                o == op::ge ? op::le :
                              o;
        }
        switch (o)
        {
        case op::add:
            scalar_arithmetic<ckernel::sfpu::ADD>(r, s);
            break;
        case op::sub:
            if (reversed)
                scalar_arithmetic<ckernel::sfpu::RSUB>(r, s);
            else
                scalar_arithmetic<ckernel::sfpu::SUB>(r, s);
            break;
        case op::mul:
            scalar_arithmetic<ckernel::sfpu::MUL>(r, s);
            break;
        case op::div:
            if (reversed)    // rdiv_tile
            {
                SFPU_UNARY_INIT_FN(
                    rdiv, ckernel::sfpu::rdiv_init, (approximate));
                TENSIX_SIMD_UNARY(calculate_rdiv,
                    (approximate, fp32, ckernel::RoundingMode::None,
                        iterations),
                    r, std::bit_cast<std::uint32_t>(s));
            }
            else
            {
                // div_unary_tile, which takes the reciprocal
                scalar_arithmetic<ckernel::sfpu::DIV>(r, 1.0f / s);
            }
            break;
        case op::min:
            scalar_max_min<false>(r, s);
            break;
        case op::max:
            scalar_max_min<true>(r, s);
            break;
        case op::lt:
            TENSIX_SIMD_COMPARE_SCALAR(unary_lt);
            break;
        case op::le:
            TENSIX_SIMD_COMPARE_SCALAR(unary_le);
            break;
        case op::gt:
            TENSIX_SIMD_COMPARE_SCALAR(unary_gt);
            break;
        case op::ge:
            TENSIX_SIMD_COMPARE_SCALAR(unary_ge);
            break;
        case op::eq:
            TENSIX_SIMD_COMPARE_SCALAR(unary_eq);
            break;
        case op::ne:
            TENSIX_SIMD_COMPARE_SCALAR(unary_ne);
            break;
        default:
            unsupported_operation();    // not an operation on a tile and a scalar
        }
#undef TENSIX_SIMD_COMPARE_SCALAR
#endif
    }

    // where_tile: m ? t : f
    [[gnu::noinline]] inline void select([[maybe_unused]] std::uint32_t r,
        [[maybe_unused]] std::uint32_t m, [[maybe_unused]] std::uint32_t t,
        [[maybe_unused]] std::uint32_t f) noexcept
    {
#if defined(LLK_TRISC_MATH)
        SFPU_TERNARY_INIT_FN(where, ckernel::sfpu::_init_where_, (approximate));
        SFPU_TERNARY_CALL(dst_sync, fp32, _calculate_where_,
            (approximate, DataFormat::Float32, tile_iterations), m, t, f, r,
            ckernel::VectorMode::None);
#endif
    }

    // addcmul_tile: c + 1 * a * b (mac_tile has fixed slots)
    [[gnu::noinline]] inline void fma([[maybe_unused]] std::uint32_t r,
        [[maybe_unused]] std::uint32_t a, [[maybe_unused]] std::uint32_t b,
        [[maybe_unused]] std::uint32_t c) noexcept
    {
#if defined(LLK_TRISC_MATH)
        SFPU_TERNARY_INIT(addcmul);
        SFPU_TERNARY_CALL(dst_sync, fp32, calculate_addcmul,
            (approximate, fp32, DataFormat::Float32, tile_iterations), c, a, b,
            r, ckernel::VectorMode::None, std::bit_cast<std::uint32_t>(1.0f));
#endif
    }

#if defined(LLK_TRISC_MATH)
#undef TENSIX_SIMD_UNARY_INIT
#undef TENSIX_SIMD_UNARY
#undef TENSIX_SIMD_BINARY_TILES
#endif

    ///////////////////////////////////////////////////////////////////////////
    // values from Dst into the control flow: TRISC1 reads Dst, which is mapped
    // into its address space, and gives the value to TRISC0 and TRISC2 through
    // the mailboxes between the processors (reading one waits for the value)
    inline std::uint32_t broadcast_from_math(
        [[maybe_unused]] std::uint32_t v) noexcept
    {
#if defined(LLK_TRISC_MATH)
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
        return v;
#else
        return ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
#endif
    }

#if defined(LLK_TRISC_MATH)
    // The elements of a tile in Dst, in the order that they have in L1 (see
    // tt-llk's dbg_copy_dest_tile), after the instructions given so far have
    // finished. With SyncHalf the slots are those of the half that the open
    // section uses.
    inline float volatile* dst_address(std::uint32_t s) noexcept
    {
        ckernel::tensix_sync();
        std::uint32_t const first_slot =
            ckernel::dest_offset_id != 0 ? detail::dst_slots : 0;
        return reinterpret_cast<float volatile*>(RISCV_DEST_START_ADDR) +
            (first_slot + s) * 1024;
    }
#endif

    inline float lane_get([[maybe_unused]] std::uint32_t s,
        [[maybe_unused]] std::size_t i) noexcept
    {
        std::uint32_t v = 0;
#if defined(LLK_TRISC_MATH)
        v = std::bit_cast<std::uint32_t>(float(dst_address(s)[i]));
#endif
        return std::bit_cast<float>(broadcast_from_math(v));
    }

    inline void lane_set([[maybe_unused]] std::uint32_t s,
        [[maybe_unused]] std::size_t i, [[maybe_unused]] float v) noexcept
    {
#if defined(LLK_TRISC_MATH)
        dst_address(s)[i] = v;
        ckernel::tensix_sync();    // before the next instruction reads it
#endif
    }

    // Reductions: the SFPU reduces a copy of the tile, which needs a slot
    // while it runs. Out of line: the kernels take 2 to 3 KB.
#if defined(LLK_TRISC_MATH)
#define TENSIX_SIMD_REDUCE_TILE(pool, slot)                                    \
    reduce_tile<ckernel::PoolType::pool>(slot)
#define TENSIX_SIMD_COPY_TILE(to, from) copy_tile(to, from)
#else
#define TENSIX_SIMD_REDUCE_TILE(pool, slot) static_cast<void>(slot)
#define TENSIX_SIMD_COPY_TILE(to, from) static_cast<void>(from)
#endif

    __attribute__((noinline)) inline float reduce_sum(std::uint32_t s) noexcept
    {
        std::uint32_t const copy = acquire();
        TENSIX_SIMD_COPY_TILE(copy, s);
        TENSIX_SIMD_REDUCE_TILE(SUM, copy);
        float const r = lane_get(copy, 0);
        release(copy);
        return r;
    }
    __attribute__((noinline)) inline float reduce_min(std::uint32_t s) noexcept
    {
        std::uint32_t const copy = acquire();
        TENSIX_SIMD_COPY_TILE(copy, s);
        TENSIX_SIMD_REDUCE_TILE(MIN, copy);
        float const r = lane_get(copy, 0);
        release(copy);
        return r;
    }
    __attribute__((noinline)) inline float reduce_max(std::uint32_t s) noexcept
    {
        std::uint32_t const copy = acquire();
        TENSIX_SIMD_COPY_TILE(copy, s);
        TENSIX_SIMD_REDUCE_TILE(MAX, copy);
        float const r = lane_get(copy, 0);
        release(copy);
        return r;
    }

    __attribute__((noinline)) inline float reduce_product(
        std::uint32_t s) noexcept
    {
        std::uint32_t const copy = acquire();
        std::uint32_t r = 0;
#if defined(LLK_TRISC_MATH)
        copy_tile(copy, s);
        multiply_vectors(copy);

        // the last vector: the odd columns of the last four rows of the tile
        float const volatile* const row = dst_address(copy) + 1024 - 4 * 16;
        float product = 1.0f;
        for (std::size_t i = 1; i < 4 * 16; i += 2)
            product *= row[i];
        r = std::bit_cast<std::uint32_t>(product);
#else
        static_cast<void>(s);
#endif
        float const result = std::bit_cast<float>(broadcast_from_math(r));
        release(copy);
        return result;
    }
#undef TENSIX_SIMD_REDUCE_TILE
#undef TENSIX_SIMD_COPY_TILE

    // the first and the last lane of a mask that is set (lanes are 0 or 1),
    // -1 if there is none
    inline int find_first_set([[maybe_unused]] std::uint32_t s) noexcept
    {
        int r = -1;
#if defined(LLK_TRISC_MATH)
        float const volatile* const first = dst_address(s);
        float const volatile* const last = first + 1024;
        auto const it = std::find_if(
            first, last, [](float const volatile& v) { return v > 0.5f; });
        if (it != last)
            r = static_cast<int>(it - first);
#endif
        return static_cast<int>(
            broadcast_from_math(static_cast<std::uint32_t>(r)));
    }
    inline int find_last_set([[maybe_unused]] std::uint32_t s) noexcept
    {
        int r = -1;
#if defined(LLK_TRISC_MATH)
        float const volatile* const first = dst_address(s);
        auto const rfirst = std::make_reverse_iterator(first + 1024);
        auto const rlast = std::make_reverse_iterator(first);
        auto const it = std::find_if(
            rfirst, rlast, [](float const volatile& v) { return v > 0.5f; });
        r = static_cast<int>(rlast - it) - 1;
#endif
        return static_cast<int>(
            broadcast_from_math(static_cast<std::uint32_t>(r)));
    }
}    // namespace tensix::experimental::backend
