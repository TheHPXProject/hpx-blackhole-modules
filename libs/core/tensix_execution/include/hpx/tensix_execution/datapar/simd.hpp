//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The interface of std::experimental::simd
// (Parallelism TS v2), as TheHPXProject/rvv provides it, for a pack that is one
// 32x32 tile (1,024 floats) in the register file Dst of a Tensix core.
//
// What a pack is: the index of a tile slot in Dst. The values never live in
// the RISC-V processors; every operation is an instruction stream for the
// Tensix coprocessor (unpacker, SFPU, packer).
//
// Who runs this code: the same source is compiled three times, once for each
// compute processor (TRISC0 unpack, TRISC1 math, TRISC2 pack), selected by
// LLK_TRISC_UNPACK / LLK_TRISC_MATH / LLK_TRISC_PACK, exactly as tt-metal's
// compute kernels and tt-llk's tests are. All three run the same loop (see
// hpx/tensix_algorithms/datapar/) with the same control flow; each does its
// part of every pack operation:
//
//   operation          TRISC0 (unpack)        TRISC1 (math/SFPU)        TRISC2 (pack)
//   load (copy_from)   _llk_unpack_A_ to Dst  datacopy handshake        -
//   + - * / etc.       -                      SFPU pass over the tile   -
//   store (copy_to)    -                      -                         _llk_pack_ (deferred)
//   pack destroyed     slot free              slot free                 slot free
//   last pack gone     -                      dest section done         wait math, pack, done
//
// Without one of the three macros, a host backend runs the same operations on
// arrays, so that the loops can be tested on a normal computer.
//
// Only float is implemented. Control flow must not depend on lane values
// (no data-dependent branches in the operator), since only TRISC1 sees them;
// members that return lane values to the control flow (operator[], reduce,
// any_of, ...) need a broadcast from TRISC1 to the others and are marked
// EXPENSIVE.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

#if defined(LLK_TRISC_UNPACK) || defined(LLK_TRISC_MATH) ||                    \
    defined(LLK_TRISC_PACK)
#define TENSIX_SIMD_DEVICE 1
#endif

#define TENSIX_SIMD_INLINE inline __attribute__((always_inline))

namespace tensix::experimental {

    ///////////////////////////////////////////////////////////////////////////
    namespace simd_abi {

        // one tile of 32x32 values, held in a slot of Dst
        struct tile
        {
        };

        // one value, held by the RISC-V processors (TS v2 name)
        struct scalar
        {
        };

        template <typename T>
        inline constexpr int max_fixed_size = 1024;

        template <typename T>
        using compatible = tile;

        template <typename T>
        using native = tile;

        // only the two sizes the hardware has
        template <typename T, std::size_t N>
        using fixed_size = std::conditional_t<N == 1, scalar, tile>;
    }    // namespace simd_abi

    struct element_aligned_tag
    {
    };
    struct vector_aligned_tag
    {
    };
    template <std::size_t>
    struct overaligned_tag
    {
    };

    inline constexpr element_aligned_tag element_aligned{};
    inline constexpr vector_aligned_tag vector_aligned{};
    template <std::size_t N>
    inline constexpr overaligned_tag<N> overaligned{};

    template <typename T>
    struct is_abi_tag
      : std::bool_constant<std::is_same_v<T, simd_abi::tile> ||
            std::is_same_v<T, simd_abi::scalar>>
    {
    };
    template <typename T>
    inline constexpr bool is_abi_tag_v = is_abi_tag<T>::value;

    template <typename T>
    struct is_simd_flag_type : std::false_type
    {
    };
    template <>
    struct is_simd_flag_type<element_aligned_tag> : std::true_type
    {
    };
    template <>
    struct is_simd_flag_type<vector_aligned_tag> : std::true_type
    {
    };
    template <std::size_t N>
    struct is_simd_flag_type<overaligned_tag<N>> : std::true_type
    {
    };
    template <typename T>
    inline constexpr bool is_simd_flag_type_v = is_simd_flag_type<T>::value;

    // a tile is 32x32 values; the unpacker reads 4 faces of 16x16 values that
    // follow each other in memory, so any 1,024 contiguous values are a tile
    inline constexpr std::size_t tile_size = 1024;

    template <typename T, typename Abi = simd_abi::compatible<T>>
    struct simd_size
      : std::integral_constant<std::size_t,
            std::is_same_v<Abi, simd_abi::tile> ? tile_size : 1>
    {
    };
    template <typename T, typename Abi = simd_abi::compatible<T>>
    inline constexpr std::size_t simd_size_v = simd_size<T, Abi>::value;

    template <typename T, typename Abi = simd_abi::compatible<T>>
    class simd;
    template <typename T, typename Abi = simd_abi::compatible<T>>
    class simd_mask;

    template <typename T>
    using native_simd = simd<T, simd_abi::native<T>>;
    template <typename T, std::size_t N>
    using fixed_size_simd = simd<T, simd_abi::fixed_size<T, N>>;
    template <typename T>
    using native_simd_mask = simd_mask<T, simd_abi::native<T>>;

    template <typename T>
    struct is_simd : std::false_type
    {
    };
    template <typename T, typename Abi>
    struct is_simd<simd<T, Abi>> : std::true_type
    {
    };
    template <typename T>
    inline constexpr bool is_simd_v = is_simd<T>::value;

    template <typename T>
    struct is_simd_mask : std::false_type
    {
    };
    template <typename T, typename Abi>
    struct is_simd_mask<simd_mask<T, Abi>> : std::true_type
    {
    };
    template <typename T>
    inline constexpr bool is_simd_mask_v = is_simd_mask<T>::value;

    // The unpacker and packer take L1 addresses in units of 16 bytes, so this
    // is what vector_aligned means. The loops do up to 3 floats one by one
    // to reach it.
    template <typename T, typename U = typename T::value_type>
    struct memory_alignment
      : std::integral_constant<std::size_t,
            std::is_same_v<typename T::abi_type, simd_abi::tile> ? 16 :
                                                                   alignof(U)>
    {
    };
    template <typename T, typename U = typename T::value_type>
    inline constexpr std::size_t memory_alignment_v =
        memory_alignment<T, U>::value;

    ///////////////////////////////////////////////////////////////////////////
    // The operations of the SFPU on lanes, written once for sfpi::vFloat (on
    // TRISC1) and for float (on the host).
    enum class op : std::uint8_t
    {
        add,
        sub,
        mul,
        div,
        min,
        max,
        // comparisons give 1.0f or 0.0f
        lt,
        le,
        gt,
        ge,
        eq,
        ne,
        // masks are tiles of 1.0f / 0.0f
        land,
        lor,
        lxor,
        // unary
        neg,
        abs,
        sqrt,
        lnot,
        copy,
    };
}    // namespace tensix::experimental

#if defined(TENSIX_SIMD_DEVICE)
#include <hpx/tensix_execution/datapar/detail/device.hpp>
#else
#include <hpx/tensix_execution/datapar/detail/host.hpp>
#endif

namespace tensix::experimental {

    // the packs of one section can be stored this many times in all
    inline constexpr std::size_t max_stores_per_section = detail::max_pending;

    namespace detail {

        // RAII owner of one Dst slot. The slots are allocated in the same
        // order on all three processors, as they run the same control flow.
        class slot
        {
        public:
            TENSIX_SIMD_INLINE slot()
              : idx_(backend::acquire())
            {
            }
            TENSIX_SIMD_INLINE slot(slot&& rhs) noexcept
              : idx_(rhs.idx_)
            {
                rhs.idx_ = backend::invalid;
            }
            TENSIX_SIMD_INLINE slot& operator=(slot&& rhs) noexcept
            {
                std::swap(idx_, rhs.idx_);
                return *this;
            }
            slot(slot const&) = delete;
            slot& operator=(slot const&) = delete;
            TENSIX_SIMD_INLINE ~slot()
            {
                if (idx_ != backend::invalid)
                    backend::release(idx_);
            }
            TENSIX_SIMD_INLINE std::uint32_t get() const noexcept
            {
                return idx_;
            }

        private:
            std::uint32_t idx_;
        };
    }    // namespace detail

    ///////////////////////////////////////////////////////////////////////////
    // simd_mask: also a tile, of 1.0f and 0.0f. A mask of 1,024 lanes doesn't
    // fit into an integer, so there is no to_ullong / from_bits.
    template <typename T>
    class simd_mask<T, simd_abi::tile>
    {
        static_assert(std::is_same_v<T, float>, "prototype: float only");

    public:
        using value_type = bool;
        using simd_type = simd<T, simd_abi::tile>;
        using abi_type = simd_abi::tile;

        static constexpr std::size_t size() noexcept
        {
            return tile_size;
        }

        // broadcast
        TENSIX_SIMD_INLINE simd_mask(bool val = false) noexcept
        {
            backend::fill(s_.get(), val ? 1.0f : 0.0f);
        }
        TENSIX_SIMD_INLINE simd_mask(simd_mask const& rhs) noexcept
        {
            backend::unary(op::copy, s_.get(), rhs.s_.get());
        }
        simd_mask(simd_mask&&) noexcept = default;
        TENSIX_SIMD_INLINE simd_mask& operator=(simd_mask const& rhs) noexcept
        {
            backend::unary(op::copy, s_.get(), rhs.s_.get());
            return *this;
        }
        simd_mask& operator=(simd_mask&&) noexcept = default;

        // EXPENSIVE: a lane to the control flow, read by TRISC1 from Dst and
        // sent to the other two
        TENSIX_SIMD_INLINE bool operator[](std::size_t idx) const noexcept
        {
            return backend::lane_get(s_.get(), idx) > 0.5f;
        }
        // EXPENSIVE: TRISC1 writes one value into Dst
        TENSIX_SIMD_INLINE void set(std::size_t idx, bool val) noexcept
        {
            backend::lane_set(s_.get(), idx, val ? 1.0f : 0.0f);
        }

        TENSIX_SIMD_INLINE simd_mask operator!() const& noexcept
        {
            simd_mask r{uninitialized_tag{}};
            backend::unary(op::lnot, r.s_.get(), s_.get());
            return r;
        }
        TENSIX_SIMD_INLINE simd_mask operator!() && noexcept
        {
            backend::unary(op::lnot, s_.get(), s_.get());
            return std::move(*this);
        }
        friend TENSIX_SIMD_INLINE simd_mask operator&&(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return make(op::land, x, y);
        }
        friend TENSIX_SIMD_INLINE simd_mask operator||(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return make(op::lor, x, y);
        }
        friend TENSIX_SIMD_INLINE simd_mask operator&(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return make(op::land, x, y);
        }
        friend TENSIX_SIMD_INLINE simd_mask operator|(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return make(op::lor, x, y);
        }
        friend TENSIX_SIMD_INLINE simd_mask operator^(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return make(op::lxor, x, y);
        }
        friend TENSIX_SIMD_INLINE simd_mask operator==(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return make(op::eq, x, y);
        }
        friend TENSIX_SIMD_INLINE simd_mask operator!=(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return make(op::ne, x, y);
        }

        std::uint32_t native() const noexcept
        {
            return s_.get();
        }

    private:
        friend class simd<T, simd_abi::tile>;
        struct uninitialized_tag
        {
        };
        explicit simd_mask(uninitialized_tag) noexcept {}

        // takes a tile over that has ones and zeros
        TENSIX_SIMD_INLINE explicit simd_mask(detail::slot&& s) noexcept
          : s_(std::move(s))
        {
        }

        static TENSIX_SIMD_INLINE simd_mask make(
            op o, simd_mask const& x, simd_mask const& y) noexcept
        {
            simd_mask r{uninitialized_tag{}};
            backend::binary(o, r.s_.get(), x.s_.get(), y.s_.get());
            return r;
        }

        detail::slot s_;
    };

    ///////////////////////////////////////////////////////////////////////////
    template <typename T>
    class simd<T, simd_abi::tile>
    {
        static_assert(std::is_same_v<T, float>, "prototype: float only");

    public:
        using value_type = T;
        using abi_type = simd_abi::tile;
        using mask_type = simd_mask<T, simd_abi::tile>;

        static constexpr std::size_t size() noexcept
        {
            return tile_size;
        }

        // value-initialized: zeros. A slot is taken in any case.
        TENSIX_SIMD_INLINE simd() noexcept
        {
            backend::fill(s_.get(), T{});
        }

        // broadcast: SFPU writes the constant into all 32 rows of the slot
        TENSIX_SIMD_INLINE simd(T val) noexcept
        {
            backend::fill(s_.get(), val);
        }

        // 1 for the lanes of the mask that are set, 0 for the others: a mask
        // is such a tile, which is taken over
        TENSIX_SIMD_INLINE explicit simd(mask_type&& mask) noexcept
          : s_(std::move(mask.s_))
        {
        }

        // load constructor
        template <typename U, typename Flag,
            typename = std::enable_if_t<is_simd_flag_type_v<Flag>>>
        TENSIX_SIMD_INLINE simd(U const* ptr, Flag f) noexcept
        {
            copy_from(ptr, f);
        }

        // the first n elements, see copy_from_n
        template <typename U>
        TENSIX_SIMD_INLINE simd(
            U const* ptr, std::size_t n, vector_aligned_tag) noexcept
        {
            copy_from_n(ptr, n);
        }

        // a copy needs its own slot and an SFPU pass; a move takes the slot
        TENSIX_SIMD_INLINE simd(simd const& rhs) noexcept
        {
            backend::unary(op::copy, s_.get(), rhs.s_.get());
        }
        simd(simd&&) noexcept = default;
        TENSIX_SIMD_INLINE simd& operator=(simd const& rhs) noexcept
        {
            if (this != &rhs)
                backend::unary(op::copy, s_.get(), rhs.s_.get());
            return *this;
        }
        simd& operator=(simd&&) noexcept = default;

        // unpacker: L1 -> Dst. Needs 16-byte aligned addresses; element_aligned
        // that isn't is a precondition violation in this prototype (a staging
        // copy by a RISC-V processor would be needed).
        template <typename U, typename Flag>
        TENSIX_SIMD_INLINE void copy_from(U const* ptr, Flag) noexcept
        {
            static_assert(std::is_same_v<U, T>, "prototype: no conversions");
            backend::load(s_.get(), ptr);
        }

        // packer: Dst -> L1, deferred to the end of the dest section
        template <typename U, typename Flag>
        TENSIX_SIMD_INLINE void copy_to(U* ptr, Flag) const noexcept
        {
            static_assert(std::is_same_v<U, T>, "prototype: no conversions");
            backend::store(s_.get(), ptr);
        }

        // The first n elements (n <= size()), for the last tile of a range;
        // aligned as for vector_aligned. The other lanes are unspecified: on
        // the device the unpacker reads the whole tile, what follows the
        // range in L1 (see valid_lanes).
        template <typename U>
        TENSIX_SIMD_INLINE void copy_from_n(
            U const* ptr, std::size_t n) noexcept
        {
            static_assert(std::is_same_v<U, T>, "prototype: no conversions");
            backend::load_n(s_.get(), ptr, n);
        }

        // Stores the first n lanes (0 < n <= size()) to the first n elements
        // at ptr, and nothing after them. On the device the packer writes a
        // tile elsewhere, of which TRISC2 copies the n elements at the end of
        // the section: one such store in a section.
        template <typename U>
        TENSIX_SIMD_INLINE void copy_to_n(U* ptr, std::size_t n) const noexcept
        {
            static_assert(std::is_same_v<U, T>, "prototype: no conversions");
            if (n == size())
                backend::store(s_.get(), ptr);
            else
                backend::store_n(s_.get(), ptr, n);
        }

        // EXPENSIVE: one lane into the control flow of all three processors
        TENSIX_SIMD_INLINE T operator[](std::size_t idx) const noexcept
        {
            return backend::lane_get(s_.get(), idx);
        }
        TENSIX_SIMD_INLINE T get(std::size_t idx) const noexcept
        {
            return backend::lane_get(s_.get(), idx);
        }
        // EXPENSIVE: TRISC1 writes one value into Dst
        TENSIX_SIMD_INLINE void set(std::size_t idx, T val) noexcept
        {
            backend::lane_set(s_.get(), idx, val);
        }

        TENSIX_SIMD_INLINE simd operator+() const noexcept
        {
            return *this;
        }
        TENSIX_SIMD_INLINE simd operator-() const noexcept
        {
            return make_unary(op::neg, *this);
        }

        // binary operators. An rvalue operand gives its slot to the result,
        // so that 'a * x + b' needs no more slots than it has live values.
#define TENSIX_SIMD_BINARY(sym, o)                                             \
    friend TENSIX_SIMD_INLINE simd operator sym(                               \
        simd const& x, simd const& y) noexcept                                 \
    {                                                                          \
        return make_binary(o, x, y);                                           \
    }                                                                          \
    friend TENSIX_SIMD_INLINE simd operator sym(                               \
        simd&& x, simd const& y) noexcept                                      \
    {                                                                          \
        backend::binary(o, x.s_.get(), x.s_.get(), y.s_.get());                \
        return std::move(x);                                                   \
    }                                                                          \
    friend TENSIX_SIMD_INLINE simd operator sym(simd const& x, T y) noexcept   \
    {                                                                          \
        simd r{uninitialized_tag{}};                                           \
        backend::binary_scalar(o, r.s_.get(), x.s_.get(), y, false);           \
        return r;                                                              \
    }                                                                          \
    friend TENSIX_SIMD_INLINE simd operator sym(simd&& x, T y) noexcept        \
    {                                                                          \
        backend::binary_scalar(o, x.s_.get(), x.s_.get(), y, false);           \
        return std::move(x);                                                   \
    }                                                                          \
    friend TENSIX_SIMD_INLINE simd operator sym(T x, simd const& y) noexcept   \
    {                                                                          \
        simd r{uninitialized_tag{}};                                           \
        backend::binary_scalar(o, r.s_.get(), y.s_.get(), x, true);            \
        return r;                                                              \
    }                                                                          \
    friend TENSIX_SIMD_INLINE simd operator sym(T x, simd&& y) noexcept        \
    {                                                                          \
        backend::binary_scalar(o, y.s_.get(), y.s_.get(), x, true);            \
        return std::move(y);                                                   \
    }                                                                          \
    friend TENSIX_SIMD_INLINE simd& operator sym##=(                           \
        simd & x, simd const& y) noexcept                                      \
    {                                                                          \
        backend::binary(o, x.s_.get(), x.s_.get(), y.s_.get());                \
        return x;                                                              \
    }                                                                          \
    friend TENSIX_SIMD_INLINE simd& operator sym##=(simd & x, T y) noexcept    \
    {                                                                          \
        backend::binary_scalar(o, x.s_.get(), x.s_.get(), y, false);           \
        return x;                                                              \
    }

        TENSIX_SIMD_BINARY(+, op::add)
        TENSIX_SIMD_BINARY(-, op::sub)
        TENSIX_SIMD_BINARY(*, op::mul)
        TENSIX_SIMD_BINARY(/, op::div)
#undef TENSIX_SIMD_BINARY

        // comparisons: the result is a tile of 1.0f / 0.0f
#define TENSIX_SIMD_COMPARE(sym, o)                                            \
    friend TENSIX_SIMD_INLINE mask_type operator sym(                          \
        simd const& x, simd const& y) noexcept                                 \
    {                                                                          \
        mask_type r{typename mask_type::uninitialized_tag{}};                  \
        backend::binary(o, r.s_.get(), x.s_.get(), y.s_.get());                \
        return r;                                                              \
    }                                                                          \
    friend TENSIX_SIMD_INLINE mask_type operator sym(                          \
        simd const& x, T y) noexcept                                           \
    {                                                                          \
        mask_type r{typename mask_type::uninitialized_tag{}};                  \
        backend::binary_scalar(o, r.s_.get(), x.s_.get(), y, false);           \
        return r;                                                              \
    }                                                                          \
    /* a temporary operand gives its tile to the mask */                       \
    friend TENSIX_SIMD_INLINE mask_type operator sym(                          \
        simd&& x, simd const& y) noexcept                                      \
    {                                                                          \
        backend::binary(o, x.s_.get(), x.s_.get(), y.s_.get());                \
        return mask_type(std::move(x.s_));                                     \
    }                                                                          \
    friend TENSIX_SIMD_INLINE mask_type operator sym(                          \
        simd const& x, simd&& y) noexcept                                      \
    {                                                                          \
        backend::binary(o, y.s_.get(), x.s_.get(), y.s_.get());                \
        return mask_type(std::move(y.s_));                                     \
    }                                                                          \
    friend TENSIX_SIMD_INLINE mask_type operator sym(                          \
        simd&& x, simd&& y) noexcept                                           \
    {                                                                          \
        backend::binary(o, x.s_.get(), x.s_.get(), y.s_.get());                \
        return mask_type(std::move(x.s_));                                     \
    }                                                                          \
    friend TENSIX_SIMD_INLINE mask_type operator sym(simd&& x, T y) noexcept   \
    {                                                                          \
        backend::binary_scalar(o, x.s_.get(), x.s_.get(), y, false);           \
        return mask_type(std::move(x.s_));                                     \
    }                                                                          \
    /* scalar on the left: needed explicitly, C++20 would otherwise try the */ \
    /* rewritten x == y, which must return bool (HPX's compare_to does */      \
    /* value == pack) */                                                       \
    friend TENSIX_SIMD_INLINE mask_type operator sym(                          \
        T x, simd const& y) noexcept                                           \
    {                                                                          \
        mask_type r{typename mask_type::uninitialized_tag{}};                  \
        backend::binary_scalar(o, r.s_.get(), y.s_.get(), x, true);            \
        return r;                                                              \
    }

        TENSIX_SIMD_COMPARE(==, op::eq)
        TENSIX_SIMD_COMPARE(!=, op::ne)
        TENSIX_SIMD_COMPARE(<, op::lt)
        TENSIX_SIMD_COMPARE(<=, op::le)
        TENSIX_SIMD_COMPARE(>, op::gt)
        TENSIX_SIMD_COMPARE(>=, op::ge)
#undef TENSIX_SIMD_COMPARE

        // lane indices 0..1023 in memory order: on the device an unpack of a
        // constant tile kept in L1 (4 KB)
        static TENSIX_SIMD_INLINE simd iota() noexcept
        {
            simd r{uninitialized_tag{}};
            backend::iota(r.s_.get());
            return r;
        }

        std::uint32_t native() const noexcept
        {
            return s_.get();
        }

        // implementation details used by the free functions
        struct uninitialized_tag
        {
        };
        explicit simd(uninitialized_tag) noexcept {}

        static TENSIX_SIMD_INLINE simd make_unary(op o, simd const& x) noexcept
        {
            simd r{uninitialized_tag{}};
            backend::unary(o, r.s_.get(), x.s_.get());
            return r;
        }
        static TENSIX_SIMD_INLINE simd make_binary(
            op o, simd const& x, simd const& y) noexcept
        {
            simd r{uninitialized_tag{}};
            backend::binary(o, r.s_.get(), x.s_.get(), y.s_.get());
            return r;
        }

    private:
        detail::slot s_;
    };

    ///////////////////////////////////////////////////////////////////////////
    // A scalar pack: one value held by each of the three processors. Only
    // TRISC2 stores it to memory, after its pending tiles, so that the three
    // copies of the loop don't write an element three times. Values are
    // computed on all three; TRISC0's and TRISC1's are not used.
    template <typename T>
    class simd<T, simd_abi::scalar>
    {
    public:
        using value_type = T;
        using abi_type = simd_abi::scalar;
        using mask_type = simd_mask<T, simd_abi::scalar>;

        static constexpr std::size_t size() noexcept
        {
            return 1;
        }

        constexpr simd(T v = {}) noexcept
          : v_(v)
        {
        }
        explicit constexpr simd(mask_type mask) noexcept
          : v_(static_cast<bool>(mask) ? T(1) : T(0))
        {
        }
        template <typename U, typename Flag,
            typename = std::enable_if_t<is_simd_flag_type_v<Flag>>>
        simd(U const* p, Flag) noexcept
          : v_(*p)
        {
        }
        template <typename U, typename Flag,
            typename = std::enable_if_t<is_simd_flag_type_v<Flag>>>
        simd(U const* p, std::size_t, Flag) noexcept
          : v_(*p)
        {
        }
        template <typename U, typename Flag>
        void copy_from(U const* p, Flag) noexcept
        {
            v_ = *p;
        }
        template <typename U, typename Flag>
        void copy_to(U* p, Flag) const noexcept
        {
            backend::scalar_store(p, v_);
        }
        // the same, for the loops that take a tile and a scalar pack alike (n
        // is 1)
        template <typename U>
        void copy_from_n(U const* p, std::size_t) noexcept
        {
            v_ = *p;
        }
        template <typename U>
        void copy_to_n(U* p, std::size_t) const noexcept
        {
            backend::scalar_store(p, v_);
        }
        T operator[](std::size_t) const noexcept
        {
            return v_;
        }
        void set(std::size_t, T v) noexcept
        {
            v_ = v;
        }
        operator T() const noexcept
        {
            return v_;
        }

    private:
        T v_;
    };

    template <typename T>
    class simd_mask<T, simd_abi::scalar>
    {
    public:
        using value_type = bool;
        using simd_type = simd<T, simd_abi::scalar>;
        using abi_type = simd_abi::scalar;
        static constexpr std::size_t size() noexcept
        {
            return 1;
        }
        constexpr simd_mask(bool b = false) noexcept
          : b_(b)
        {
        }
        bool operator[](std::size_t) const noexcept
        {
            return b_;
        }
        operator bool() const noexcept
        {
            return b_;
        }

    private:
        bool b_;
    };

    template <typename T>
    constexpr simd_mask<T, simd_abi::scalar> operator!(
        simd_mask<T, simd_abi::scalar> m) noexcept
    {
        return !static_cast<bool>(m);
    }

    // the operators of a scalar pack: plain arithmetic on each processor
#define TENSIX_SIMD_SCALAR_BINARY(sym)                                         \
    template <typename T>                                                      \
    simd<T, simd_abi::scalar> operator sym(                                    \
        simd<T, simd_abi::scalar> x, simd<T, simd_abi::scalar> y) noexcept     \
    {                                                                          \
        return T(x) sym T(y);                                                  \
    }                                                                          \
    template <typename T>                                                      \
    simd<T, simd_abi::scalar> operator sym(                                    \
        simd<T, simd_abi::scalar> x, T y) noexcept                             \
    {                                                                          \
        return T(x) sym y;                                                     \
    }                                                                          \
    template <typename T>                                                      \
    simd<T, simd_abi::scalar> operator sym(                                    \
        T x, simd<T, simd_abi::scalar> y) noexcept                             \
    {                                                                          \
        return x sym T(y);                                                     \
    }                                                                          \
    template <typename T>                                                      \
    simd<T, simd_abi::scalar>& operator sym##=(                                \
        simd<T, simd_abi::scalar>& x, simd<T, simd_abi::scalar> y) noexcept    \
    {                                                                          \
        return x = x sym y;                                                    \
    }                                                                          \
    template <typename T>                                                      \
    simd<T, simd_abi::scalar>& operator sym##=(                                \
        simd<T, simd_abi::scalar>& x, T y) noexcept                            \
    {                                                                          \
        return x = x sym y;                                                    \
    }
    TENSIX_SIMD_SCALAR_BINARY(+)
    TENSIX_SIMD_SCALAR_BINARY(-)
    TENSIX_SIMD_SCALAR_BINARY(*)
    TENSIX_SIMD_SCALAR_BINARY(/)
#undef TENSIX_SIMD_SCALAR_BINARY

    // (the function objects: -Wfloat-equal warns about == here)
#define TENSIX_SIMD_SCALAR_COMPARE(sym, function)                              \
    template <typename T>                                                      \
    simd_mask<T, simd_abi::scalar> operator sym(                               \
        simd<T, simd_abi::scalar> x, simd<T, simd_abi::scalar> y) noexcept     \
    {                                                                          \
        return function<>()(T(x), T(y));                                       \
    }                                                                          \
    template <typename T>                                                      \
    simd_mask<T, simd_abi::scalar> operator sym(                               \
        simd<T, simd_abi::scalar> x, T y) noexcept                             \
    {                                                                          \
        return function<>()(T(x), y);                                          \
    }
    TENSIX_SIMD_SCALAR_COMPARE(<, std::less)
    TENSIX_SIMD_SCALAR_COMPARE(<=, std::less_equal)
    TENSIX_SIMD_SCALAR_COMPARE(>, std::greater)
    TENSIX_SIMD_SCALAR_COMPARE(>=, std::greater_equal)
    TENSIX_SIMD_SCALAR_COMPARE(==, std::equal_to)
    TENSIX_SIMD_SCALAR_COMPARE(!=, std::not_equal_to)
#undef TENSIX_SIMD_SCALAR_COMPARE

    template <typename T>
    simd<T, simd_abi::scalar> operator-(simd<T, simd_abi::scalar> x) noexcept
    {
        return -T(x);
    }
    template <typename T>
    simd<T, simd_abi::scalar>(min)(
        simd<T, simd_abi::scalar> x, simd<T, simd_abi::scalar> y) noexcept
    {
        return T(y) < T(x) ? y : x;
    }
    template <typename T>
    simd<T, simd_abi::scalar>(max)(
        simd<T, simd_abi::scalar> x, simd<T, simd_abi::scalar> y) noexcept
    {
        return T(x) < T(y) ? y : x;
    }
    template <typename T>
    simd<T, simd_abi::scalar> choose(simd_mask<T, simd_abi::scalar> m,
        simd<T, simd_abi::scalar> t, simd<T, simd_abi::scalar> f) noexcept
    {
        return m ? t : f;
    }
    template <typename T>
    T reduce(simd<T, simd_abi::scalar> x) noexcept
    {
        return T(x);
    }
    template <typename T, typename Op>
    T reduce(simd<T, simd_abi::scalar> x, Op) noexcept
    {
        return T(x);
    }

    ///////////////////////////////////////////////////////////////////////////
    // reductions of one-lane masks (the scalar prologue and remainder): cheap
    template <typename T>
    constexpr int popcount(simd_mask<T, simd_abi::scalar> m) noexcept
    {
        return static_cast<bool>(m) ? 1 : 0;
    }
    template <typename T>
    constexpr bool any_of(simd_mask<T, simd_abi::scalar> m) noexcept
    {
        return static_cast<bool>(m);
    }
    template <typename T>
    constexpr bool all_of(simd_mask<T, simd_abi::scalar> m) noexcept
    {
        return static_cast<bool>(m);
    }
    template <typename T>
    constexpr bool none_of(simd_mask<T, simd_abi::scalar> m) noexcept
    {
        return !static_cast<bool>(m);
    }
    template <typename T>
    constexpr bool some_of(simd_mask<T, simd_abi::scalar>) noexcept
    {
        return false;
    }
    template <typename T>
    constexpr int find_first_set(simd_mask<T, simd_abi::scalar>) noexcept
    {
        return 0;
    }
    template <typename T>
    constexpr int find_last_set(simd_mask<T, simd_abi::scalar>) noexcept
    {
        return 0;
    }
    // TS v2 also takes plain bool for the scalar overloads of the reductions
    constexpr int popcount(bool b) noexcept
    {
        return b ? 1 : 0;
    }
    constexpr bool any_of(bool b) noexcept
    {
        return b;
    }
    constexpr bool all_of(bool b) noexcept
    {
        return b;
    }
    constexpr bool none_of(bool b) noexcept
    {
        return !b;
    }
    constexpr bool some_of(bool) noexcept
    {
        return false;
    }
    constexpr int find_first_set(bool) noexcept
    {
        return 0;
    }
    constexpr int find_last_set(bool) noexcept
    {
        return 0;
    }

    ///////////////////////////////////////////////////////////////////////////
    // Reductions of masks: all EXPENSIVE. The SFPU reduces a copy of the tile,
    // which needs one more slot of Dst while it runs, then TRISC1 reads the
    // value and sends it to the other two. find_first_set and find_last_set:
    // TRISC1 reads the lanes one by one.
    template <typename T>
    TENSIX_SIMD_INLINE int popcount(
        simd_mask<T, simd_abi::tile> const& m) noexcept
    {
        return static_cast<int>(backend::reduce_sum(m.native()));
    }
    template <typename T>
    TENSIX_SIMD_INLINE bool any_of(
        simd_mask<T, simd_abi::tile> const& m) noexcept
    {
        return backend::reduce_max(m.native()) > 0.5f;
    }
    template <typename T>
    TENSIX_SIMD_INLINE bool all_of(
        simd_mask<T, simd_abi::tile> const& m) noexcept
    {
        return backend::reduce_min(m.native()) > 0.5f;
    }
    template <typename T>
    TENSIX_SIMD_INLINE bool none_of(
        simd_mask<T, simd_abi::tile> const& m) noexcept
    {
        return !any_of(m);
    }
    template <typename T>
    TENSIX_SIMD_INLINE bool some_of(
        simd_mask<T, simd_abi::tile> const& m) noexcept
    {
        return any_of(m) && !all_of(m);
    }
    // VERY EXPENSIVE: needs lane indices in tile order (see host.hpp)
    template <typename T>
    TENSIX_SIMD_INLINE int find_first_set(
        simd_mask<T, simd_abi::tile> const& m) noexcept
    {
        return backend::find_first_set(m.native());
    }
    template <typename T>
    TENSIX_SIMD_INLINE int find_last_set(
        simd_mask<T, simd_abi::tile> const& m) noexcept
    {
        return backend::find_last_set(m.native());
    }

    ///////////////////////////////////////////////////////////////////////////
    // The lanes of the first n elements of a tile loaded by copy_from_n: the
    // lane indices below n (n <= size())
    template <typename T>
    TENSIX_SIMD_INLINE simd_mask<T, simd_abi::tile> valid_lanes(
        std::size_t n) noexcept
    {
        return simd<T, simd_abi::tile>::iota() < static_cast<T>(n);
    }

    ///////////////////////////////////////////////////////////////////////////
    // selection: an SFPU pass with v_if on the mask
    template <typename T>
    TENSIX_SIMD_INLINE simd<T, simd_abi::tile> choose(
        simd_mask<T, simd_abi::tile> const& msk,
        simd<T, simd_abi::tile> const& t,
        simd<T, simd_abi::tile> const& f) noexcept
    {
        using V = simd<T, simd_abi::tile>;
        V r{typename V::uninitialized_tag{}};
        backend::select(r.native(), msk.native(), t.native(), f.native());
        return r;
    }

    // The lanes of x below n and those of others from n on, and the lanes of
    // m below n: for the last tile of a range, loaded by copy_from_n (see
    // valid_lanes). Out of line, so that the loops of all algorithms share
    // them: a compute processor has 32 KB for its code.
    template <typename T>
    __attribute__((noinline)) simd<T, simd_abi::tile> choose_first_lanes(
        std::size_t n, simd<T, simd_abi::tile> const& x,
        simd<T, simd_abi::tile> const& others) noexcept
    {
        auto const valid = valid_lanes<T>(n);
        return choose(valid, x, others);
    }
    template <typename T>
    __attribute__((noinline)) simd_mask<T, simd_abi::tile> first_lanes_of(
        simd_mask<T, simd_abi::tile> const& m, std::size_t n) noexcept
    {
        auto const valid = valid_lanes<T>(n);
        return m && valid;
    }

    template <typename T>
    TENSIX_SIMD_INLINE void mask_assign(simd_mask<T, simd_abi::tile> const& msk,
        simd<T, simd_abi::tile>& v, simd<T, simd_abi::tile> const& val) noexcept
    {
        backend::select(v.native(), msk.native(), val.native(), v.native());
    }

    // where-expressions of the TS: where(m, v) = x; where(m, v) += x; ...
    template <typename T>
    class where_expression
    {
        using V = simd<T, simd_abi::tile>;
        using M = simd_mask<T, simd_abi::tile>;

    public:
        where_expression(M const& m, V& v) noexcept
          : m_(m)
          , v_(v)
        {
        }
        TENSIX_SIMD_INLINE void operator=(V const& x) && noexcept
        {
            mask_assign(m_, v_, x);
        }
        TENSIX_SIMD_INLINE void operator+=(V const& x) && noexcept
        {
            mask_assign(m_, v_, v_ + x);
        }
        TENSIX_SIMD_INLINE void operator-=(V const& x) && noexcept
        {
            mask_assign(m_, v_, v_ - x);
        }
        TENSIX_SIMD_INLINE void operator*=(V const& x) && noexcept
        {
            mask_assign(m_, v_, v_ * x);
        }
        TENSIX_SIMD_INLINE void operator/=(V const& x) && noexcept
        {
            mask_assign(m_, v_, v_ / x);
        }
        // masked load: an unpack into a temporary, then a select
        template <typename U, typename Flag>
        TENSIX_SIMD_INLINE void copy_from(U const* p, Flag f) && noexcept
        {
            mask_assign(m_, v_, V(p, f));
        }

    private:
        M const& m_;
        V& v_;
    };

    template <typename T>
    TENSIX_SIMD_INLINE where_expression<T> where(
        simd_mask<T, simd_abi::tile> const& m,
        simd<T, simd_abi::tile>& v) noexcept
    {
        return {m, v};
    }

    ///////////////////////////////////////////////////////////////////////////
    // math
    template <typename T>
    TENSIX_SIMD_INLINE simd<T, simd_abi::tile>(min)(
        simd<T, simd_abi::tile> const& x,
        simd<T, simd_abi::tile> const& y) noexcept
    {
        return simd<T, simd_abi::tile>::make_binary(op::min, x, y);
    }
    template <typename T>
    TENSIX_SIMD_INLINE simd<T, simd_abi::tile>(max)(
        simd<T, simd_abi::tile> const& x,
        simd<T, simd_abi::tile> const& y) noexcept
    {
        return simd<T, simd_abi::tile>::make_binary(op::max, x, y);
    }
    template <typename T>
    TENSIX_SIMD_INLINE
        std::pair<simd<T, simd_abi::tile>, simd<T, simd_abi::tile>>
        minmax(simd<T, simd_abi::tile> const& x,
            simd<T, simd_abi::tile> const& y) noexcept
    {
        return {(min) (x, y), (max) (x, y)};
    }
    template <typename T>
    TENSIX_SIMD_INLINE simd<T, simd_abi::tile> clamp(
        simd<T, simd_abi::tile> const& v, simd<T, simd_abi::tile> const& lo,
        simd<T, simd_abi::tile> const& hi) noexcept
    {
        return (min) ((max) (v, lo), hi);
    }
    template <typename T>
    TENSIX_SIMD_INLINE simd<T, simd_abi::tile> abs(
        simd<T, simd_abi::tile> const& x) noexcept
    {
        return simd<T, simd_abi::tile>::make_unary(op::abs, x);
    }
    template <typename T>
    TENSIX_SIMD_INLINE simd<T, simd_abi::tile> sqrt(
        simd<T, simd_abi::tile> const& x) noexcept
    {
        return simd<T, simd_abi::tile>::make_unary(op::sqrt, x);
    }
    // fused: one SFPU pass with a multiply-add (SFPMAD) per row
    template <typename T>
    TENSIX_SIMD_INLINE simd<T, simd_abi::tile> fma(
        simd<T, simd_abi::tile> const& a, simd<T, simd_abi::tile> const& b,
        simd<T, simd_abi::tile> const& c) noexcept
    {
        using V = simd<T, simd_abi::tile>;
        V r{typename V::uninitialized_tag{}};
        backend::fma(r.native(), a.native(), b.native(), c.native());
        return r;
    }

    ///////////////////////////////////////////////////////////////////////////
    // The smaller and the larger of two values or, lane by lane, of two packs,
    // for reduce (HPX's datapar_minimum and datapar_maximum).
    struct minimum
    {
        template <typename T>
        constexpr T operator()(T const& a, T const& b) const noexcept
        {
            if constexpr (std::is_arithmetic_v<T>)
                return b < a ? b : a;
            else
                return (min) (a, b);
        }
    };

    struct maximum
    {
        template <typename T>
        constexpr T operator()(T const& a, T const& b) const noexcept
        {
            if constexpr (std::is_arithmetic_v<T>)
                return a < b ? b : a;
            else
                return (max) (a, b);
        }
    };

    // The function to call with packs of T in place of op: the function objects
    // of the standard library for one type, std::plus<T> for example, take only
    // values, those for any type take packs too.
    template <typename Op, typename T>
    struct pack_operation_type
    {
        using type = Op;
    };
#define TENSIX_SIMD_PACK_OPERATION(name)                                       \
    template <typename T>                                                      \
    struct pack_operation_type<name<T>, T>                                     \
    {                                                                          \
        using type = name<>;                                                   \
    };
    TENSIX_SIMD_PACK_OPERATION(std::plus)
    TENSIX_SIMD_PACK_OPERATION(std::minus)
    TENSIX_SIMD_PACK_OPERATION(std::multiplies)
    TENSIX_SIMD_PACK_OPERATION(std::divides)
    TENSIX_SIMD_PACK_OPERATION(std::equal_to)
    TENSIX_SIMD_PACK_OPERATION(std::not_equal_to)
    TENSIX_SIMD_PACK_OPERATION(std::less)
    TENSIX_SIMD_PACK_OPERATION(std::less_equal)
    TENSIX_SIMD_PACK_OPERATION(std::greater)
    TENSIX_SIMD_PACK_OPERATION(std::greater_equal)
#undef TENSIX_SIMD_PACK_OPERATION

    template <typename T, typename Op>
    constexpr auto pack_operation(Op const& op)
    {
        using type = typename pack_operation_type<Op, T>::type;
        if constexpr (std::is_same_v<type, Op>)
            return op;
        else
            return type{};
    }

    ///////////////////////////////////////////////////////////////////////////
    // reductions of values: EXPENSIVE, see popcount
    template <typename T, typename Op = std::plus<>>
    TENSIX_SIMD_INLINE T reduce(
        simd<T, simd_abi::tile> const& x, Op op = {}) noexcept
    {
        // the operations that have a kernel: the SFPU reduces a copy of the tile
        if constexpr (std::is_same_v<Op, std::plus<>> ||
            std::is_same_v<Op, std::plus<T>>)
        {
            return backend::reduce_sum(x.native());
        }
        else if constexpr (std::is_same_v<Op, std::multiplies<>> ||
            std::is_same_v<Op, std::multiplies<T>>)
        {
            return backend::reduce_product(x.native());
        }
        else if constexpr (std::is_same_v<Op, minimum>)
        {
            return backend::reduce_min(x.native());
        }
        else if constexpr (std::is_same_v<Op, maximum>)
        {
            return backend::reduce_max(x.native());
        }
        else
        {
#if defined(TENSIX_SIMD_DEBUG_REDUCE)
            __builtin_printf("reduce op: %s\n", __PRETTY_FUNCTION__);
#endif
            // any other operation: VERY EXPENSIVE, lane by lane, 1,023 calls
            // of op on all three processors after one broadcast of the tile
            T r = x[0];
            for (std::size_t i = 1; i != tile_size; ++i)
                r = op(r, x[i]);
            return r;
        }
    }
    // The operations for which the SFPU reduces a tile, and the value that
    // leaves the others alone
    template <typename Op, typename T>
    inline constexpr bool has_reduce_kernel_v =
        std::is_same_v<Op, std::plus<>> || std::is_same_v<Op, std::plus<T>> ||
        std::is_same_v<Op, std::multiplies<>> ||
        std::is_same_v<Op, std::multiplies<T>> || std::is_same_v<Op, minimum> ||
        std::is_same_v<Op, maximum>;

    template <typename T, typename Op>
    constexpr T reduce_identity() noexcept
    {
        static_assert(has_reduce_kernel_v<Op, T>);
        if constexpr (std::is_same_v<Op, minimum>)
            return std::numeric_limits<T>::infinity();
        else if constexpr (std::is_same_v<Op, maximum>)
            return -std::numeric_limits<T>::infinity();
        else if constexpr (std::is_same_v<Op, std::multiplies<>> ||
            std::is_same_v<Op, std::multiplies<T>>)
            return T(1);
        else
            return T(0);
    }

    // The first n lanes (0 < n <= size()), of a tile loaded by copy_from_n:
    // the other lanes take the identity of op first. Only for the operations
    // that have a kernel: any other one is cheaper on the elements themselves.
    template <typename T, typename Op>
    TENSIX_SIMD_INLINE T reduce_lanes(
        simd<T, simd_abi::tile> const& x, std::size_t n, Op op) noexcept
    {
        static_assert(has_reduce_kernel_v<Op, T>,
            "reduce_lanes: only for the operations that have a kernel");
        if (n == tile_size)
            return tensix::experimental::reduce(x, op);

        // the identity dies before the reduction, which needs a slot for its
        // copy of the tile
        auto const chosen = choose_first_lanes(
            n, x, simd<T, simd_abi::tile>(reduce_identity<T, Op>()));
        return tensix::experimental::reduce(chosen, op);
    }

    template <typename T>
    TENSIX_SIMD_INLINE T hmin(simd<T, simd_abi::tile> const& x) noexcept
    {
        return backend::reduce_min(x.native());
    }
    template <typename T>
    TENSIX_SIMD_INLINE T hmax(simd<T, simd_abi::tile> const& x) noexcept
    {
        return backend::reduce_max(x.native());
    }

    // Declared as std::experimental::simd has them; using them on tiles is a
    // compile-time error (see below).
    namespace detail {
        template <typename T>
        inline constexpr bool unsupported = false;
    }
    template <typename T, typename Abi>
    simd<T, Abi> reverse(simd<T, Abi> const& x) noexcept
    {
        static_assert(detail::unsupported<T>, "reverse: not on tiles");
        return x;
    }
    template <std::size_t G, typename T, typename Abi>
    simd<T, Abi> swap_adjacent(simd<T, Abi> const& x) noexcept
    {
        static_assert(detail::unsupported<T>, "swap_adjacent: not on tiles");
        return x;
    }
    template <std::size_t G, typename T, typename Abi>
    simd<T, Abi> blend_adjacent(
        simd<T, Abi> const& x, simd<T, Abi> const&) noexcept
    {
        static_assert(detail::unsupported<T>, "blend_adjacent: not on tiles");
        return x;
    }
    template <typename T, typename Abi>
    simd<T, Abi> lower_half(simd<T, Abi> const& x, simd<T, Abi> const&) noexcept
    {
        static_assert(detail::unsupported<T>, "lower_half: not on tiles");
        return x;
    }

    // Not provided (lane permutations across the 4 faces and 64 rows of a
    // tile; the SFPU moves values only within 4-row groups, the alternatives
    // are a round trip through L1 or lane by lane on TRISC1):
    //   reverse, swap_adjacent, blend_adjacent, lower_half, upper_half,
    //   compress, compress_store, splice, inclusive_scan, exclusive_scan,
    //   interleave_*, select_*, gather, iota/index_series (possible, with a
    //   tile of lane indices in L1), to_ullong / from_bits (1,024 bits).
}    // namespace tensix::experimental
