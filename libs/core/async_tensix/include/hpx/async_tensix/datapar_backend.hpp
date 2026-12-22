//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/datapar_backend.hpp
///
/// The datapar backend that tensix_executor names, so that HPX's algorithms
/// with par_simd.on(exec) give it their vectorized chunks (see
/// tensix_algorithms/datapar_algorithms.hpp): their packs are the tiles of the
/// Tensix cores. The host never makes such a pack. HPX instantiates its own
/// loops with the elements as packs, but they don't run: tensix_executor runs
/// the loops of the Tensix cores instead. (simd.on(exec) runs on the host, as
/// every sequenced policy does: the executor never sees its loop.)
///
/// Needs HPX with datapar and with backends that executors can name
/// (hpx/execution/traits/policy_datapar_backend.hpp); without them,
/// HPX_TENSIX_HAVE_DATAPAR_BACKEND isn't defined and tensix_executor names no
/// backend.

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_DATAPAR) &&                                               \
    __has_include(<hpx/execution/traits/policy_datapar_backend.hpp>)
#define HPX_TENSIX_HAVE_DATAPAR_BACKEND

#include <hpx/execution/traits/policy_datapar_backend.hpp>
#include <hpx/execution/traits/vector_pack_backend.hpp>
#include <hpx/execution/traits/vector_pack_type.hpp>

#include <cstddef>
#include <type_traits>

namespace hpx::tensix::experimental {

    /// \brief The tag of the tiles of the Tensix cores as a datapar backend.
    HPX_CXX_CORE_EXPORT struct tile_backend
    {
    };
}    // namespace hpx::tensix::experimental

template <>
struct hpx::parallel::traits::is_datapar_backend<
    hpx::tensix::experimental::tile_backend> : std::true_type
{
};

template <>
struct hpx::parallel::traits::datapar_backend_traits<
    hpx::tensix::experimental::tile_backend>
{
    // The tiles reach the memory of a core with the unpacker and the packer,
    // not with the processor that HPX runs on: no shortcuts of the host.
    static constexpr bool has_fast_pack_operations = false;
    static constexpr bool has_fast_interleave = false;
    static constexpr bool has_bitonic_network = false;
    static constexpr bool fills_with_memset = false;

    // the value types of the tile pack's loops
    template <typename T>
    static constexpr bool has_packs_of = std::is_same_v<T, float>;

    template <typename T>
    static constexpr bool loads_value_type = has_packs_of<T>;

    template <typename T>
    static constexpr bool stores_value_type = has_packs_of<T>;
};

// The elements themselves, for HPX's loops, which tensix_executor replaces
template <typename T, std::size_t N, typename Abi>
struct hpx::parallel::traits::backend_vector_pack_type<
    hpx::tensix::experimental::tile_backend, T, N, Abi>
{
    using type = T;
};
#endif
