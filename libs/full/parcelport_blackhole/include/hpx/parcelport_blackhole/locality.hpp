//  Copyright (c) 2026 Christopher Taylor
//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/serialization.hpp>

#include <cstdint>
#include <ostream>

namespace hpx::parcelset::policies::blackhole {

    // The number of a node on the card (its rank), and the generation of the
    // run on it: the token of the run (see node_memory), which tells the runs
    // on a node apart. A run that ends leaves its locality behind (in the
    // others' AGAS caches, in parcels still on their way): with the
    // generation, nothing meant for it is taken for the next run on the same
    // node. Generation 0 stands for whichever run is there (the AGAS
    // locality, which is reached before its run is known).
    class locality
    {
    public:
        constexpr locality() noexcept = default;
        explicit constexpr locality(std::int32_t rank) noexcept
          : rank_(rank)
        {
        }
        constexpr locality(std::int32_t rank, std::uint64_t generation) noexcept
          : rank_(rank)
          , generation_(generation)
        {
        }

        [[nodiscard]] constexpr std::int32_t rank() const noexcept
        {
            return rank_;
        }

        [[nodiscard]] constexpr std::uint64_t generation() const noexcept
        {
            return generation_;
        }
        [[nodiscard]] static constexpr char const* type() noexcept
        {
            return "blackhole";
        }
        [[nodiscard]] explicit constexpr operator bool() const noexcept
        {
            return rank_ != -1;
        }

        void save(serialization::output_archive& ar) const
        {
            ar << rank_ << generation_;
        }
        void load(serialization::input_archive& ar)
        {
            ar >> rank_ >> generation_;
        }

    private:
        friend constexpr bool operator==(
            locality const& lhs, locality const& rhs) noexcept
        {
            // a run, not only a node: the connections and the queued parcels
            // of the parcelport are kept per run
            return lhs.rank_ == rhs.rank_ && lhs.generation_ == rhs.generation_;
        }
        friend constexpr bool operator<(
            locality const& lhs, locality const& rhs) noexcept
        {
            return lhs.rank_ < rhs.rank_ ||
                (lhs.rank_ == rhs.rank_ && lhs.generation_ < rhs.generation_);
        }
        friend std::ostream& operator<<(std::ostream& os, locality const& loc)
        {
            return os << loc.rank_ << ':' << loc.generation_;
        }

        std::int32_t rank_ = -1;
        std::uint64_t generation_ = 0;
    };
}    // namespace hpx::parcelset::policies::blackhole

#endif
