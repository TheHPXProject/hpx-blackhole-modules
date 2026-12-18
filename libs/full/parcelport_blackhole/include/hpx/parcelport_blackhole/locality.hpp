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

    // The number of a node on the card
    class locality
    {
    public:
        constexpr locality() noexcept = default;
        explicit constexpr locality(std::int32_t rank) noexcept
          : rank_(rank)
        {
        }

        [[nodiscard]] constexpr std::int32_t rank() const noexcept
        {
            return rank_;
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
            ar << rank_;
        }
        void load(serialization::input_archive& ar)
        {
            ar >> rank_;
        }

    private:
        friend constexpr bool operator==(
            locality const& lhs, locality const& rhs) noexcept
        {
            return lhs.rank_ == rhs.rank_;
        }
        friend constexpr bool operator<(
            locality const& lhs, locality const& rhs) noexcept
        {
            return lhs.rank_ < rhs.rank_;
        }
        friend std::ostream& operator<<(std::ostream& os, locality const& loc)
        {
            return os << loc.rank_;
        }

        std::int32_t rank_ = -1;
    };
}    // namespace hpx::parcelset::policies::blackhole

#endif
