//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// device_memcpy: copies any number of bytes, and nothing behind them

#include <hpx/modules/testing.hpp>
#include <hpx/parcelport_blackhole/device_memcpy.hpp>

#include <cstddef>

int main()
{
    constexpr std::size_t size = 2048;
    alignas(8) unsigned char from[size];
    alignas(8) unsigned char to[size];

    for (std::size_t i = 0; i != size; ++i)
        from[i] = static_cast<unsigned char>(i % 251 + 1);

    for (std::size_t count = 0; count != size; ++count)
    {
        for (unsigned char& c : to)
            c = 0;
        hpx::parcelset::policies::blackhole::device_memcpy(to, from, count);

        bool equal = true;
        for (std::size_t i = 0; i != size; ++i)
            equal = equal && to[i] == (i < count ? from[i] : 0);
        HPX_TEST(equal);
    }

    return hpx::util::report_errors();
}
