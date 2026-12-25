//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Each locality calls all others, with the Blackhole parcelport.
//
// With --files=<prefix> this runs without a card: the localities share files
// that take the place of the memory of the nodes. Without it, the parcelport is
// configured as for any other application, to run this on the card.

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/parcelset.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/parcelport_blackhole/node_memory.hpp>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

using hpx::parcelset::policies::blackhole::node_memory;

std::vector<std::uint32_t> increment(std::vector<std::uint32_t> values)
{
    for (std::uint32_t& value : values)
        ++value;
    return values;
}
HPX_PLAIN_ACTION(increment, increment_action)

// needs HPX_WITH_PARCELPORT_COUNTERS=ON
std::int64_t sent_with_tcp()
{
#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    return hpx::get_runtime_distributed()
        .get_parcel_handler()
        .get_parcel_send_count("tcp", false);
#else
    return 0;
#endif
}

// runs on each locality
void call_others()
{
    HPX_TEST(node_memory::enabled());

    std::int64_t const tcp = sent_with_tcp();
    std::int64_t calls = 0;

    // less and more than a page of a mailbox (64 kB), and more than all pages
    for (std::size_t const n : {0, 1, 1000, 20000, 1000000})
    {
        std::vector<std::uint32_t> values(n);
        std::iota(values.begin(), values.end(), hpx::get_locality_id());

        std::vector<hpx::future<std::vector<std::uint32_t>>> results;
        for (hpx::id_type const& id : hpx::find_remote_localities())
        {
            for (int i = 0; i != 20; ++i)
                results.push_back(hpx::async(increment_action(), id, values));
        }
        calls += static_cast<std::int64_t>(results.size());

        std::vector<std::uint32_t> const expected = increment(values);
        for (auto& result : results)
            HPX_TEST(result.get() == expected);
    }

    // TCP has started the localities, but the calls don't use it.
    HPX_TEST_LT(sent_with_tcp() - tcp, calls);
}
HPX_PLAIN_ACTION(call_others, call_others_action)

int hpx_main()
{
    HPX_TEST_LT(static_cast<std::size_t>(1), hpx::find_all_localities().size());

    // one after the other, and all at the same time
    for (hpx::id_type const& id : hpx::find_all_localities())
        hpx::async(call_others_action(), id).get();

    std::vector<hpx::future<void>> all;
    for (hpx::id_type const& id : hpx::find_all_localities())
        all.push_back(hpx::async(call_others_action(), id));
    for (auto& f : all)
        f.get();

    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::init_params params;

    auto const add = [&](char const* name, std::string_view const value) {
        params.cfg.push_back(std::string("hpx.parcel.blackhole.") + name +
            "!=" + std::string(value));
    };

    // The numbers of the localities are those of the simulated nodes. With
    // --host-peer the last locality is the host, the peer after the nodes.
    std::string_view files, rank, nodes;
    bool host_peer = false;
    for (int i = 1; i != argc; ++i)
    {
        std::string_view const arg = argv[i];
        auto const get = [&](std::string_view const option,
                             std::string_view& value) {
            if (arg.substr(0, option.size()) == option)
                value = arg.substr(option.size());
        };
        get("--files=", files);
        get("--hpx:node=", rank);
        get("--hpx:localities=", nodes);
        host_peer = host_peer || arg == "--host-peer";
    }

    if (!files.empty())
    {
        add("device", files);
        add("rank", rank);
        if (host_peer)
        {
            add("nodes", std::to_string(std::stoul(std::string(nodes)) - 1));
            add("host", "1");
        }
        else
        {
            add("nodes", nodes);
        }
    }

    hpx::program_options::options_description desc;
    desc.add_options()("files", hpx::program_options::value<std::string>(),
        "use these files instead of the memory of the nodes")(
        "host-peer", "with --files: the last locality takes part as the host");
    params.desc_cmdline = desc;

    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
