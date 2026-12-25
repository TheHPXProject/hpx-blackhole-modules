//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A parcel whose arguments need no preprocessing pass of the archive
// (hpx::traits::needs_preprocessing) is encoded once and sent right away by
// the Blackhole parcelport, with hpx.parcel.fast_path at its default. Arguments
// that don't say so keep the preprocessing pass. This sends 20 single parcels
// of each kind to another locality and counts the saves of their arguments:
// those of the first kind skip the pass unless their destination is busy,
// those of the second kind never do.
//
// With --files=<prefix> this runs without a card, as blackhole_remote_actions.

#include <hpx/config.hpp>

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/parcelset.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/serialization.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/parcelport_blackhole/node_memory.hpp>

#include <atomic>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <type_traits>

using hpx::parcelset::policies::blackhole::node_memory;

// counts the saves of a value on this locality: a parcel on the usual path
// saves it twice (the preprocessing pass first), on the fast path once
std::atomic<int> saves(0);
std::atomic<int> preprocessing_saves(0);

struct counted
{
    std::int32_t value = 0;

    template <typename Archive>
    void save(Archive& ar, unsigned) const
    {
        ++(ar.is_preprocessing() ? preprocessing_saves : saves);
        ar << value;
    }

    template <typename Archive>
    void load(Archive& ar, unsigned)
    {
        ar >> value;
    }

    HPX_SERIALIZATION_SPLIT_MEMBER()
};

// counted as well, but saving it never needs the preprocessing pass
struct counted_plain : counted
{
};

template <>
struct hpx::traits::needs_preprocessing<counted_plain> : std::false_type
{
};

std::int32_t add_counted(counted c, std::int32_t b)
{
    return c.value + b;
}
HPX_PLAIN_ACTION(add_counted, add_counted_action)

std::int32_t add_counted_plain(counted_plain c, std::int32_t b)
{
    return c.value + b;
}
HPX_PLAIN_ACTION(add_counted_plain, add_counted_plain_action)

#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
// the parcels sent with TCP so far
std::int64_t sent_with_tcp()
{
    return hpx::get_runtime_distributed()
        .get_parcel_handler()
        .get_parcel_send_count("tcp", false);
}
#endif

int hpx_main()
{
    HPX_TEST(node_memory::enabled());

    auto const remotes = hpx::find_remote_localities();
    HPX_TEST(!remotes.empty());
    if (remotes.empty())
    {
        return hpx::finalize();
    }
    hpx::id_type const there = remotes[0];

#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    std::int64_t const tcp = sent_with_tcp();
#endif

    // One parcel at a time, so the destination is mostly free. A parcel whose
    // destination is still busy with the previous send (its result can
    // arrive first) is queued and takes the usual path, so not all of them
    // take the fast path, but some must.
    for (std::int32_t i = 0; i != 20; ++i)
    {
        counted_plain c;
        c.value = i;
        HPX_TEST_EQ(
            hpx::async(add_counted_plain_action(), there, c, 1).get(), i + 1);
    }
    HPX_TEST_EQ(saves.load(), 20);
    HPX_TEST_LT(preprocessing_saves.load(), 20);

    saves = 0;
    preprocessing_saves = 0;
    for (std::int32_t i = 0; i != 20; ++i)
    {
        HPX_TEST_EQ(
            hpx::async(add_counted_action(), there, counted{i}, 1).get(),
            i + 1);
    }
    HPX_TEST_EQ(saves.load(), 20);
    HPX_TEST_EQ(preprocessing_saves.load(), 20);

#if defined(HPX_HAVE_PARCELPORT_COUNTERS)
    // TCP has started the localities, but the calls don't use it (without
    // the parcelport counters this can't be checked)
    HPX_TEST_LT(sent_with_tcp() - tcp, static_cast<std::int64_t>(40));
#else
    // say so instead of passing a check that measured nothing
    std::cout << "blackhole_fast_path: the check that the calls don't use "
                 "TCP needs HPX_WITH_PARCELPORT_COUNTERS=ON, skipped"
              << std::endl;
#endif

    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::init_params params;

    auto const add = [&](char const* name, std::string_view const value) {
        params.cfg.push_back(std::string("hpx.parcel.blackhole.") + name +
            "!=" + std::string(value));
    };

    // The numbers of the localities are those of the simulated nodes.
    std::string_view files, rank, nodes;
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
    }

    if (!files.empty())
    {
        add("device", files);
        add("rank", rank);
        add("nodes", nodes);
    }

    hpx::program_options::options_description desc;
    desc.add_options()("files", hpx::program_options::value<std::string>(),
        "use these files instead of the memory of the nodes");
    params.desc_cmdline = desc;

    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
