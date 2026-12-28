//  Copyright (c) 2026 Christopher Taylor
//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/command_line_handling.hpp>
#include <hpx/modules/parcelport_mailbox.hpp>
#include <hpx/modules/parcelset_base.hpp>
#include <hpx/modules/plugin.hpp>
#include <hpx/modules/resource_partitioner.hpp>
#include <hpx/modules/runtime_configuration.hpp>
#include <hpx/parcelport_blackhole/mailbox_transport.hpp>
#include <hpx/plugin_factories/parcelport_factory.hpp>

#include <cstddef>

#include <hpx/config/warnings_prefix.hpp>

// Connects the nodes of a Tenstorrent Blackhole card with each other. Another
// parcelport has to start the application, and may connect more localities.
namespace hpx::parcelset {

    namespace policies::blackhole {
        class HPX_EXPORT parcelport;
    }    // namespace policies::blackhole

    template <>
    struct connection_handler_traits<policies::blackhole::parcelport>
      : policies::mailbox::connection_traits<
            policies::blackhole::mailbox_policy>
    {
        static constexpr char const* pool_name() noexcept
        {
            return "parcel-pool-blackhole";
        }
        static constexpr char const* pool_name_postfix() noexcept
        {
            return "-blackhole";
        }
    };

    namespace policies::blackhole {

        class HPX_EXPORT parcelport
          : public mailbox::parcelport_base<parcelport, mailbox_policy>
        {
            using base_type =
                mailbox::parcelport_base<parcelport, mailbox_policy>;
            using mailbox_array = mailbox_policy::mailbox_type;

            static constexpr std::size_t mtu = 65536;
            static constexpr std::size_t slots = 8;

        public:
            parcelport(util::runtime_configuration const& ini,
                threads::policies::callback_notifier const& notifier)
              : base_type(
                    ini, notifier, [&](std::size_t num_pes, std::size_t my_pe) {
                        return node_memory::enabled() ?
                            mailbox_array(num_pes, my_pe, mtu, slots,
                                checksum(ini), scan_window(ini)) :
                            mailbox_array();
                    })
            {
                // Nothing is in progress if both reservations of the peer are
                // free, as for reset_gone_peers in the mailbox parcelport.
                // What starts later doesn't write to a peer that is gone.
                node_memory::set_idle_check([this](std::size_t const peer) {
                    int const p = static_cast<int>(peer);
                    if (!this->sender_.try_reserve(p))
                        return false;
                    bool const idle = this->receiver_.try_reserve(p);
                    if (idle)
                        this->receiver_.release(p);
                    this->sender_.release(p);
                    return idle;
                });
            }

            ~parcelport() override
            {
                node_memory::set_idle_check({});
            }

            // The heartbeat of the peer decides: it is given up only if it is
            // silent, see node_memory::fenced.
            void locality_fenced(parcelset::locality const& loc) override
            {
                auto const& l = loc.get<mailbox_policy::locality_type>();
                if (l.rank() >= 0)
                {
                    node_memory::fenced(
                        static_cast<std::size_t>(l.rank()), l.generation());
                }
            }
        };
    }    // namespace policies::blackhole
}    // namespace hpx::parcelset

#include <hpx/config/warnings_suffix.hpp>

template <>
struct hpx::traits::plugin_config_data<
    hpx::parcelset::policies::blackhole::parcelport>
{
    static constexpr char const* priority() noexcept
    {
        // preferred over TCP, also with the 1000 that hpxrun.py gives to it
        return "1001";
    }

    static void init(int*, char***, util::command_line_handling& cfg)
    {
        hpx::parcelset::policies::blackhole::node_memory::init(cfg.rtcfg_);
    }
    static constexpr void init(hpx::resource::partitioner&) noexcept {}
    // when the parcelport's factory is destroyed, after the runtime stopped
    static void destroy() noexcept
    {
        hpx::parcelset::policies::blackhole::node_memory::finalize();
    }

    static constexpr char const* call() noexcept
    {
        return
            // the number of nodes that take part, 0: don't use this parcelport
            "nodes = ${HPX_PARCELPORT_BLACKHOLE_NODES:0}\n"
            // whether the host takes part (0 or 1), as the peer after the
            // nodes
            "host = ${HPX_PARCELPORT_BLACKHOLE_HOST:0}\n"
            // the number of this peer: 0 to nodes - 1 on the nodes, nodes on
            // the host; empty: found by the parcelport (see node_memory::init)
            "rank = ${HPX_PARCELPORT_BLACKHOLE_RANK:}\n"
            // On a node /dev/bh-nodes or /dev/mem, empty: the first one if it
            // exists. On the host the card, /dev/tenstorrent/<n>, empty:
            // /dev/tenstorrent/0. Anything else is the prefix of files used
            // instead, for testing.
            "device = ${HPX_PARCELPORT_BLACKHOLE_DEVICE:}\n"
            // the ordering of the host's writes into the nodes' memory: 0
            // relaxed, 1 strict, 2 posted. Strict ordering limits the host's
            // writes to about 0.17 GB/s, relaxed reaches 5.2 GB/s; with
            // relaxed ordering the store fence before each counter still
            // keeps it after the data.
            "host_ordering = 0\n"
            // the PCIe tile through which the nodes write into the host's
            // memory: (19, 24) on production cards, whichever of the two
            // PCIe tiles is active
            "pcie_x = 19\n"
            "pcie_y = 24\n"
            // 0: don't check the pages that arrive, for measurements only.
            // The checksum is what notices a page that was lost or torn on
            // its way through the windows, so leave it on otherwise.
            "checksum = ${HPX_PARCELPORT_BLACKHOLE_CHECKSUM:1}\n"
            // all nodes compare their settings when they start
            "uniform_check = 1\n"
            // seconds the heartbeat of a peer that takes part may stand still
            // before it is taken for dead, 0: never (one second at most if
            // HPX has fenced it, see node_memory::fenced)
            "peer_timeout = ${HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT:30}\n"
            // 1: the worker threads progress the transport from their
            // background work, 0: the io threads of the parcelport do
            "worker_progress = ${HPX_PARCELPORT_BLACKHOLE_WORKER_PROGRESS:1}\n"
            "sendimm = 1\n"
            "stop_timeout = 30\n";
    }
};

HPX_REGISTER_PARCELPORT(
    hpx::parcelset::policies::blackhole::parcelport, blackhole)

#endif
