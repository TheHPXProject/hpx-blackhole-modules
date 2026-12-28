//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/functional.hpp>
#include <hpx/modules/parcelport_mailbox.hpp>
#include <hpx/modules/runtime_configuration.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace hpx::parcelset::policies::blackhole {

    // A node of a Tenstorrent Blackhole card is one of its L2CPUs, which run
    // their own Linux each. Every node has a block of memory that the others
    // can write to over the network of the chip (NoC). Writes go through the
    // caches of the node that owns the memory, so it can poll there. Reading
    // the memory of another node is slow.
    //
    // The host can take part as well, as a peer after the nodes
    // (hpx.parcel.blackhole.host). Its block is in its own memory, which the
    // nodes write to through the PCIe tile of the chip, and it writes to the
    // blocks of the nodes through windows of the card (TLB windows).
    //
    // The memory of the nodes isn't cleared when a program ends. That of the
    // host's block goes back to the system: a second process, started by the
    // host, keeps it until no node writes there anymore, also if the host
    // crashes or is killed (see host_keeper.hpp in the sources).
    //
    // Peers come and go: a node may start after the others, leave or die,
    // while the host stays. Starting together is the same as every peer
    // joining at once (see connect). Each peer keeps a thread (the control
    // thread) that tells the others that it runs and answers peers that
    // join, also while all worker threads of HPX are busy.
    class HPX_EXPORT node_memory
    {
    public:
        // the block of a node
        static constexpr std::size_t size = std::size_t(16) << 20;
        // The block of the host. Its memory has to be contiguous for the card,
        // and the driver of the card allocates at most 4 MB at once without
        // reserved memory (CMA). That is enough for the mailboxes of up to
        // seven peers.
        static constexpr std::size_t host_size = std::size_t(4) << 20;
        // used by connect() and barrier(), at the beginning of the block
        static constexpr std::size_t control_size = 4096;

        // Map the memory of all peers, if hpx.parcel.blackhole.nodes plus
        // hpx.parcel.blackhole.host > 1.
        static void init(util::runtime_configuration& cfg);

        static bool enabled() noexcept
        {
            return !blocks_.empty();
        }
        static int rank() noexcept
        {
            return static_cast<int>(rank_);
        }
        // the nodes and the host, if it takes part
        static int num_peers() noexcept
        {
            return static_cast<int>(blocks_.size());
        }
        // whether a peer is the host
        static bool is_host(std::size_t peer) noexcept
        {
            return peer >= nodes_;
        }
        static std::size_t block_size(std::size_t peer) noexcept
        {
            return is_host(peer) ? host_size : size;
        }
        // the smallest block, which all mailboxes have to fit into
        static std::size_t smallest_block() noexcept
        {
            return blocks_.size() > nodes_ ? host_size : size;
        }
        // Where the nodes reach the block of the host on the network of the
        // chip, 0 if this isn't the host or there is no card.
        static std::uint64_t host_noc_address() noexcept
        {
            return host_noc_address_;
        }
        static std::string get_processor_name();

        // the block of a node, mapped into this process
        static unsigned char* block(std::size_t node) noexcept
        {
            return blocks_[node];
        }

        using membership_type = mailbox::membership<true>;

        // Join the peers that run: clear the memory of this one, greet them,
        // and wait until each has made this one a member and has become one
        // here. A node waits for the host as well, which has to run. Starts
        // the control thread, which keeps 'members' up to date from then on.
        // The layout says where the counters of the mailboxes are in a block:
        // those of a pair are cleared when a new run of the peer joins (see
        // clear_pair in the source).
        static void connect(
            membership_type& members, mailbox::mailbox_layout const& layout);

        // where the mailboxes are in every block, as given to connect()
        static mailbox::mailbox_layout const& layout() noexcept
        {
            return layout_;
        }

        // Whether this peer exchanges messages with the given one: it is a
        // member here, or one that is leaving (see mailbox::membership). A
        // peer that has left or that has been taken for dead isn't. False
        // before connect().
        static bool reachable(std::size_t peer) noexcept
        {
            return members_ != nullptr && members_->reachable(peer);
        }

        // Stop the control thread, before 'members' goes away.
        static void disconnect() noexcept;

        // Wait for all members, and for everything they have written before.
        // A member that has dropped this one (it left, see the source) isn't
        // waited for.
        static void barrier() noexcept;

        // Whether a peer has entered its barrier: it has published all it
        // will send (the mailbox then reads the rest of what a peer that
        // leaves has sent, and drops it).
        static bool finished(std::size_t node) noexcept;

        // Whether the run of a peer is over as far as this one can tell: a
        // new run of it has started (one process per node), it has ended, it
        // has finished (it writes only its heartbeat then), or its heartbeat
        // has stood still for peer_timeout (less if HPX has fenced it, see
        // fenced()). The mailbox resets the counters of a gone peer only then
        // (see mailbox_array::peer_stopped).
        //
        // A heartbeat that stands still is no proof: a process that was only
        // stopped goes on later, and may still write what it was about to
        // write. That is harmless while the peer isn't reachable, as nobody
        // reads its counters, and they are cleared once more before its next
        // run joins (see clear_pair in the source).
        static bool stopped(std::size_t node) noexcept;

        // HPX's failure detection has fenced the locality that is the given
        // run (token) of a peer. If the peer's heartbeat stands still as
        // well, the control thread takes it for dead after a second instead
        // of after peer_timeout. A peer whose heartbeat counts up stays: it
        // writes here, and wouldn't learn that it was dropped. The fence is
        // forgotten then: if the peer dies later, that takes peer_timeout to
        // notice.
        static void fenced(std::size_t node, std::uint64_t token) noexcept;

        // How a node finds out that the mailbox writes nothing anymore into
        // the block of a peer that is gone: 'idle' is given the peer, and
        // tells whether no message to or from it is in progress. The control
        // thread asks that way once a host has ended, as it can't wait for
        // the mailbox to start the peer over: nobody progresses the mailbox
        // while HPX still starts. An empty function: don't ask anymore, for
        // before the mailbox goes away.
        static void set_idle_check(hpx::function<bool(std::size_t)> idle);

        // Undo what init and connect changed outside this process: a node
        // that pointed its window at the host's block through /dev/mem puts
        // the window back as it found it. Called when the parcelport's
        // factory is destroyed. With bh_nodes the window belongs to the
        // module.
        static void finalize() noexcept;

    private:
        static std::size_t rank_;
        // the number of nodes on the card that take part, the first peers
        static std::size_t nodes_;
        static std::uint64_t host_noc_address_;
        // On a node: maps the host's block, given its address on the network
        // of the chip and the host's number, once the host has said where it
        // is (see connect).
        static hpx::function<unsigned char*(std::uint64_t, std::size_t)>
            map_host_block_;
        static std::vector<unsigned char*> blocks_;
        // the token of this run (tokens_[rank_]) and the last one seen of
        // each peer; the latter only written by the control thread once it
        // runs
        static std::vector<std::uint64_t> tokens_;
        // per peer: its run is over as far as known (see stopped()); set by
        // the control thread, cleared when the peer joins again, read by
        // HPX worker threads
        static std::unique_ptr<std::atomic<bool>[]> stopped_;
        // per peer: the run that HPX has fenced (see fenced()), 0 if none;
        // set by HPX threads, cleared by the control thread once the
        // heartbeat of the peer counts up
        static std::unique_ptr<std::atomic<std::uint64_t>[]> fenced_;
        static std::uint64_t barriers_;
        // set once this run enters its final barrier, read by the control
        // thread: the peers drop it in order from then on (see control_step)
        static std::atomic<bool> leaving_;

        // The control thread: see connect() and control_loop() in the source.
        // members_ is the membership of the parcelport's mailbox, which
        // outlives the thread (disconnect() is called first).
        static void control_loop();
        static void control_step();
        static void greet(unsigned char* block) noexcept;
        static bool host_is_over(std::size_t node) noexcept;
        static bool new_host_runs(
            std::size_t node, std::uint64_t beat) noexcept;
        static bool mailbox_is_idle(std::size_t node) noexcept;
        static void write_last_heartbeat(std::size_t node) noexcept;
        static void clear_pair(std::size_t node) noexcept;
        static void clear_received(std::size_t node) noexcept;
        static membership_type* members_;
        static mailbox::mailbox_layout layout_;
        static std::thread control_thread_;
        static std::atomic<bool> control_stop_;
        static std::uint64_t heartbeat_;
        // how long the heartbeat of a peer that takes part may stand still
        // before it is taken for dead, zero for never (at most a second if
        // HPX has fenced it, see fenced())
        static std::chrono::seconds peer_timeout_;

        // the settings that all nodes have to agree on, and whether to check
        static std::uint64_t settings_;
        static bool uniform_check_;
    };
}    // namespace hpx::parcelset::policies::blackhole

#endif
