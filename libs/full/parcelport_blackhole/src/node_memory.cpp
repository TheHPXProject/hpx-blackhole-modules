//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/assert.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/functional.hpp>
#include <hpx/modules/runtime_configuration.hpp>
#include <hpx/modules/type_support.hpp>
#include <hpx/modules/util.hpp>
#include <hpx/parcelport_blackhole/node_memory.hpp>

#include "block_words.hpp"
#include "host_card.hpp"
#include "host_keeper.hpp"

#include <asio/ip/host_name.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace hpx::parcelset::policies::blackhole {

    std::size_t node_memory::rank_ = 0;
    std::size_t node_memory::nodes_ = 0;
    hpx::function<unsigned char*(std::uint64_t, std::size_t)>
        node_memory::map_host_block_;
    std::uint64_t node_memory::host_noc_address_ = 0;
    std::vector<unsigned char*> node_memory::blocks_;
    std::vector<std::uint64_t> node_memory::tokens_;
    std::unique_ptr<std::atomic<bool>[]> node_memory::stopped_;
    std::unique_ptr<std::atomic<std::uint64_t>[]> node_memory::fenced_;
    std::uint64_t node_memory::barriers_ = 0;
    std::uint64_t node_memory::settings_ = 0;
    bool node_memory::uniform_check_ = true;
    node_memory::membership_type* node_memory::members_ = nullptr;
    mailbox::mailbox_layout node_memory::layout_;
    std::thread node_memory::control_thread_;
    std::atomic<bool> node_memory::control_stop_{false};
    std::atomic<bool> node_memory::leaving_{false};
    std::uint64_t node_memory::heartbeat_ = 0;
    std::chrono::seconds node_memory::peer_timeout_{30};

    namespace {

        // The four L2CPUs: the NoC coordinates of the tile (x is always 8), and
        // where the block is in the memory of the node. It is below the 6 MB at
        // the end that tt-bh-linux uses for its devices, and Linux must not use
        // it (see check_hardware).
        struct
        {
            std::uint32_t y;
            std::uint64_t address;
        } constexpr tiles[] = {{3, 0x40012ea00000}, {9, 0x40012ea00000},
            {5, 0x4000aea00000}, {7, 0x40012ea00000}};

        // A window maps 128 GB of the address space of another tile into that
        // of this one, uncached.
        constexpr std::size_t first_window = 24;
        constexpr int window_shift = 37;
        constexpr std::uint64_t windows = 0x80430000000;
        constexpr std::uint64_t window_config = 0x2ff00000;
        constexpr std::size_t large_window_config = 0xe00 / 4;
        constexpr std::uint64_t noc_registers = 0x20056000;
        constexpr std::size_t noc_node_id = 0x44 / 4;

        // The host's block, as a node reaches it: the window before those of
        // the nodes points at the PCIe tile, which forwards the addresses from
        // 4 << 58 on to the host's memory through the regions the card's
        // driver on the host has set up (host_card.hpp). The tile is at
        // (19, 24) on production cards, whichever of the two PCIe tiles is
        // active (tt-bh-linux, docs/addressing.md); the settings pcie_x and
        // pcie_y change it.
        constexpr std::size_t host_window = first_window - 1;
        constexpr std::uint64_t pcie_offset = std::uint64_t(4) << 58;

        // Point 128 GB window n of this node at address on tile (x, y), and
        // return where the address is in this node's address space. The
        // writes through the window are not posted: each one is answered.
        std::uint64_t set_window(std::uint32_t volatile* config,
            std::size_t window, std::uint64_t address, std::uint32_t x,
            std::uint32_t y) noexcept
        {
            auto* const c = config + large_window_config + 3 * window;
            c[0] = static_cast<std::uint32_t>(address >> window_shift);
            c[1] = x | y << 6;
            c[2] = 0;
            return windows + (window << window_shift) +
                (address & ((std::uint64_t(1) << window_shift) - 1));
        }

        // The configuration of the host's window as this process found it,
        // kept when it points the window at the host's block through
        // /dev/mem, and put back by node_memory::finalize: the window would
        // otherwise keep pointing at memory that the host frees when its
        // program ends.
        struct saved_window
        {
            bool saved = false;
            std::array<std::uint32_t, 3> config{};
        };
        saved_window host_window_found;

        // What /dev/bh-nodes offers for the host's block: the ioctl points
        // its window at the block, then mmap at offset host_offset, after the
        // nodes' blocks, maps it. Declared here as in the module
        // (driver/bh_nodes.c of TheHPXProject/blackhole-card-setup).
        struct bh_nodes_host
        {
            std::uint64_t address;
            std::uint64_t size;    // nothing behind the block is mapped
            std::uint32_t x;
            std::uint32_t y;
        };
        static_assert(sizeof(bh_nodes_host) == 24);
        constexpr unsigned long bh_nodes_set_host =
            _IOW(0xbb, 1, bh_nodes_host);
        constexpr std::uint64_t host_offset =
            std::size(tiles) * node_memory::size;

        // one for each other node, written by that node
        struct alignas(64) control
        {
            std::uint64_t token;       // random number of its current run
            std::uint64_t echo;        // the token it has received from here
            std::uint64_t barrier;     // its token plus the number of barriers
            std::uint64_t settings;    // see settings_value
            // Written by the host only: where its block is on the network of
            // the chip. A node clears it before it starts, and maps the
            // host's block once it is set (see connect).
            std::uint64_t address;
            // Counts up while the peer runs, written by its control thread:
            // a joining peer tells the peers that run from those that only
            // left their marks in an earlier run (see connect). 0 is the last
            // that a run writes here: it has ended, or it is a node that has
            // dropped this host. In the name of a host that has died its
            // keeper writes the 0, and host_block_given_back once the host's
            // block is gone (see host_keeper.hpp). If the keeper was killed as
            // well, the card's driver marks it (see closed_mark). Read with
            // heartbeat_of.
            std::uint64_t heartbeat;
            // The token of the run of this peer that the writer has dropped:
            // it has left (or died), the writer has read all it sent, and
            // writes nothing into its memory anymore but the heartbeat. Its
            // final barrier doesn't wait for the writer (see barrier).
            std::uint64_t dropped;
        };
        static_assert(sizeof(control) == 64);

        // How often the control thread runs, and how long a joining peer
        // watches the heartbeats before it decides who runs: long enough
        // that a peer that runs has counted up several times.
        constexpr auto control_period = std::chrono::milliseconds(1);
        constexpr auto liveness_window = std::chrono::milliseconds(50);

        // How long the heartbeat of a peer that this one hasn't greeted, and
        // that hasn't greeted this one, counts up before the control thread
        // greets it: one that starts greets this one itself within
        // liveness_window, see control_step.
        constexpr auto late_greeting = 4 * liveness_window;

        // How long the heartbeat of a peer may stand still that HPX has
        // fenced (see node_memory::fenced): the two agree then that the peer
        // doesn't run, so this is much shorter than peer_timeout.
        constexpr auto fenced_window = std::chrono::seconds(1);

        // How long a peer waits for the host, and for the peers that run, to
        // answer it.
        constexpr auto connect_timeout = std::chrono::seconds(60);

        // The blocks that a node has reserved once, by its ready mark. A peer
        // writes nothing into a block before (the memory may not belong to a
        // node yet). The mark is never cleared, so it is looked for until it
        // is found once. Set up by connect(), then used by the control
        // thread alone.
        std::vector<bool> reserved;

        // The heartbeat of each peer as last seen in this block, when it
        // last changed, and since when it counts up: a peer that takes part
        // and whose heartbeat stands still for peer_timeout_ (less if HPX has
        // fenced it) has died, and one that runs unnoticed is greeted late
        // (see control_step). Set up by connect(), then used by the control
        // thread alone.
        struct heartbeat_seen
        {
            std::uint64_t value = 0;
            std::chrono::steady_clock::time_point changed;
            std::chrono::steady_clock::time_point counting;
            // whether the previous step found this run fenced by HPX
            bool fenced = false;
        };
        std::vector<heartbeat_seen> heartbeats;

        // When control_step ran last, to tell a heartbeat that stood still
        // from one that nobody looked at (this control thread wasn't
        // scheduled). Set up and used like heartbeats.
        std::chrono::steady_clock::time_point last_step;

        // The peers that connect() has seen to run: the control thread greets
        // them. Only that thread greets, as only it knows whether a peer has
        // been admitted or dropped meanwhile. A flag that publishes no other
        // data, so relaxed accesses suffice.
        std::unique_ptr<std::atomic<bool>[]> greet_first;

        // The peers that this one has greeted before it has seen a token of
        // theirs (at the start or late, see control_step), once each. Set up
        // by connect(), then used by the control thread alone.
        std::vector<bool> greeted;

        // On a node: the hosts whose run has ended, and since when. A host's
        // block is memory that the card's driver frees some time after the
        // host's process has ended. Until then, the mailbox finishes what it
        // is doing there, and the heartbeat goes on; then the last heartbeat
        // follows (see host_waits), and nothing else. Nothing is written if a
        // new host starts either (see new_host_runs). Set up by connect(),
        // then used by the control thread, and by disconnect() after that
        // thread has ended.
        std::vector<bool> host_ended;
        std::vector<std::chrono::steady_clock::time_point> host_ended_at;

        // On a node: the address, as the host has written it, of the host's
        // block that this node has mapped. Another one in the control area is
        // that of a new host (see run_bits). Set by connect(), then used like
        // host_ended.
        std::vector<std::uint64_t> host_address;

        // On a node: the hosts whose block holds a heartbeat of this run. The
        // block of a host that has ended is kept for this node until it has
        // written a last heartbeat of 0 there, after everything else (see
        // host_keeper.hpp). False again once it has, or once the block was
        // given back without it. Used like host_ended.
        std::vector<bool> host_waits;

        // Held by barrier(), which runs on another thread, while it writes
        // into the block of a host that it has seen to be reachable, and by
        // the control thread for the last heartbeat: that comes last.
        std::mutex last_heartbeat_mtx;

        // The token of each peer that this one has told it has dropped it,
        // so that it is told once. Set up by connect(), then used by the
        // control thread alone.
        std::vector<std::uint64_t> dropped_sent;

        // In place of an address on the network of the chip, when the blocks
        // are files: tells the nodes that the host has started.
        constexpr std::uint64_t file_address = 0x66696c652d686000;

        // The block starts at a page, so the lowest bits of its address are
        // free: they hold a random number of the host's run, which isn't 0. The
        // card's driver usually gives a new host the same address as the one
        // before it, and a node that was stopped meanwhile (e.g. in a debugger)
        // has to notice that this isn't its host anymore.
        constexpr std::uint64_t run_bits = 0xfff;
        static_assert((file_address & run_bits) == 0);

        std::uint64_t with_run_number(std::uint64_t const address)
        {
            HPX_ASSERT((address & run_bits) == 0);
            return address | (std::random_device{}() % run_bits + 1);
        }

        // see node_memory::set_idle_check; the control thread calls it while
        // it holds the lock, so it isn't in use anymore once it was replaced
        std::mutex idle_check_mtx;
        hpx::function<bool(std::size_t)> idle_check;

        // How long a node goes on reading what a host has sent that has ended
        // in order. It writes into the host's block for that (credits), so it
        // doesn't write its last heartbeat before.
        constexpr auto host_drain_time = std::chrono::seconds(1);

        // How long a node has to be silent before the host's keeper takes it
        // for dead: peer_timeout, but the keeper has to end if that is 0
        // (never), and a node may not be scheduled for a while.
        constexpr std::chrono::seconds keeper_timeout(
            std::chrono::seconds const peer_timeout) noexcept
        {
            using namespace std::chrono_literals;
            return peer_timeout == 0s ? 30s : (std::max) (peer_timeout, 2s);
        }

        // The settings that all peers have to agree on: whether parcels carry
        // checksums, and the number of host peers. A peer that hasn't written
        // them, or a program of another version, gives another value.
        // The tag changes with every change of what the peers write into the
        // control area, or of the locality's format: a program from before it
        // is refused as one with other settings is.
        constexpr std::uint64_t settings_tag = 0x5e7a00000000;
        constexpr std::uint64_t settings_value(
            bool checksum, std::size_t hosts) noexcept
        {
            return settings_tag | (checksum ? 1 : 0) | (hosts & 0xff) << 1;
        }
        std::string describe_settings(std::uint64_t value)
        {
            if ((value & ~std::uint64_t(0x1ff)) != settings_tag)
                return "unknown";
            return "hpx.parcel.blackhole.checksum=" +
                std::to_string(value & 1) + ", hpx.parcel.blackhole.host=" +
                std::to_string(value >> 1 & 0xff);
        }

        // the first 64 bytes, plus the node: it has reserved the block
        constexpr std::uint64_t ready = 0x656c6f686b63616c;

        // the blocks are mapped, so they are aligned to a page
        std::uint64_t& ready_at(unsigned char* block) noexcept
        {
            void* const ready = block;
            return *static_cast<std::uint64_t*>(ready);
        }
        control& control_at(unsigned char* block, std::size_t node) noexcept
        {
            void* const controls = block;
            return static_cast<control*>(controls)[node + 1];
        }

        // The heartbeat of a peer, as it is in the block of this one (mine). A
        // mark of the card's driver is only found in that of a host, whose
        // address names its run.
        std::uint64_t heartbeat_of(
            unsigned char* const mine, std::size_t const node) noexcept
        {
            return without_closed_mark(get(control_at(mine, node).heartbeat),
                host_address[node] & run_bits);
        }

        // Sets one of the counters of the mailboxes in a block to zero:
        // offset is that of the produced or of the consumed counters, which
        // are aligned (see mailbox_layout).
        void clear_counter(unsigned char* const block, std::size_t const offset,
            std::size_t const counter) noexcept
        {
            void* const counters = block + offset;
            hpx::atomic_ref<std::uint32_t>(
                static_cast<std::uint32_t*>(counters)[counter])
                .store(0, std::memory_order_relaxed);
        }

        [[noreturn]] void fail(std::string const& what)
        {
            HPX_THROW_EXCEPTION(hpx::error::network_error,
                "blackhole::node_memory", "{} ({})", what,
                std::strerror(errno));
        }

        unsigned char* map(int fd, std::size_t size, std::uint64_t address)
        {
            void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                fd, static_cast<off_t>(address));
            if (p == MAP_FAILED)
                fail("can't map the memory of a node");
            return static_cast<unsigned char*>(p);
        }

        // A file descriptor that is closed when this goes out of scope,
        // also when an exception leaves it, unless it was released: for the
        // descriptors that are needed only until their memory is mapped (a
        // mapping stays after its descriptor is closed), and for the device
        // of this peer, which stays open once its memory is mapped.
        class scoped_fd
        {
        public:
            explicit scoped_fd(int const fd) noexcept
              : fd_(fd)
            {
            }

            scoped_fd(scoped_fd&& other) noexcept
              : fd_(other.release())
            {
            }

            scoped_fd(scoped_fd const&) = delete;
            scoped_fd& operator=(scoped_fd const&) = delete;

            ~scoped_fd()
            {
                if (fd_ >= 0)
                    ::close(fd_);
            }

            int get() const noexcept
            {
                return fd_;
            }

            // keeps it open, for the caller
            int release() noexcept
            {
                return std::exchange(fd_, -1);
            }

        private:
            int fd_;
        };

        std::string device_tree(std::string const& name)
        {
            std::ifstream file("/proc/device-tree/" + name, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(file), {});
        }

        // Make sure that the numbers above are right for this node.
        void check_hardware(int fd, std::size_t rank)
        {
            auto const check = [&](bool ok, char const* what) {
                if (!ok)
                {
                    HPX_THROW_EXCEPTION(hpx::error::network_error,
                        "blackhole::node_memory",
                        "this isn't node {} as the parcelport expects it: {}",
                        rank, what);
                }
            };

            // a list of strings, each with a zero at its end
            using namespace std::string_literals;
            check(("\0"s + device_tree("compatible"))
                        .find("\0tenstorrent,blackhole\0"s) !=
                    std::string::npos,
                "not a Blackhole");

            // the position of this tile and the size of the NoC
            void* const id = map(fd, 4096, noc_registers);
            std::uint32_t const position =
                static_cast<std::uint32_t volatile*>(id)[noc_node_id];
            ::munmap(id, 4096);
            check((position & 0x3ffffff) ==
                    (8 | tiles[rank].y << 6 | 17 << 12 | 12 << 19),
                "different position on the NoC");

            // Linux must not use the block: address and size, big-endian
            std::uint64_t const block[] = {
                tiles[rank].address, node_memory::size};
            std::string reg;
            for (std::uint64_t const value : block)
            {
                for (int shift = 56; shift >= 0; shift -= 8)
                    reg += static_cast<char>(value >> shift);
            }
            std::ostringstream name;
            name << "reserved-memory/memory@" << std::hex << block[0];
            check(device_tree(name.str() + "/reg") == reg &&
                    std::ifstream(
                        "/proc/device-tree/" + name.str() + "/no-map"),
                "its memory isn't reserved in the device tree");
        }

        // Open the memory of a node: the device on the card, or for testing
        // without a card the node's file in shared memory, created if needed.
        //
        // On the host (card_device) the card's driver, tt-kmd, is opened
        // with O_APPEND, which makes the file "power-aware": it votes for
        // no power state until it asks for one. A normal open votes for the
        // default state, and the firmware then sets the clock of the nodes'
        // cores back to 800 MHz, under the nodes running now. The windows
        // and the DMA buffer don't depend on the flag (tt-kmd 2.13.0,
        // chardev.c).
        int open_block(std::string const& device, bool on_card,
            std::size_t node, bool card_device = false)
        {
            std::string const name =
                on_card ? device : device + "." + std::to_string(node);
            int const fd = ::open(name.c_str(),
                O_RDWR | O_SYNC | O_CLOEXEC | (on_card ? 0 : O_CREAT) |
                    (card_device ? O_APPEND : 0),
                0600);
            if (fd < 0 ||
                (!on_card &&
                    ::ftruncate(fd,
                        static_cast<off_t>(node_memory::block_size(node))) !=
                        0))
            {
                fail("can't open " + name);
            }
            return fd;
        }

        // The ways of reaching the blocks of all nodes. Each returns them
        // mapped into this process, indexed by node; own is the open (and
        // locked) memory of this node.

        // Without a card: every block is a file. On a node, the host's block
        // is mapped once the host has started (see connect), as on the card.
        std::vector<unsigned char*> map_files(std::string const& device,
            int own, std::size_t nodes, std::size_t rank)
        {
            std::vector<unsigned char*> blocks(nodes);
            for (std::size_t node = 0; node != nodes; ++node)
            {
                if (node_memory::is_host(node) && !node_memory::is_host(rank))
                    continue;
                if (node == rank)
                {
                    blocks[node] = map(own, node_memory::block_size(node), 0);
                    continue;
                }
                scoped_fd const fd(open_block(device, false, node));
                blocks[node] = map(fd.get(), node_memory::block_size(node), 0);
            }
            return blocks;
        }

        // The number of the node this runs on, as the driver bh_nodes says
        // (a digit). Read through a descriptor of its own, so that the one
        // the memory is mapped through is read as before (map_with_driver).
        std::size_t driver_node_number(char const* driver)
        {
            scoped_fd const fd(::open(driver, O_RDONLY | O_CLOEXEC));
            char number = 0;
            if (fd.get() < 0 || ::read(fd.get(), &number, 1) != 1 ||
                number < '0' || number > '9')
            {
                fail(std::string("can't read the number of this node from ") +
                    driver);
            }
            return static_cast<std::size_t>(number - '0');
        }

        // In place of a node's number, for files: the first node whose file
        // no other program has locked, locked by this one. Returns the open
        // file and the node's number. A program that has ended releases its
        // lock, sometimes only shortly after: try for up to 5 seconds.
        std::pair<int, std::size_t> claim_free_node(
            std::string const& device, std::size_t const nodes)
        {
            for (int tries = 0; tries != 500; ++tries)
            {
                for (std::size_t node = 0; node != nodes; ++node)
                {
                    int const fd = open_block(device, false, node);
                    if (::flock(fd, LOCK_EX | LOCK_NB) == 0)
                        return {fd, node};
                    ::close(fd);
                }
                ::usleep(10000);
            }
            fail("no node is free: as many programs run as there are nodes");
        }

        // With the driver bh_nodes: it has set up the windows and checked the
        // hardware, and maps the block of node n at offset n * size.
        std::vector<unsigned char*> map_with_driver(
            int own, std::size_t nodes, std::size_t rank)
        {
            char number = 0;
            if (::read(own, &number, 1) != 1)
                fail("can't read the number of this node");
            if (number != static_cast<char>('0' + rank))
            {
                HPX_THROW_EXCEPTION(hpx::error::network_error,
                    "blackhole::node_memory", "this is node {}, not {}", number,
                    rank);
            }
            std::vector<unsigned char*> blocks(nodes);
            for (std::size_t node = 0; node != nodes; ++node)
                blocks[node] =
                    map(own, node_memory::size, node * node_memory::size);
            return blocks;
        }

        // With /dev/mem, as root: check the hardware and set up one window
        // for each other node.
        std::vector<unsigned char*> map_with_dev_mem(
            int own, std::size_t nodes, std::size_t rank)
        {
            check_hardware(own, rank);
            void* const registers =
                map(own, node_memory::control_size, window_config);
            auto* const config =
                static_cast<std::uint32_t volatile*>(registers);
            std::vector<unsigned char*> blocks(nodes);
            for (std::size_t node = 0; node != nodes; ++node)
            {
                std::uint64_t address = tiles[node].address;
                if (node != rank)
                {
                    address = set_window(
                        config, first_window + node, address, 8, tiles[node].y);
                }
                blocks[node] = map(own, node_memory::size, address);
            }
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
            return blocks;
        }

        // The address the host gave for its block must be one the PCIe tile
        // forwards to the host, and the block must not reach past the end of
        // the window.
        void check_host_address(std::uint64_t address)
        {
            std::uint64_t const offset =
                address & ((std::uint64_t(1) << window_shift) - 1);
            // the card's driver gives addresses from 4 << 58 to 5 << 58
            // (noc_pcie_offset and noc_dma_limit in tt-kmd)
            if ((address >> 58) != 4 ||
                offset + node_memory::host_size >
                    (std::uint64_t(1) << window_shift))
            {
                HPX_THROW_EXCEPTION(hpx::error::network_error,
                    "blackhole::node_memory",
                    "the host gave the address {:#lx} for its block, which "
                    "isn't one of the host's memory behind the PCIe tile",
                    address);
            }
        }

        // The host's block on a node with /dev/mem: point the window at it.
        unsigned char* map_host_with_dev_mem(
            int own, std::uint64_t address, std::uint32_t x, std::uint32_t y)
        {
            check_host_address(address);
            void* const registers =
                map(own, node_memory::control_size, window_config);
            auto* const config =
                static_cast<std::uint32_t volatile*>(registers);
            // keep what was there first, for finalize
            if (!host_window_found.saved)
            {
                auto const* const c =
                    config + large_window_config + 3 * host_window;
                for (std::size_t i = 0; i != 3; ++i)
                    host_window_found.config[i] = c[i];
                host_window_found.saved = true;
            }
            std::uint64_t const where =
                set_window(config, host_window, address, x, y);
            // the configuration has arrived once it can be read back, as in
            // bh_nodes
            (void) config[large_window_config + 3 * host_window];
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
            ::munmap(registers, node_memory::control_size);
            return map(own, node_memory::host_size, where);
        }

        // The host's block on a node with the driver bh_nodes, which points
        // its window at the block.
        unsigned char* map_host_with_driver(
            int own, std::uint64_t address, std::uint32_t x, std::uint32_t y)
        {
            check_host_address(address);
            bh_nodes_host host{address, node_memory::host_size, x, y};
            if (::ioctl(own, bh_nodes_set_host, &host) != 0)
            {
                // The window reaches more of the host's memory than this
                // block, so the module lets only root set it.
                if (errno == EPERM)
                {
                    fail("pointing the window of bh_nodes at the host's "
                         "block needs root (CAP_SYS_RAWIO)");
                }
                if (errno != ENOTTY)
                {
                    fail("can't point the window of bh_nodes at the host's "
                         "block");
                }

                // A version of bh_nodes without the host's window (before
                // BH_NODES_SET_HOST): set the window through /dev/mem
                // instead, which needs root as the ioctl does. The nodes'
                // blocks stay mapped through the module.
                int const mem = ::open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
                if (mem < 0)
                {
                    fail("this version of bh_nodes can't point a window at "
                         "the host's block, and /dev/mem, which can, needs "
                         "root");
                }
                scoped_fd const closed_after(mem);    // the mapping stays
                return map_host_with_dev_mem(mem, address, x, y);
            }
            return map(own, node_memory::host_size, host_offset);
        }

        // On the host, for each node: the card's device, opened once more. When
        // nobody has such a file open anymore, the driver writes the mark that
        // the host's block is gone (see closed_mark) into the block of the
        // node. The host's keeper has the files open as well, so this comes
        // after all it does, and matters only if the keeper was killed, too:
        // the nodes would go on writing to the address of the block until
        // peer_timeout otherwise, and the next host may get the same one.
        //
        // It can't prevent the writes right at the release: the driver frees
        // the block, and only then switches off its address, while a node sees
        // the mark after about a millisecond (control_period).
        //
        // Files of their own, as the driver does one write for each. A process
        // that ends releases the file with the highest number first (Linux
        // 7.0), so these have higher ones than that of the block: the marks
        // come before the block is freed. If the host and its keeper end at the
        // same moment, a mark may also come shortly after that, when the next
        // host runs already. That is why it names the run.
        std::vector<scoped_fd> files_to_close;

        std::vector<scoped_fd> open_files_to_close(
            std::string const& device, int const own, std::size_t const nodes)
        {
            std::vector<scoped_fd> files;
            files.reserve(nodes);
            for (std::size_t node = 0; node != nodes; ++node)
            {
                // above that of the block (own), and the keeper needs the
                // first three for itself
                scoped_fd const fd(open_block(device, true, node, true));
                files.emplace_back(::fcntl(
                    fd.get(), F_DUPFD_CLOEXEC, (std::max) (3, own + 1)));
                if (files.back().get() < 0)
                    fail("can't open " + device + " once more");

                // only whether the driver can do it: see watch_for_end
                if (!host_card::write_when_closed(
                        files.back().get(), {8, tiles[node].y, 0}, 0, false))
                {
                    fail("the card's driver can't tell the nodes when the "
                         "host's program ends, a newer one is needed (tt-kmd "
                         "2.13.0)");
                }
            }
            return files;
        }

        // On the host: has the driver mark the end of this run in the block of
        // the given node (see files_to_close). Only once the node has reserved
        // its block, and before it learns where that of the host is. Without a
        // card there is nothing to do.
        void watch_for_end(std::size_t const node, std::size_t const rank,
            std::uint64_t const run) noexcept
        {
            if (files_to_close.empty())
                return;

            static_assert(closed_mark_offset(0) ==
                sizeof(control) + offsetof(control, heartbeat) +
                    sizeof(std::uint32_t));
            static_assert(closed_mark_offset(1) - closed_mark_offset(0) ==
                sizeof(control));
            if (!host_card::write_when_closed(files_to_close[node].get(),
                    {8, tiles[node].y,
                        tiles[node].address + closed_mark_offset(rank)},
                    closed_mark_of(run)))
            {
                std::fprintf(stderr,
                    "blackhole: the card's driver won't tell node %zu when "
                    "this host's program ends (%s): if its keeper is killed as "
                    "well, the node goes on writing to the address of the "
                    "host's memory\n",
                    node, std::strerror(errno));
            }
        }

        // On the host, with the card's device open (own): the nodes' blocks
        // through windows of the card, its own in memory that the driver of
        // the card allocates (see host_card.hpp).
        host_card::mapped_blocks map_from_host(
            int own, std::size_t nodes, int ordering)
        {
            std::vector<host_card::node_block> where;
            for (std::size_t node = 0; node != nodes; ++node)
                where.push_back({8, tiles[node].y, tiles[node].address});
            return host_card::map(own, where, node_memory::size,
                node_memory::host_size, ordering);
        }
    }    // namespace

    void node_memory::init(util::runtime_configuration& cfg)
    {
        auto const setting = [&](char const* name) {
            return hpx::util::get_entry_as<std::size_t>(
                cfg, std::string("hpx.parcel.blackhole.") + name, 0);
        };
        // the nodes on the card, and the host, the peer after them
        std::size_t const nodes = setting("nodes");
        std::size_t const hosts = setting("host");
        std::size_t const peers = nodes + hosts;
        if (cfg.mode_ == hpx::runtime_mode::local || peers < 2 ||
            setting("enable") == 0)
        {
            cfg.add_entry("hpx.parcel.blackhole.enable", "0");
            blocks_.clear();
            return;
        }
        if (enabled())
            return;    // called twice

        // The number of this peer. If it isn't set it follows from where
        // this runs, so that a locality is started on a node (e.g. by
        // hpx::components::process::launch_connecting_locality) with the
        // same settings as every other one:
        //  - the console is the host, if the host takes part (the host is
        //    locality 0 when it takes part);
        //  - on a node with the driver bh_nodes, the number the driver says;
        //  - with files, the first node no other program uses (see below);
        //  - on a node without the driver it has to be set.
        bool const automatic =
            cfg.get_entry("hpx.parcel.blackhole.rank", "").empty();
        bool claim = false;
        if (!automatic)
            rank_ = setting("rank");
        else if (hosts != 0 && cfg.mode_ == hpx::runtime_mode::console)
            rank_ = nodes;
        else
            claim = true;    // a node, resolved once the device is known
        nodes_ = nodes;
        settings_ = settings_value(hpx::util::get_entry_as<int>(cfg,
                                       "hpx.parcel.blackhole.checksum", 1) != 0,
            hosts);
        uniform_check_ = hpx::util::get_entry_as<int>(
                             cfg, "hpx.parcel.blackhole.uniform_check", 1) != 0;
        peer_timeout_ = std::chrono::seconds(hpx::util::get_entry_as<int>(
            cfg, "hpx.parcel.blackhole.peer_timeout", 30));
        // On a node: the driver for the memory that the nodes share, if it
        // is loaded. It needs no root, and has set up the windows and checked
        // the hardware. On the host: the card's device.
        constexpr char const* driver = "/dev/bh-nodes";
        constexpr char const* card = "/dev/tenstorrent/";
        bool const this_is_host = !claim && is_host(rank_);
        std::string device = cfg.get_entry("hpx.parcel.blackhole.device", "");
        if (device.empty() && this_is_host)
            device = std::string(card) + "0";
        else if (device.empty())
            device = ::access(driver, F_OK) == 0 ? driver : "/dev/mem";
        bool const with_driver = device == driver;
        bool const from_host = device.rfind(card, 0) == 0;
        bool const on_card = with_driver || device == "/dev/mem" || from_host;

        // A node whose number isn't set: from the driver, or, with files, the
        // first free node, claimed by locking its file below.
        if (claim && with_driver)
        {
            rank_ = driver_node_number(driver);
            claim = false;
            // the driver serves the nodes only: not the host's number
            if (rank_ >= nodes)
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "blackhole::node_memory",
                    "the driver bh_nodes says this is node {}, but only {} "
                    "nodes take part: set hpx.parcel.blackhole.nodes",
                    rank_, nodes);
            }
        }
        else if (claim && on_card)
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "blackhole::node_memory",
                "set hpx.parcel.blackhole.rank to the number of this node: "
                "without the driver bh_nodes ({}) it can't be found",
                device);
        }
        else if (claim && nodes == 0)
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "blackhole::node_memory",
                "this isn't the console, so it isn't the host, and there are "
                "no nodes for it: set hpx.parcel.blackhole.rank");
        }

        if (rank_ >= peers || hosts > 1 ||
            (on_card && nodes > std::size(tiles)) ||
            (from_host != this_is_host && on_card))
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "blackhole::node_memory",
                "invalid hpx.parcel.blackhole.rank ({}), nodes ({}), host ({}) "
                "or device ({}); the host is the peer after the nodes, at "
                "most one host takes part for now",
                rank_, nodes, hosts, device);
        }

        int own = -1;
        if (claim)
            std::tie(own, rank_) = claim_free_node(device, nodes);
        else
            own = open_block(device, on_card, rank_, from_host);

        // Closed again if the memory can't be mapped: that releases the lock
        // and, on the host, makes the card's driver free the windows and the
        // memory it gave for this device (if the keeper can't be started,
        // they stay mapped until this process ends). Kept open for the run
        // otherwise.
        scoped_fd own_guard(own);

        // One program at a time. The lock is released when the process ends,
        // but sometimes only shortly after that: wait for up to 5 seconds. On
        // the host, the keeper of an earlier host may still hold it, until no
        // node writes into the block of that one anymore.
        auto const lock_start = std::chrono::steady_clock::now();
        auto const lock_timeout = std::chrono::seconds(5) +
            (this_is_host ? keeper_timeout(peer_timeout_) :
                            std::chrono::seconds(0));
        for (bool told = false; ::flock(own, LOCK_EX | LOCK_NB) != 0;)
        {
            auto const waited = std::chrono::steady_clock::now() - lock_start;
            if (waited > lock_timeout)
            {
                fail(this_is_host ?
                        "another program uses the memory of the host's block, "
                        "or nodes that still run may write into it" :
                        "another program uses the memory of this node");
            }
            if (this_is_host && !told && waited > std::chrono::seconds(1))
            {
                told = true;
                std::fprintf(stderr,
                    "blackhole: waiting for up to %lld s: another host runs, "
                    "or has ended and nodes may still write into its memory\n",
                    static_cast<long long>(lock_timeout.count()));
            }
            ::usleep(10000);
        }

        // On the host: keeps its block after this process has ended, until no
        // node writes there anymore. No node knows where the block is yet.
        auto const start_keeper = [nodes, this_is_host](
                                      std::vector<unsigned char*> const& blocks,
                                      std::vector<int> const& keep_open = {}) {
            if (!this_is_host)
                return;
            std::vector<host_keeper::watched_node> watched;
            for (std::size_t node = 0; node != nodes; ++node)
            {
                control& theirs = control_at(blocks[node], rank_);
                // What an earlier run has left, if the blocks are files:
                // the keeper takes the first change for a node that runs,
                // which may happen to count the same.
                put(control_at(blocks[rank_], node).heartbeat, 0);
                watched.push_back({&ready_at(blocks[node]), ready + node,
                    &theirs.address, &theirs.heartbeat,
                    &control_at(blocks[rank_], node).heartbeat});
            }
            host_keeper::start(
                watched, keeper_timeout(peer_timeout_), keep_open);
        };

        // blocks_ is set last in each case: once it isn't empty the
        // parcelport counts as enabled (see enabled()), so nothing that can
        // still fail may come after it.
        if (!on_card)
        {
            auto blocks = map_files(device, own, peers, rank_);
            start_keeper(blocks);
            if (this_is_host)
            {
                host_noc_address_ = with_run_number(file_address);
            }
            else
            {
                map_host_block_ = [device](std::uint64_t address,
                                      std::size_t host) -> unsigned char* {
                    if (address != file_address)
                    {
                        HPX_THROW_EXCEPTION(hpx::error::network_error,
                            "blackhole::node_memory",
                            "the host gave the address {:#lx} for its block, "
                            "files need {:#lx}",
                            address, file_address);
                    }
                    scoped_fd const fd(open_block(device, false, host));
                    return map(fd.get(), host_size, 0);    // the mapping stays
                };
            }
            blocks_ = HPX_MOVE(blocks);
        }
        else if (from_host)
        {
            // relaxed ordering of the windows' writes: the store fence
            // before each counter keeps the counter after the data (no
            // counter of 210,000 arrived early), and strict ordering costs a
            // factor of 30 in bandwidth
            //
            // The files first: if the driver refuses them, nothing is mapped
            // yet that would keep the lock.
            std::vector<scoped_fd> files =
                open_files_to_close(device, own, nodes);
            auto mapped = map_from_host(own, nodes,
                hpx::util::get_entry_as<int>(
                    cfg, "hpx.parcel.blackhole.host_ordering", 0));
            std::vector<int> keep_open;
            for (scoped_fd const& file : files)
                keep_open.push_back(file.get());
            start_keeper(mapped.blocks, keep_open);
            files_to_close = HPX_MOVE(files);
            host_noc_address_ = with_run_number(mapped.noc_address);
            blocks_ = HPX_MOVE(mapped.blocks);
        }
        else
        {
            // a node on the card: the host's block is mapped once the host
            // has said where it is (see connect)
            auto blocks = with_driver ? map_with_driver(own, nodes, rank_) :
                                        map_with_dev_mem(own, nodes, rank_);
            blocks.resize(peers, nullptr);

            auto const x = static_cast<std::uint32_t>(setting("pcie_x"));
            auto const y = static_cast<std::uint32_t>(setting("pcie_y"));
            map_host_block_ = [own, with_driver, x, y](std::uint64_t address,
                                  std::size_t) -> unsigned char* {
                return with_driver ? map_host_with_driver(own, address, x, y) :
                                     map_host_with_dev_mem(own, address, x, y);
            };
            blocks_ = HPX_MOVE(blocks);
        }
        own_guard.release();
    }

    // Tokens tell the current run from earlier ones: a peer that returns the
    // token of this run has seen this run, and has made it a member.
    //
    // A peer that joins (at startup all peers join at once):
    //  1. clears its mailboxes, so that nothing of an earlier run is read as
    //     new, and sets its ready mark;
    //  2. on a node: waits for the host to say where its block is, and maps
    //     it (the host has to run);
    //  3. starts its control thread (control_step), which from then on tells
    //     the others that it runs (heartbeat) and answers the peers that
    //     greet it;
    //  4. watches the heartbeats in its own block for a while: a peer that
    //     counts up runs, one that doesn't only left its marks in an earlier
    //     run (the memory isn't cleared), and is absent;
    //  5. greets the peers that run with its settings and its token, and
    //     waits until each has answered with its token (echo), and has
    //     become a member here as well (its control thread does that once
    //     it sees the peer's token).
    //
    // A peer that is greeted makes the new one a member before it answers.
    // So once connect() returns, every peer that runs has made this one a
    // member: the locality registers with AGAS only after this, and nobody
    // can address it before (so no parcel to it goes through another
    // parcelport for want of this one). A peer that starts later greets this
    // one in turn, and is answered by the control thread.
    void node_memory::connect(
        membership_type& members, mailbox::mailbox_layout const& layout)
    {
        using mailbox::member_state;

        layout_ = layout;

        std::random_device random;
        std::uint64_t const token =
            (std::uint64_t(random()) << 32 | random()) | 1;
        // the token is the generation of this run: the parcelport's locality
        // carries it (see locality.hpp), so it is known before connect()
        // returns and the parcelport says where this PE is
        members.set_my_generation(token);

        std::size_t const n = blocks_.size();
        unsigned char* const mine = blocks_[rank_];

        // Nothing written in an earlier run may be read as new: clear the
        // mailboxes before anybody can learn that this run exists. The
        // control area stays, the peers that run write into it.
        std::memset(mine + control_size, 0, block_size(rank_) - control_size);

        // Forget what the peers wrote here in earlier runs before saying that
        // this one is ready: a token left by a peer that has died would look
        // like a greeting (and make it a member), and an address of the
        // host's block found later has to be that of the host running now.
        // Nobody greets this run before it is seen to run (its heartbeat,
        // which starts below), so nothing written for it is lost here. The
        // heartbeats stay: they are what tells who runs.
        for (std::size_t node = 0; node != n; ++node)
        {
            control& c = control_at(mine, node);
            put(c.token, 0);
            put(c.echo, 0);
            put(c.barrier, 0);
            put(c.settings, 0);
            put(c.dropped, 0);
            if (is_host(node) && !is_host(rank_))
                put(c.address, 0);
        }
        put(ready_at(mine), ready + rank_);

        // A node maps the host's block once the host has said where it is,
        // written by the host's control thread after the node cleared it
        // above. The host has to run, so this waits for it.
        auto const start = std::chrono::steady_clock::now();
        auto const timed_out = [&] {
            return std::chrono::steady_clock::now() - start > connect_timeout;
        };
        // The mapping is kept if HPX starts again in this process, but the
        // host may be another one by then: so this waits each time, and maps
        // the block again if it is somewhere else.
        host_address.resize(n, 0);
        for (std::size_t node = 0; node != n; ++node)
        {
            if (!is_host(node) || is_host(rank_))
                continue;
            std::uint64_t address;
            while ((address = get(control_at(mine, node).address)) == 0)
            {
                if (timed_out())
                {
                    HPX_THROW_EXCEPTION(hpx::error::network_error,
                        "blackhole::node_memory::connect",
                        "the host (peer {}) hasn't said where its block is "
                        "within {} s: it has to run before the nodes",
                        node, connect_timeout.count());
                }
                ::usleep(100);
            }
            if (blocks_[node] == nullptr ||
                ((address ^ host_address[node]) & ~run_bits) != 0)
            {
                // If it can't be mapped, this throws, and the next attempt
                // maps it in any case: the window may have been changed.
                host_address[node] = 0;
                unsigned char* const mapped =
                    map_host_block_(address & ~run_bits, node);
                if (blocks_[node] != nullptr)
                    ::munmap(blocks_[node], host_size);
                blocks_[node] = mapped;
            }
            host_address[node] = address;
        }

        // from here on the control thread reads and writes these
        tokens_.assign(n, 0);
        tokens_[rank_] = token;
        // nothing has run on the peers yet as far as this run knows: a peer
        // that is gone before it joined has nothing to reset either
        stopped_ = std::make_unique<std::atomic<bool>[]>(n);
        fenced_ = std::make_unique<std::atomic<std::uint64_t>[]>(n);
        barriers_ = 0;
        leaving_.store(false, std::memory_order_relaxed);
        reserved.assign(n, false);
        reserved[rank_] = true;
        dropped_sent.assign(n, 0);
        greeted.assign(n, false);
        host_ended.assign(n, false);
        host_ended_at.assign(n, {});
        host_waits.assign(n, false);
        greet_first = std::make_unique<std::atomic<bool>[]>(n);
        heartbeats.assign(n, heartbeat_seen{});
        auto const now = std::chrono::steady_clock::now();
        for (std::size_t node = 0; node != n; ++node)
        {
            heartbeats[node] =
                heartbeat_seen{heartbeat_of(mine, node), now, now};
        }
        last_step = now;
        members_ = &members;
        control_stop_.store(false, std::memory_order_relaxed);
        control_thread_ = std::thread(&node_memory::control_loop);

        // Which peers run: those whose heartbeat counts up. A node waits for
        // the host whatever it sees, it has said where its block is.
        std::vector<std::uint64_t> beats(n);
        for (std::size_t node = 0; node != n; ++node)
            beats[node] = heartbeat_of(mine, node);
        std::this_thread::sleep_for(liveness_window);
        std::vector<bool> runs(n);
        for (std::size_t node = 0; node != n; ++node)
        {
            runs[node] = node != rank_ &&
                (heartbeat_of(mine, node) != beats[node] ||
                    (is_host(node) && !is_host(rank_)));
        }

        // Have the control thread greet them (see greet)
        for (std::size_t node = 0; node != n; ++node)
        {
            if (runs[node])
                greet_first[node].store(true, std::memory_order_relaxed);
        }

        // Wait for each to answer, and to be a member here as well. A peer
        // with other settings doesn't make this one a member, but greets it
        // back with its settings: all peers have to use the same values.
        //
        // A peer that was seen to run may end meanwhile: one that is
        // leaving (its parcelport has stopped, it doesn't answer anymore)
        // when this one starts, or one that dies. It isn't waited for once
        // its run is over: its heartbeat reads 0 (it has ended in order, see
        // disconnect) or has stood still for peer_timeout_ (as in
        // control_step). It is absent here then.
        //
        // A peer that runs, but whose heartbeat has stood still while this
        // one watched (its control thread wasn't scheduled for
        // liveness_window), isn't among them: the control thread greets
        // it once it sees the heartbeat count up (see control_step). So does
        // one that was waited for here in vain but runs after all.
        for (std::size_t node = 0; node != n; ++node)
        {
            if (!runs[node])
                continue;
            std::uint64_t beat_seen = heartbeat_of(mine, node);
            auto beat_changed = std::chrono::steady_clock::now();
            while (get(control_at(mine, node).echo) != token ||
                members.state(node) != member_state::member)
            {
                std::uint64_t const beat = heartbeat_of(mine, node);
                auto const now = std::chrono::steady_clock::now();
                if (beat != beat_seen)
                {
                    beat_seen = beat;
                    beat_changed = now;
                }
                bool const over = beat == 0 || beat == host_block_given_back ||
                    (peer_timeout_.count() != 0 &&
                        now - beat_changed > peer_timeout_);
                // read before the settings, which a peer that refuses this
                // one because of them has written first
                bool const refused =
                    get(control_at(mine, node).dropped) == token;
                if (uniform_check_ && get(control_at(mine, node).token) != 0)
                {
                    std::uint64_t const theirs =
                        get(control_at(mine, node).settings);
                    if (theirs != settings_)
                    {
                        HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                            "blackhole::node_memory::connect",
                            "the settings of peer {} differ from those of "
                            "peer {}: {} (peer {}: {}); all peers must use "
                            "the same values",
                            rank_, node, describe_settings(settings_), node,
                            describe_settings(theirs));
                    }
                }
                // Its run is over, or it leaves and takes in nobody anymore,
                // or it doesn't take part with other settings, which this one
                // doesn't check (see control_step). Only after the settings
                // were compared: a node that refuses a host because of them
                // writes its last heartbeat right afterwards.
                if (over || refused)
                    break;
                if (timed_out())
                {
                    HPX_THROW_EXCEPTION(hpx::error::network_error,
                        "blackhole::node_memory::connect",
                        "peer {} runs, but hasn't answered peer {} within "
                        "{} s",
                        node, rank_, connect_timeout.count());
                }
                ::usleep(100);
            }
        }
    }

    // Greets the peer whose block is given with the token of this run, or
    // answers its greeting: the settings before the token, so that they
    // have arrived once the token has. A word saying that this peer has
    // dropped the peer's run (see control_step) is cleared first: one left
    // there was written by an earlier run of this peer, which dropped the
    // run of the peer that still runs (this process ended or was killed,
    // and has started again). The peer would take it for a drop by this
    // run, and wouldn't wait for this one in its final barrier. It is
    // cleared before the token, so that a peer that sees the token sees it
    // cleared.
    void node_memory::greet(unsigned char* block) noexcept
    {
        put(control_at(block, rank_).settings, settings_);
        put(control_at(block, rank_).dropped, 0);
        put(control_at(block, rank_).token, tokens_[rank_]);
    }

    // Clears the counters of the mailboxes between this peer and the given
    // one, right before a new run of that peer becomes a member. The mailbox
    // has reset the pair when it dropped the earlier run (reset_pair in
    // parcelport_mailbox's mailbox_array.hpp), but either side may have
    // written after that:
    //
    //  - this run into the block of the peer: the new run cleared its block
    //    when it started, and this one took the earlier run for a member
    //    until it saw the new token. Only this peer writes the two counters
    //    cleared there, all it wrote to the earlier run comes before this,
    //    and the new run reads them only once it has made this one a member,
    //    after which this one has sent nothing yet.
    //  - the earlier run into this block, if its heartbeat only stood still
    //    (see stopped()). It has ended now, as one process runs on a node.
    //    The new run writes these two counters, but not before it has been
    //    greeted. If this peer has greeted it already (both have started at
    //    about the same time), it may have sent something: the counters are
    //    left alone then. The new run has cleared the token here when it
    //    started, before it wrote its own, so the token tells whether that
    //    greeting has reached this run of the peer or an earlier one. What an
    //    earlier run has left was cleared before the greeting in that case
    //    (see control_step).
    void node_memory::clear_pair(std::size_t const node) noexcept
    {
        // Ordered before what follows: greet() has a fence, and the peer
        // becomes a member here with a release.
        std::size_t const n = layout_.num_pes;
        unsigned char* const theirs = blocks_[node];
        clear_counter(theirs, layout_.produced_offset(), rank_ * n + node);
        clear_counter(theirs, layout_.consumed_offset(), node * n + rank_);

        bool const may_have_sent =
            get(control_at(theirs, rank_).token) == tokens_[rank_];
        if (!may_have_sent)
            clear_received(node);
    }

    // Clears the two counters that the given peer writes into this block: the
    // pages it has produced for this one, and those of this one it has
    // consumed. Only while the peer can't have seen this run's token.
    void node_memory::clear_received(std::size_t const node) noexcept
    {
        std::size_t const n = layout_.num_pes;
        unsigned char* const mine = blocks_[rank_];
        clear_counter(mine, layout_.produced_offset(), node * n + rank_);
        clear_counter(mine, layout_.consumed_offset(), rank_ * n + node);
    }

    // Whether nothing new may be written into the block of the given peer
    // anymore: on a node, a host that has ended (see host_ended for what is
    // still written then), or that was taken for dead after it was admitted
    // (only the word that it was dropped). It is never admitted again then.
    bool node_memory::host_is_over(std::size_t const node) noexcept
    {
        return is_host(node) && !is_host(rank_) &&
            (host_ended[node] ||
                (tokens_[node] != 0 &&
                    stopped_[node].load(std::memory_order_relaxed)));
    }

    // On a node: whether a new host has started since the given one was
    // greeted, given the heartbeat read. That one counts from the start again,
    // and has written another address (see run_bits). It may have the same
    // block, but this node isn't admitted there, and mustn't write into it.
    bool node_memory::new_host_runs(
        std::size_t const node, std::uint64_t const beat) noexcept
    {
        std::uint64_t const address =
            get(control_at(blocks_[rank_], node).address);
        return (beat != 0 && beat < heartbeats[node].value) ||
            (address != 0 && address != host_address[node]);
    }

    void node_memory::set_idle_check(hpx::function<bool(std::size_t)> idle)
    {
        std::lock_guard<std::mutex> l(idle_check_mtx);
        idle_check = HPX_MOVE(idle);
    }

    // Whether the mailbox writes nothing anymore into the block of a peer that
    // isn't a member anymore: it was started over (reset_gone_peers in
    // parcelport_mailbox's peer_reset.hpp), or it could be. On the control
    // thread only.
    bool node_memory::mailbox_is_idle(std::size_t const node) noexcept
    {
        using mailbox::member_state;

        member_state const state = members_->state(node);
        if (state != member_state::gone)
            return state == member_state::absent;

        std::lock_guard<std::mutex> l(idle_check_mtx);
        return idle_check && idle_check(node);
    }

    // On a node: the last this run writes into the block of the given host,
    // whether it has ended or not. Nothing is written if the host doesn't
    // wait for it (see host_waits).
    void node_memory::write_last_heartbeat(std::size_t const node) noexcept
    {
        if (!host_waits[node])
            return;
        host_waits[node] = false;
        std::lock_guard<std::mutex> l(last_heartbeat_mtx);
        put(control_at(blocks_[node], rank_).heartbeat, 0);
    }

    // The control thread: once per control_period, until disconnect().
    void node_memory::control_loop()
    {
        while (!control_stop_.load(std::memory_order_acquire))
        {
            control_step();
            std::this_thread::sleep_for(control_period);
        }
    }

    // Tells the peers that this one runs, and answers the peers that greet
    // it (see connect). Runs on the control thread only.
    void node_memory::control_step()
    {
        using mailbox::member_state;

        std::size_t const n = blocks_.size();
        unsigned char* const mine = blocks_[rank_];
        auto const now = std::chrono::steady_clock::now();
        ++heartbeat_;

        auto const previous_step = last_step;
        last_step = now;

        for (std::size_t node = 0; node != n; ++node)
        {
            unsigned char* const block = blocks_[node];
            if (node == rank_ || block == nullptr)
                continue;

            // nothing is written into memory a node hasn't reserved
            if (!reserved[node])
            {
                if (get(ready_at(block)) != ready + node)
                    continue;
                reserved[node] = true;
                if (is_host(rank_))
                    watch_for_end(node, rank_, host_noc_address_ & run_bits);
            }

            // Whether HPX has fenced this run (see fenced()). Read before the
            // heartbeat (acquire): if the next step reads another heartbeat,
            // that one has arrived after this fence.
            bool is_fenced = tokens_[node] != 0 &&
                fenced_[node].load(std::memory_order_acquire) == tokens_[node];

            std::uint64_t const beat = heartbeat_of(mine, node);

            // A host has ended if its heartbeat reads 0 (see disconnect and
            // host_keeper.hpp), if its block was given back, or if a new host
            // runs (see new_host_runs).
            bool const from_node = is_host(node) && !is_host(rank_);
            if (from_node)
            {
                bool const is_there =
                    beat != host_block_given_back && !new_host_runs(node, beat);
                if (!host_ended[node] && (beat == 0 || !is_there))
                {
                    host_ended[node] = true;
                    host_ended_at[node] = now;
                }
                // the block of a host that has ended is there only while its
                // heartbeat reads 0
                if (host_ended[node] && (beat != 0 || !is_there))
                    host_waits[node] = false;
            }

            // The heartbeat goes on after the host has ended until the
            // mailbox has stopped writing there, so that the host's keeper
            // knows that this one may still write (see below).
            if (!host_is_over(node) ||
                (host_ended[node] && host_waits[node] &&
                    !mailbox_is_idle(node)))
            {
                put(control_at(block, rank_).heartbeat, heartbeat_);
                host_waits[node] = from_node;
            }

            // The host says where its block is to every node that has
            // cleared it: a node that starts (see connect).
            if (is_host(rank_) &&
                get(control_at(block, rank_).address) != host_noc_address_)
            {
                put(control_at(block, rank_).address, host_noc_address_);
            }

            // A peer that takes part, but whose heartbeat has stood still
            // for peer_timeout_ (less if HPX has fenced it, see below), has
            // died without anybody telling (its process was killed, its node
            // reset): its run is over, and it becomes gone, as when HPX has
            // disconnected it. Its control thread writes the heartbeat every
            // control_period, also while all its worker threads are busy, so
            // only a peer that doesn't run anymore (or is stopped, e.g. in a
            // debugger) stands still. A peer that is absent is never made gone:
            // its heartbeat is only what an earlier run left.
            heartbeat_seen& seen = heartbeats[node];
            if (beat != seen.value)
            {
                // Counting up again after it stood still: from now on. Only
                // the time until the previous step counts: if this thread
                // itself wasn't scheduled since, that says nothing about the
                // peer, and mustn't delay the greeting below.
                if (previous_step - seen.changed > liveness_window)
                    seen.counting = now;
                seen.value = beat;
                seen.changed = now;

                // It runs, whatever HPX has found: the fence is forgotten.
                // Not one that the previous step hasn't seen yet: the peer
                // may have written this heartbeat before that fence, and be
                // silent since.
                if (seen.fenced)
                {
                    fenced_[node].store(0, std::memory_order_relaxed);
                    is_fenced = false;
                }
            }
            seen.fenced = is_fenced;

            // sooner if HPX has fenced this run
            std::chrono::seconds const timeout = is_fenced ?
                (std::min) (peer_timeout_, fenced_window) :
                peer_timeout_;
            bool const silent =
                timeout.count() != 0 && now - seen.changed > timeout;
            if (silent)
            {
                // Its run is taken for dead, whoever has made it gone (also
                // HPX, with hpx::force_disconnect): its counters may be
                // reset (see stopped()).
                stopped_[node].store(true, std::memory_order_relaxed);
            }

            // A peer that has ended (its heartbeat reads 0, see disconnect)
            // without entering its final barrier: its start has failed after
            // this one had made it a member (another peer didn't answer it).
            // Or a node that still runs, but has dropped this host.
            // It is over at once, also if peer_timeout_ is zero. One that
            // has entered the barrier is dropped by the mailbox, once HPX has
            // disconnected it and all it has sent was read. A host that was
            // replaced by a new one has ended as well. A host that has entered
            // the barrier is dropped here, too, if the mailbox hasn't done so
            // after host_drain_time, as its block isn't kept forever, and at
            // once if its block is gone.
            bool const drained = host_ended[node] &&
                (beat != 0 || now - host_ended_at[node] > host_drain_time);
            if ((beat == 0 || host_ended[node]) &&
                (!finished(node) || drained) &&
                members_->state(node) != member_state::absent)
            {
                stopped_[node].store(true, std::memory_order_relaxed);
                if (members_->make_gone(node))
                {
                    std::fprintf(stderr,
                        "blackhole: peer %zu: peer %zu has ended without "
                        "leaving, or has dropped this one\n",
                        rank_, node);
                    continue;
                }
            }
            if (silent && members_->make_gone(node))
            {
                std::fprintf(stderr,
                    "blackhole: peer %zu: the heartbeat of peer %zu has "
                    "stood still for %lld s%s, it is taken for dead\n",
                    rank_, node, static_cast<long long>(timeout.count()),
                    is_fenced ? " and HPX has fenced it" : "");
                continue;
            }

            // A peer that has dropped this run while this one still takes it
            // for a member (or one that joins): it has taken this one for
            // dead, as this one's heartbeat stood still there for its
            // peer_timeout, or less if HPX had fenced this one there (this
            // process was stopped, e.g. in a debugger, or wasn't scheduled),
            // and it has reset the pair. A false alarm, as this one runs.
            // That run of the peer doesn't admit this one again (it has seen
            // this run's token, see below), and it writes nothing into this
            // block anymore but its heartbeat (see dropped). So the link
            // between the two is down for good: the peer becomes gone here
            // as well, and stopped, so that the mailbox fails the messages to
            // it and resets the pair here, and the parcel handler sends the
            // parcels still queued and the next ones through another
            // parcelport, if one reaches it (see resend_parcels and
            // reachability_changed of HPX's parcelhandler). Without this, the
            // sends to it would stall, as it doesn't give credits back
            // anymore. The localities themselves are still there: only this
            // parcelport doesn't connect them anymore.
            //
            // The peer also says so if this one has greeted it when it was
            // about to leave: it doesn't admit this one then.
            //
            // Not while this one leaves: the peers drop it then once they
            // have read all it sent, which its final barrier waits for (see
            // barrier). A word left by an earlier run of the peer is cleared
            // by the peer's next run before it greets this one (see greet),
            // so it is never taken for a drop by the new run.
            if (!leaving_.load(std::memory_order_relaxed) &&
                get(control_at(mine, node).dropped) == tokens_[rank_])
            {
                stopped_[node].store(true, std::memory_order_relaxed);
                if (members_->make_gone(node))
                {
                    std::fprintf(stderr,
                        "blackhole: peer %zu: peer %zu has dropped this one: "
                        "it leaves, or this one's heartbeat stood still there "
                        "for longer than hpx.parcel.blackhole.peer_timeout, or "
                        "than a second if HPX had fenced it. The two don't "
                        "exchange messages anymore\n",
                        rank_, node);
                    continue;
                }
            }

            // Its block is about to go away: no word that it was dropped, no
            // greeting, only the last heartbeat, once the mailbox has stopped
            // writing there.
            if (host_ended[node])
            {
                if (mailbox_is_idle(node))
                    write_last_heartbeat(node);
                continue;
            }

            // A run of the peer that was a member and has been dropped by
            // the mailbox: it has left (or died), and the mailbox has read
            // what it sent and has reset the pair, so it is absent again
            // with the token seen last. Nothing but the heartbeat is written
            // into its memory from now on (the mailbox stops writing credits
            // into it once it isn't reachable). Tell it, once, so that its
            // final barrier doesn't wait for this one: after hpx::disconnect
            // this one doesn't stop with it. The state was loaded after the
            // reset (acquire), so the writes into its memory before are
            // ordered before this one.
            //
            // A host is told only when it has just been seen to run: one that
            // was silent may be dead, and its block gone, if its keeper was
            // killed as well. This is the last this run writes there, so the
            // heartbeat of 0 follows, and the keeper doesn't wait for it.
            if (tokens_[node] != 0 && dropped_sent[node] != tokens_[node] &&
                members_->state(node) == member_state::absent &&
                (!from_node || seen.changed == now))
            {
                put(control_at(block, rank_).dropped, tokens_[node]);
                dropped_sent[node] = tokens_[node];

                // Also a host that has left while it still runs is over for
                // this run, so that no heartbeat follows the last one. A new
                // run of it clears this when it joins.
                if (from_node)
                    stopped_[node].store(true, std::memory_order_relaxed);
                write_last_heartbeat(node);
            }

            // a run of the peer that hasn't been answered yet has greeted
            // this one
            std::uint64_t const theirs = get(control_at(mine, node).token);

            // Greet, once, a peer that runs and has neither greeted this one
            // nor been answered by it: one that connect() has seen to run, or
            // one it has missed, as the peer's heartbeat stood still while
            // connect() watched. The latter doesn't greet this one, as it ran
            // before; it answers as it answers a peer that starts. One that
            // starts after this one greets this one itself within
            // liveness_window, before late_greeting has passed. Peers that
            // have exchanged tokens with this one before (tokens_ isn't 0)
            // aren't greeted: one that has been dropped stays dropped, and
            // greeting it again would clear the word that tells it so.
            bool const late =
                seen.changed == now && now - seen.counting > late_greeting;
            if (theirs == 0 && !greeted[node] && tokens_[node] == 0 &&
                (late || greet_first[node].load(std::memory_order_relaxed)) &&
                members_->state(node) == member_state::absent)
            {
                // Nobody has this run's token yet, so whatever is counted
                // here was written by an earlier run of the peer, which took
                // this one for its predecessor.
                clear_received(node);
                greet(block);
                greeted[node] = true;
            }

            if (theirs == 0 || theirs == get(tokens_[node]))
                continue;

            // A new run of a peer this one has exchanged messages with: the
            // earlier run is over. Its messages stop, and once none is in
            // progress the mailbox resets the counters of the pair and makes
            // it absent (reset_gone_peers() in parcelport_mailbox's
            // peer_reset.hpp). Until then the new run waits for its answer,
            // and this looks again next time.
            // One process runs on a node: a new run means that the earlier
            // one has ended, and writes nothing here anymore (see stopped()).
            // Also if this one leaves or the settings differ: the final
            // barrier would wait for the earlier run otherwise.
            stopped_[node].store(true, std::memory_order_relaxed);
            if (members_->make_gone(node))
                continue;
            if (members_->state(node) != member_state::absent)
                continue;

            // This one leaves: it doesn't take part long enough for a new
            // member. With the token taken, the peer is told next time that
            // it was dropped (above), and goes on without this one (see
            // connect).
            if (leaving_.load(std::memory_order_relaxed))
            {
                hpx::atomic_ref<std::uint64_t>(tokens_[node])
                    .store(theirs, std::memory_order_release);
                continue;
            }

            // The settings were written before its token, so they have
            // arrived. With other settings it isn't answered, only greeted
            // back, so that it can tell why: it stops (see connect), and is
            // greeted again if it starts again.
            if (uniform_check_ &&
                get(control_at(mine, node).settings) != settings_)
            {
                // tokens_ is read by barrier() on another thread, see there
                hpx::atomic_ref<std::uint64_t>(tokens_[node])
                    .store(theirs, std::memory_order_release);
                greet(block);
                std::fprintf(stderr,
                    "blackhole: peer %zu: peer %zu has other settings "
                    "(%s, here: %s), it doesn't take part\n",
                    rank_, node,
                    describe_settings(get(control_at(mine, node).settings))
                        .c_str(),
                    describe_settings(settings_).c_str());
                continue;
            }

            // Absent, with nothing left of an earlier run: clear what was
            // written since (see clear_pair), greet it back, the settings
            // first, make it a member, and only then answer it, see connect.
            //
            // Its token is its generation in the membership (join), which
            // the localities of its run carry. The change fails if an HPX
            // worker thread has changed its state meanwhile; its token isn't
            // taken then, so that its greeting is looked at again next time.
            // barrier() reads tokens_ only for members, see there.
            clear_pair(node);
            if (!members_->join(node, theirs))
            {
                continue;
            }
            hpx::atomic_ref<std::uint64_t>(tokens_[node])
                .store(theirs, std::memory_order_release);
            // the new run writes here from now on
            stopped_[node].store(false, std::memory_order_relaxed);
            // The heartbeat of the new run counts from now: one read twice
            // by chance (both count every control_period) doesn't stand
            // still yet.
            seen.changed = now;
            greet(block);
            // Answered only if it is a member: an HPX worker thread may have
            // made it gone meanwhile (it has disconnected it), and a peer that
            // sees its token echoed takes this one for a member.
            if (members_->change(
                    node, member_state::joining, member_state::member))
            {
                put(control_at(block, rank_).echo, theirs);
            }
        }
    }

    void node_memory::disconnect() noexcept
    {
        if (!control_thread_.joinable())
            return;
        control_stop_.store(true, std::memory_order_release);
        control_thread_.join();
        members_ = nullptr;

        // This run is over: a heartbeat of 0 tells the peers, so that one
        // that joins now doesn't wait for an answer from this one (see
        // connect). The control thread counts from 1, so a run never writes
        // 0 before. Only into the blocks it wrote its heartbeat into. That of
        // a host that is over is there only while the host's heartbeat reads
        // 0. One that was only silent may have died together with its keeper.
        for (std::size_t node = 0; node != blocks_.size(); ++node)
        {
            if (node == rank_ || blocks_[node] == nullptr || !reserved[node])
                continue;
            if (is_host(node) && !is_host(rank_))
            {
                std::uint64_t const beat = heartbeat_of(blocks_[rank_], node);
                if (!new_host_runs(node, beat) &&
                    (beat == 0 ||
                        (!host_is_over(node) && beat != host_block_given_back)))
                {
                    write_last_heartbeat(node);
                }
                continue;
            }
            put(control_at(blocks_[node], rank_).heartbeat, 0);
        }
    }

    // Runs when the parcelport's factory is destroyed, after the runtime
    // has stopped: nothing writes through the window anymore.
    void node_memory::finalize() noexcept
    {
        if (!host_window_found.saved)
            return;
        host_window_found.saved = false;

        // As in map_host_with_dev_mem, which needed root as well. Nothing
        // can be done about a failure while the process ends: the window
        // then stays as it is, as before this function existed.
        int const mem = ::open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
        if (mem < 0)
            return;
        void* const registers =
            ::mmap(nullptr, control_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                mem, static_cast<off_t>(window_config));
        ::close(mem);    // the mapping stays
        if (registers == MAP_FAILED)
            return;
        auto* const c = static_cast<std::uint32_t volatile*>(registers) +
            large_window_config + 3 * host_window;
        for (std::size_t i = 0; i != 3; ++i)
            c[i] = host_window_found.config[i];
        // the configuration has arrived once it can be read back
        (void) c[0];
        hpx::atomic_thread_fence(std::memory_order_seq_cst);
        ::munmap(registers, control_size);
    }

    // The parcelport calls this barrier once, in do_stop: there is none at
    // start, peers join instead (see connect). So a peer that has entered it
    // has published all it will send.
    bool node_memory::finished(std::size_t const node) noexcept
    {
        return get(control_at(blocks_[rank_], node).barrier) ==
            get(tokens_[node]) + 1;
    }

    // A peer that has finished writes only its heartbeat into this block,
    // which the mailbox doesn't read. The flag is set by the control thread
    // (see control_step); relaxed is enough: it publishes nothing.
    bool node_memory::stopped(std::size_t const node) noexcept
    {
        return finished(node) || stopped_[node].load(std::memory_order_relaxed);
    }

    // Relaxed is enough: only a hint, which publishes nothing (the control
    // thread's acquire only orders its own reads). Not before connect() has
    // set up the peers.
    void node_memory::fenced(
        std::size_t const node, std::uint64_t const token) noexcept
    {
        if (fenced_ && node < blocks_.size() && node != rank_)
        {
            fenced_[node].store(token, std::memory_order_relaxed);
        }
    }

    // Among the members only: the others don't take part, and a member that
    // stops being one while this waits isn't waited for. Neither is a member
    // that has dropped this one: once this one has left with
    // hpx::disconnect, the others go on and never enter this barrier, they
    // drop it instead once they have read all it sent (see control_step).
    //
    // That this one has entered it is told to the peers that leave as well:
    // they don't wait for it here, but they read it as finished (see
    // finished()), which is what makes this one gone for them once they have
    // read all it sent. When several peers leave at once, each sees the
    // others leave: told only to the members, none of them would learn that
    // the others have finished, and their sends to each other would stall
    // until the heartbeat timeout made them gone.
    //
    // Only peers that were told are waited for: the control thread may just
    // be admitting one more (it admits none after that). That one doesn't
    // know that this one leaves, and drops it once this one has ended.
    void node_memory::barrier() noexcept
    {
        if (members_ == nullptr)
            return;

        // from now on the peers drop this one in order (see control_step)
        leaving_.store(true, std::memory_order_relaxed);
        ++barriers_;
        std::vector<bool> told(blocks_.size());
        for (std::size_t node = 0; node != blocks_.size(); ++node)
        {
            // The control thread writes the last heartbeat into the block of a
            // host only once the host isn't reachable, and under this lock: so
            // nothing is written here after it.
            std::lock_guard<std::mutex> l(last_heartbeat_mtx);
            if (!members_->reachable(node))
                continue;
            told[node] = true;
            put(control_at(blocks_[node], rank_).barrier,
                tokens_[rank_] + barriers_);
        }
        for (std::size_t node = 0; node != blocks_.size(); ++node)
        {
            // how far that node is ahead, a huge number for an old token
            auto& theirs = control_at(blocks_[rank_], node).barrier;
            auto& dropped = control_at(blocks_[rank_], node).dropped;
            while (told[node] && members_->is_member(node) &&
                get(theirs) - (get(tokens_[node]) + barriers_) > 1 &&
                get(dropped) != tokens_[rank_])
            {
                ::usleep(10);
            }
        }
    }

    std::string node_memory::get_processor_name()
    {
        return asio::ip::host_name();
    }
}    // namespace hpx::parcelset::policies::blackhole

#endif
