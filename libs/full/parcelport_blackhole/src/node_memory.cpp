//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/errors.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/runtime_configuration.hpp>
#include <hpx/modules/type_support.hpp>
#include <hpx/modules/util.hpp>
#include <hpx/parcelport_blackhole/node_memory.hpp>

#include <asio/ip/host_name.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

namespace hpx::parcelset::policies::blackhole {

    std::size_t node_memory::rank_ = 0;
    std::vector<unsigned char*> node_memory::blocks_;
    std::vector<std::uint64_t> node_memory::tokens_;
    std::uint64_t node_memory::barriers_ = 0;
    std::uint64_t node_memory::settings_ = 0;
    bool node_memory::uniform_check_ = true;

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

        // The same memory without caches is this much lower: its uncached
        // alias. Through the block's own address, accesses go through the L3
        // cache of the node that owns it, also those over the network.
        constexpr std::uint64_t uncached_alias = 0x400000000000;

        // A window maps 128 GB of the address space of another tile into that
        // of this one, uncached: 24 to 27 for the blocks, 28 to 31 for their
        // aliases (as bh_nodes sets them up).
        constexpr std::size_t first_window = 24;
        constexpr std::size_t first_alias_window = 28;
        constexpr int window_shift = 37;
        constexpr std::uint64_t windows = 0x80430000000;
        constexpr std::uint64_t window_config = 0x2ff00000;
        constexpr std::size_t large_window_config = 0xe00 / 4;
        constexpr std::uint64_t noc_registers = 0x20056000;
        constexpr std::size_t noc_node_id = 0x44 / 4;

        // one for each other node, written by that node
        struct alignas(64) control
        {
            std::uint64_t token;       // random number of its current run
            std::uint64_t echo;        // the token it has received from here
            std::uint64_t barrier;     // its token plus the number of barriers
            std::uint64_t settings;    // see settings_value
        };

        // The settings that all nodes have to agree on. A node that hasn't
        // written them, or a program of another version, gives another value.
        constexpr std::uint64_t settings_tag = 0x5e7700000000;
        constexpr std::uint64_t checksum_bit = 1;
        constexpr std::uint64_t uncached_bit = 2;
        constexpr std::uint64_t settings_value(
            bool checksum, bool uncached) noexcept
        {
            return settings_tag | (checksum ? checksum_bit : 0) |
                (uncached ? uncached_bit : 0);
        }

        // for a message: the settings as they are in the configuration
        std::string settings_text(std::uint64_t const value)
        {
            if ((value & ~(checksum_bit | uncached_bit)) != settings_tag)
                return "unknown";
            return hpx::util::format("hpx.parcel.blackhole.checksum={}, "
                                     "hpx.parcel.blackhole.uncached={}",
                (value & checksum_bit) != 0 ? 1 : 0,
                (value & uncached_bit) != 0 ? 1 : 0);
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

        std::uint64_t get(std::uint64_t& value) noexcept
        {
            return hpx::atomic_ref<std::uint64_t>(value).load(
                std::memory_order_acquire);
        }
        void put(std::uint64_t& to, std::uint64_t value) noexcept
        {
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
            hpx::atomic_ref<std::uint64_t>(to).store(
                value, std::memory_order_relaxed);
        }

        [[noreturn]] void fail(std::string const& what)
        {
            HPX_THROW_EXCEPTION(hpx::error::network_error,
                "blackhole::node_memory", "{} ({})", what,
                std::strerror(errno));
        }

        unsigned char* map(int fd, std::size_t size, std::uint64_t address,
            char const* what = "can't map the memory of a node")
        {
            void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                fd, static_cast<off_t>(address));
            if (p == MAP_FAILED)
                fail(what);
            return static_cast<unsigned char*>(p);
        }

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
    }    // namespace

    void node_memory::init(util::runtime_configuration& cfg)
    {
        auto const setting = [&](char const* name) {
            return hpx::util::get_entry_as<std::size_t>(
                cfg, std::string("hpx.parcel.blackhole.") + name, 0);
        };
        std::size_t const nodes = setting("nodes");
        if (cfg.mode_ == hpx::runtime_mode::local || nodes < 2 ||
            setting("enable") == 0)
        {
            cfg.add_entry("hpx.parcel.blackhole.enable", "0");
            blocks_.clear();
            return;
        }
        if (enabled())
            return;    // called twice

        rank_ = setting("rank");
        // The blocks through their uncached aliases: all nodes have to use
        // the same way, as the L2CPU's documentation advises against mixing
        // them.
        bool const uncached = setting("uncached") != 0;
        settings_ = settings_value(hpx::util::get_entry_as<int>(cfg,
                                       "hpx.parcel.blackhole.checksum", 1) != 0,
            uncached);
        uniform_check_ = hpx::util::get_entry_as<int>(
                             cfg, "hpx.parcel.blackhole.uniform_check", 1) != 0;
        // The driver for the memory that the nodes share, if it is loaded. It
        // needs no root, and has set up the windows and checked the hardware.
        constexpr char const* driver = "/dev/bh-nodes";
        std::string device = cfg.get_entry("hpx.parcel.blackhole.device", "");
        if (device.empty())
            device = ::access(driver, F_OK) == 0 ? driver : "/dev/mem";
        bool const with_driver = device == driver;
        bool const on_card = with_driver || device == "/dev/mem";
        if (rank_ >= nodes || (on_card && nodes > std::size(tiles)))
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "blackhole::node_memory",
                "invalid hpx.parcel.blackhole.rank or nodes");
        }

        // for testing without a card the blocks are files, in shared memory
        auto const open = [&](std::size_t node) {
            std::string const name =
                on_card ? device : device + "." + std::to_string(node);
            int const fd = ::open(name.c_str(),
                O_RDWR | O_SYNC | O_CLOEXEC | (on_card ? 0 : O_CREAT), 0600);
            if (fd < 0 || (!on_card && ::ftruncate(fd, size) != 0))
                fail("can't open " + name);
            return fd;
        };

        // One program at a time. The lock is released when the process ends,
        // but sometimes only shortly after that: wait for up to 5 seconds.
        int const own = open(rank_);
        for (int tries = 0; ::flock(own, LOCK_EX | LOCK_NB) != 0; ++tries)
        {
            if (tries == 500)
                fail("another program uses the memory of this node");
            ::usleep(10000);
        }

        std::vector<unsigned char*> blocks(nodes);
        if (!on_card)
        {
            for (std::size_t node = 0; node != nodes; ++node)
            {
                int const fd = node == rank_ ? own : open(node);
                blocks[node] = map(fd, size, 0);
                if (node != rank_)
                    ::close(fd);
            }
        }
        else if (with_driver)
        {
            char number = 0;
            if (::read(own, &number, 1) != 1)
                fail("can't read the number of this node");
            if (number != static_cast<char>('0' + rank_))
            {
                HPX_THROW_EXCEPTION(hpx::error::network_error,
                    "blackhole::node_memory", "this is node {}, not {}", number,
                    rank_);
            }
            // the aliases follow the blocks of the four nodes
            std::size_t const first = uncached ? std::size(tiles) : 0;
            for (std::size_t node = 0; node != nodes; ++node)
            {
                blocks[node] = map(own, size, (first + node) * size,
                    uncached ? "can't map the uncached alias of the memory of "
                               "a node (is bh_nodes too old?)" :
                               "can't map the memory of a node");
            }
        }
        else
        {
            check_hardware(own, rank_);
            void* const registers = map(own, control_size, window_config);
            auto* const config =
                static_cast<std::uint32_t volatile*>(registers);
            for (std::size_t node = 0; node != nodes; ++node)
            {
                std::uint64_t address =
                    tiles[node].address - (uncached ? uncached_alias : 0);
                if (node != rank_)
                {
                    std::size_t const window =
                        (uncached ? first_alias_window : first_window) + node;
                    auto* const c = config + large_window_config + 3 * window;
                    c[0] = static_cast<std::uint32_t>(address >> window_shift);
                    c[1] = 8 | tiles[node].y << 6;    // not posted
                    c[2] = 0;
                    address &= (std::uint64_t(1) << window_shift) - 1;
                    address += windows + (window << window_shift);
                }
                blocks[node] = map(own, size, address);
            }
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
        }
        blocks_ = HPX_MOVE(blocks);
    }

    // Tokens tell the current run from earlier ones: a node that returns the
    // token of this run is running now, and its earlier programs have ended.
    void node_memory::connect()
    {
        std::random_device random;
        std::uint64_t const token =
            (std::uint64_t(random()) << 32 | random()) | 1;

        std::size_t const n = blocks_.size();
        unsigned char* const mine = blocks_[rank_];
        put(ready_at(mine), ready + rank_);

        tokens_.assign(n, 0);
        std::vector<bool> greeted(n), done(n);
        done[rank_] = true;

        auto const start = std::chrono::steady_clock::now();
        while (std::find(done.begin(), done.end(), false) != done.end())
        {
            for (std::size_t node = 0; node != n; ++node)
            {
                if (done[node])
                    continue;

                // don't write before it is known that the memory is reserved
                auto* const block = blocks_[node];
                if (!greeted[node])
                {
                    if (get(ready_at(block)) != ready + node)
                        continue;
                    put(control_at(block, rank_).settings, settings_);
                    put(control_at(block, rank_).token, token);
                    greeted[node] = true;
                }

                // in this order: once the echo is right the token is as well
                bool const answered = get(control_at(mine, node).echo) == token;
                std::uint64_t const theirs = get(control_at(mine, node).token);
                if (theirs != tokens_[node])
                {
                    tokens_[node] = theirs;
                    put(control_at(block, rank_).echo, theirs);
                }
                done[node] = answered;
            }

            if (std::chrono::steady_clock::now() - start >
                std::chrono::seconds(60))
            {
                HPX_THROW_EXCEPTION(hpx::error::network_error,
                    "blackhole::node_memory::connect",
                    "not all {} nodes have started", n);
            }
            ::usleep(100);
        }

        // Each node wrote its settings before its token, so they have arrived
        // by now. All nodes compare them, so either all stop or none does.
        for (std::size_t node = 0; uniform_check_ && node != n; ++node)
        {
            std::uint64_t const theirs = get(control_at(mine, node).settings);
            if (node != rank_ && theirs != settings_)
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "blackhole::node_memory::connect",
                    "the settings of node {} differ from those of node {}: "
                    "{} (node {}: {}); all nodes must use the same values",
                    rank_, node, settings_text(settings_), node,
                    settings_text(theirs));
            }
        }

        // nobody writes anything else before all have left the barrier
        tokens_[rank_] = token;
        barriers_ = 0;
        std::memset(mine + control_size, 0, size - control_size);
        barrier();
    }

    void node_memory::barrier() noexcept
    {
        ++barriers_;
        for (std::size_t node = 0; node != blocks_.size(); ++node)
        {
            put(control_at(blocks_[node], rank_).barrier,
                tokens_[rank_] + barriers_);
        }
        for (std::size_t node = 0; node != blocks_.size(); ++node)
        {
            // how far that node is ahead, a huge number for an old token
            auto& theirs = control_at(blocks_[rank_], node).barrier;
            while (get(theirs) - (tokens_[node] + barriers_) > 1)
                ::usleep(10);
        }
    }

    std::string node_memory::get_processor_name()
    {
        return asio::ip::host_name();
    }
}    // namespace hpx::parcelset::policies::blackhole

#endif
