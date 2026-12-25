//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/core_lock.hpp>
#include <hpx/async_tensix/detail/tensix_tile.hpp>
#include <hpx/async_tensix/device_memory.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/type_support.hpp>

#include "l2cpu_window.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

namespace hpx::tensix::experimental {

    namespace detail {

        void use_all_cpus() noexcept
        {
            cpu_set_t all;
            CPU_ZERO(&all);
            for (int i = 0; i != CPU_SETSIZE; ++i)
                CPU_SET(i, &all);
            ::sched_setaffinity(0, sizeof(all), &all);
        }

        namespace {

            struct simulated_cores
            {
                std::mutex mtx;
                std::vector<std::uint32_t*> words;    // nullptr: free

                static simulated_cores& get()
                {
                    static simulated_cores cores;
                    return cores;
                }
            };
        }    // namespace

        std::uint32_t add_simulated_core(std::uint32_t* words)
        {
            auto& cores = simulated_cores::get();
            std::lock_guard<std::mutex> l(cores.mtx);
            auto it =
                std::find(cores.words.begin(), cores.words.end(), nullptr);
            if (it == cores.words.end())
                it = cores.words.insert(it, nullptr);
            *it = words;
            return static_cast<std::uint32_t>(it - cores.words.begin());
        }

        void remove_simulated_core(std::uint32_t const position) noexcept
        {
            auto& cores = simulated_cores::get();
            std::lock_guard<std::mutex> l(cores.mtx);
            cores.words[position] = nullptr;
        }

        std::uint32_t* find_simulated_core(std::uint32_t const position)
        {
            auto& cores = simulated_cores::get();
            std::lock_guard<std::mutex> l(cores.mtx);
            return cores.words[position];
        }
    }    // namespace detail

    device_memory::~device_memory() = default;

    std::uint32_t device_memory::data_end() const noexcept
    {
        return l1_size;
    }

    completion_slot device_memory::completion_reports()
    {
        return {};
    }

    ///////////////////////////////////////////////////////////////////////////
    namespace {

        using namespace detail::l2cpu;

        using detail::check;
        using detail::registers_window;

        // one window for each core, none of them the registers', and all of
        // them below the ones bh_nodes reserves
        static_assert(detail::l1_window(1, 2) == detail::first_l1_window);
        static_assert(detail::l1_window(14, 11) ==
            detail::first_l1_window + detail::l1_windows - 1);
        static_assert(detail::l1_window(14, 11) < 160);

        // The registers of a Tensix core. They are used only to set the core
        // up, and to start and stop it, so all cores share one window, which
        // is pointed at the core for each access.
        class shared_registers
        {
        public:
            shared_registers(file const& memory, std::uint32_t const position)
              : lock_("/run/hpx-tensix-registers", O_CREAT)
              , window_(memory, registers_window)
              , position_(position)
            {
            }

            void write(std::uint32_t const address, std::uint32_t const* from,
                std::size_t const n)
            {
                locked const l(lock_);
                window_.point_at(position_, address);
                std::copy_n(from, n, window_.at(address));
                hpx::atomic_thread_fence(std::memory_order_seq_cst);

                // Reading a register back makes sure that the writes have
                // arrived before the window moves on.
                [[maybe_unused]] std::uint32_t const arrived =
                    *window_.at(address);
                hpx::atomic_thread_fence(std::memory_order_seq_cst);
            }
            void read(std::uint32_t const address, std::uint32_t* to,
                std::size_t const n)
            {
                locked const l(lock_);
                window_.point_at(position_, address);
                std::copy_n(window_.at(address), n, to);
                hpx::atomic_thread_fence(std::memory_order_seq_cst);
            }

        private:
            // Keeps out the other threads of this process, and with flock()
            // the other processes of this node. Linux releases the flock()
            // of a process that is killed. Nothing suspends the HPX thread
            // while this is held, and it is held for a few accesses only.
            class locked
            {
            public:
                explicit locked(file const& f)
                  : l_(mtx())
                  , fd_(f.get())
                {
                    while (::flock(fd_, LOCK_EX) != 0)
                    {
                        if (errno != EINTR)
                            throw_errno("can't lock the registers' window");
                    }
                }
                locked(locked const&) = delete;
                locked& operator=(locked const&) = delete;
                ~locked()
                {
                    ::flock(fd_, LOCK_UN);
                }

            private:
                static std::mutex& mtx()
                {
                    static std::mutex m;
                    return m;
                }

                std::lock_guard<std::mutex> l_;
                int fd_;
            };

            file lock_;
            window window_;
            std::uint32_t position_;
        };

        // The checks that don't access the Tensix core
        void check_node(file const& memory, unsigned const x, unsigned const y)
        {
            check_l2cpu(memory);
            detail::check_position(x, y);
        }

        // The L2CPUs are all in column 8 of the network; their rows in the
        // order of the nodes of tt-bh-linux, and where the 16 MB block of each
        // node is in its own memory, cacheable (as in bh_nodes.c and in the
        // Blackhole parcelport)
        constexpr unsigned l2cpu_x = 8;
        constexpr unsigned l2cpu_y[] = {3, 9, 5, 7};
        constexpr std::uint64_t node_block[] = {
            0x40012ea00000, 0x40012ea00000, 0x4000aea00000, 0x40012ea00000};
        constexpr std::uint64_t block_size = 16 * 1024 * 1024;

        // The same memory without caches is this much lower. The completion
        // reports use the last 64 KB of the block, which the parcelport
        // doesn't, one word for each Tensix core.
        constexpr std::uint64_t uncached_alias = 0x400000000000;
        constexpr std::uint64_t report_area = block_size - 0x10000;
        static_assert(detail::l1_windows * 4 <= 4096);

        // The node of the L2CPU whose network interface has the registers r
        unsigned node_of(word* const r)
        {
            // the position of this tile: x in bits 0 to 5, y in bits 6 to 11
            std::uint32_t const position = r[detail::node_id / 4];
            unsigned const x = position & 0x3f;
            unsigned const y = position >> 6 & 0x3f;
            auto const* const row =
                std::find(std::begin(l2cpu_y), std::end(l2cpu_y), y);
            if (x != l2cpu_x || row == std::end(l2cpu_y))
            {
                HPX_THROW_EXCEPTION(hpx::error::kernel_error,
                    "tensix::card_node",
                    "this L2CPU has an unexpected position on the network: "
                    "({}, {})",
                    x, y);
            }
            return static_cast<unsigned>(row - std::begin(l2cpu_y));
        }

        // Whether Linux leaves the block at address alone, as the parcelport
        // checks it: address and size in the device tree, big-endian
        bool block_is_reserved(std::uint64_t const address)
        {
            std::string expected(16, '\0');
            std::generate(
                expected.begin(), expected.end(), [&, i = 0]() mutable {
                    std::uint64_t const value = i < 8 ? address : block_size;
                    int const shift = 56 - 8 * (i++ % 8);
                    return static_cast<char>(value >> shift);
                });

            std::ostringstream name;
            name << "/proc/device-tree/reserved-memory/memory@" << std::hex
                 << address;
            std::ifstream reg(name.str() + "/reg", std::ios::binary);
            std::string const found((std::istreambuf_iterator<char>(reg)),
                std::istreambuf_iterator<char>());
            return found == expected &&
                std::ifstream(name.str() + "/no-map").good();
        }
    }    // namespace

    ///////////////////////////////////////////////////////////////////////////
    unsigned card_node()
    {
        check_platform();

        file const memory("/dev/mem");
        mapping const niu(memory, own_niu, 4096);
        check_l2cpu(niu.get());
        return node_of(niu.get());
    }

    ///////////////////////////////////////////////////////////////////////////
    struct card_memory::data
    {
        data(unsigned const x, unsigned const y,
            std::vector<std::uint32_t> image)
          : program((check_platform(), detail::check_program(image),
                HPX_MOVE(image)))
          , position(x | y << 6)
          , memory("/dev/mem")
          // Check the node and the position first, then take the core before
          // any window points at it: another process may be using it.
          , lock((check_node(memory, x, y), x), y)
          , registers(memory, position)
          , l1(memory, detail::l1_window(x, y))
        {
            // These registers can be read even if the tile has no clock.
            auto const niu = [this](std::uint32_t const offset) {
                return detail::read_word(*this, detail::tensix_niu + offset);
            };
            check((niu(detail::endpoint_id) >> 8 & 0xffff) == 0x0100,
                "this tile isn't a Tensix core");
            check((niu(detail::id_logical) & 0xfff) == (x | y << 6),
                "this Tensix core has another position");
            check((niu(detail::niu_cfg_0) >> 12 & 1) == 0,
                "this Tensix core has no clock");

            // The lock of the core is also that of this window
            l1.point_at(position, 0);
            detail::hold_processors(*this);
        }
        data(data const&) = delete;
        data& operator=(data const&) = delete;
        ~data()
        {
            std::uint32_t const value =
                detail::read_word(*this, detail::soft_reset) |
                detail::all_processors;
            write(detail::soft_reset, &value, 1);
        }

        void write(std::uint32_t const address, std::uint32_t const* from,
            std::size_t const n)
        {
            if (address >= l1_size)
                return registers.write(address, from, n);

            std::copy_n(from, n, l1.at(address));
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
        }
        void read(
            std::uint32_t const address, std::uint32_t* to, std::size_t const n)
        {
            if (address >= l1_size)
                return registers.read(address, to, n);

            std::copy_n(l1.at(address), n, to);
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
        }

        // The word of this core in the node's area for completion reports,
        // and where the core writes to it
        completion_slot report_slot()
        {
            if (!report_page)
            {
                mapping const niu(memory, own_niu, 4096);
                unsigned const node = node_of(niu.get());
                if (!block_is_reserved(node_block[node]))
                    return {};

                unsigned const x = position & 0x3f;
                unsigned const y = position >> 6;
                std::uint64_t const address = node_block[node] -
                    uncached_alias + report_area +
                    4 * (detail::l1_window(x, y) - detail::first_l1_window);
                report_page.emplace(
                    memory, address & ~std::uint64_t(4095), 4096);
                report.target = {l2cpu_x | l2cpu_y[node] << 6,
                    static_cast<std::uint32_t>(address),
                    static_cast<std::uint32_t>(address >> 32)};
                report.word = report_page->get() + address % 4096 / 4;
            }

            // Nothing writes to it, as the core's processors are held, and
            // no other process of this node has the core.
            *const_cast<word*>(report.word) = 0;
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
            return report;
        }

        std::vector<std::uint32_t> program;
        std::uint32_t position;
        file memory;
        detail::core_lock lock;    // released after the windows below
        shared_registers registers;
        window l1;
        std::optional<mapping> report_page;
        completion_slot report;
    };

    card_memory::card_memory(
        unsigned const x, unsigned const y, std::string const& program)
      : card_memory(x, y, detail::read_program(program))
    {
    }

    card_memory::card_memory(
        unsigned const x, unsigned const y, std::vector<std::uint32_t> program)
      : data_(std::make_unique<data>(x, y, HPX_MOVE(program)))
    {
    }

    card_memory::~card_memory() = default;

    void card_memory::write(std::uint32_t const address,
        std::uint32_t const* from, std::size_t const n)
    {
        data_->write(address, from, n);
    }

    void card_memory::read(
        std::uint32_t const address, std::uint32_t* to, std::size_t const n)
    {
        data_->read(address, to, n);
    }

    void card_memory::start()
    {
        detail::start_program(*data_, data_->program);
    }

    void card_memory::stop()
    {
        detail::hold_processors(*data_);
    }

    std::uint32_t card_memory::data_end() const noexcept
    {
        return detail::get_data_end(data_->program);
    }

    std::uint32_t card_memory::position() const noexcept
    {
        return data_->position;
    }

    completion_slot card_memory::completion_reports()
    {
        return data_->report_slot();
    }
}    // namespace hpx::tensix::experimental
