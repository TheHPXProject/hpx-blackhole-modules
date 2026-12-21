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

    ///////////////////////////////////////////////////////////////////////////
    namespace {

        using word = std::uint32_t volatile;

        // Addresses of an L2CPU, see
        // https://github.com/tenstorrent/tt-isa-documentation, BlackholeA0
        constexpr std::uint64_t window_config = 0x2ff00000;
        constexpr std::uint64_t windows = 0x430000000;
        constexpr std::uint64_t window_size = 2 * 1024 * 1024;
        constexpr std::uint64_t own_niu = 0x20056000;

        using detail::check;
        using detail::registers_window;

        // one window for each core, none of them the registers', and all of
        // them below the ones bh_nodes reserves
        static_assert(detail::l1_window(1, 2) == detail::first_l1_window);
        static_assert(detail::l1_window(14, 11) ==
            detail::first_l1_window + detail::l1_windows - 1);
        static_assert(detail::l1_window(14, 11) < 160);

        [[noreturn]] void throw_errno(std::string const& what)
        {
            HPX_THROW_EXCEPTION(hpx::error::kernel_error, "tensix::card_memory",
                "{}: {}", what, std::strerror(errno));
        }

        class file
        {
        public:
            explicit file(std::string const& name, int const flags = 0)
              : fd_(::open(
                    name.c_str(), O_RDWR | O_SYNC | O_CLOEXEC | flags, 0600))
            {
                if (fd_ < 0)
                    throw_errno("can't open " + name);
            }
            file(file const&) = delete;
            file& operator=(file const&) = delete;
            ~file()
            {
                ::close(fd_);
            }
            int get() const
            {
                return fd_;
            }

        private:
            int fd_;
        };

        class mapping
        {
        public:
            mapping(file const& f, std::uint64_t const address,
                std::size_t const size)
              : p_(::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                    f.get(), static_cast<off_t>(address)))
              , size_(size)
            {
                if (p_ == MAP_FAILED)
                    throw_errno("can't map device memory");
            }
            mapping(mapping const&) = delete;
            mapping& operator=(mapping const&) = delete;
            ~mapping()
            {
                ::munmap(p_, size_);
            }
            word* get() const
            {
                return static_cast<word*>(p_);
            }

        private:
            void* p_;
            std::size_t size_;
        };

        // A window of the L2CPU: 2 MB of its addresses that lead to a tile
        class window
        {
        public:
            // Doesn't point anywhere yet
            window(file const& memory, unsigned const index)
              : configs_(memory, window_config, 4096)
              , memory_(memory, windows + index * window_size, window_size)
              , config_(configs_.get() + 4 * index)
            {
            }
            window(window const&) = delete;
            window& operator=(window const&) = delete;
            ~window() = default;

            // Points the window at the 2 MB around address of the tile (x, y).
            // Nobody else may use it meanwhile.
            void point_at(
                std::uint32_t const position, std::uint32_t const address)
            {
                // NoC 0, normal writes: posted ones can overtake each other
                std::uint32_t const value[4] = {
                    static_cast<std::uint32_t>(address / window_size), 0,
                    position, 0};

                // The accesses through the window before and after this don't
                // move across the fences: they are to different tiles.
                hpx::atomic_thread_fence(std::memory_order_seq_cst);
                for (std::size_t i = 0; i != 4; ++i)
                    config_[i] = value[i];
                hpx::atomic_thread_fence(std::memory_order_seq_cst);

                bool ok = true;
                for (std::size_t i = 0; i != 4; ++i)
                    ok = ok && config_[i] == value[i];
                check(ok, "can't configure a window");
            }

            word* at(std::uint32_t const address) const
            {
                return memory_.get() + address % window_size / 4;
            }

        private:
            mapping configs_;
            mapping memory_;
            word* config_;
        };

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
        // Only the L2CPUs of the card can reach its Tensix cores through
        // /dev/mem. Elsewhere, for instance as root on a host or on another
        // RISC-V machine, the physical addresses used here are other devices
        // or memory: refuse before /dev/mem is opened.
        void check_platform()
        {
            bool on_card = false;
#if defined(__riscv)
            // a list of strings, each with a zero at its end
            using namespace std::string_literals;
            std::ifstream file(
                "/proc/device-tree/compatible", std::ios::binary);
            std::string const names("\0"s +
                std::string(std::istreambuf_iterator<char>(file),
                    std::istreambuf_iterator<char>()));
            on_card =
                names.find("\0tenstorrent,blackhole\0"s) != std::string::npos;
#endif
            check(on_card, "this isn't an L2CPU of a Blackhole card");
        }

        // The network interface of this L2CPU: an L2CPU's endpoint, on a
        // network of 17 x 12 tiles
        void check_l2cpu(word const* const r)
        {
            check((r[detail::endpoint_id / 4] >> 8 & 0xffff) == 0x0901 &&
                    (r[detail::node_id / 4] >> 12 & 0x3fff) == (17 | 12 << 7),
                "this isn't an L2CPU of a Blackhole card");
        }

        void check_node(file const& memory, unsigned const x, unsigned const y)
        {
            mapping const niu(memory, own_niu, 4096);
            word* const r = niu.get();

            check_l2cpu(r);
            check((r[detail::niu_cfg_0 / 4] >> 14 & 1) != 0,
                "the Tensix cores aren't renumbered");
            detail::check_position(x, y);
        }
    }    // namespace

    ///////////////////////////////////////////////////////////////////////////
    unsigned card_node()
    {
        check_platform();

        // The L2CPUs are all in column 8 of the network; their rows in the
        // order of the nodes of tt-bh-linux (as in bh_nodes.c and in the
        // Blackhole parcelport)
        constexpr unsigned l2cpu_x = 8;
        constexpr unsigned l2cpu_y[] = {3, 9, 5, 7};

        file const memory("/dev/mem");
        mapping const niu(memory, own_niu, 4096);
        word* const r = niu.get();
        check_l2cpu(r);

        // the position of this tile: x in bits 0 to 5, y in bits 6 to 11
        std::uint32_t const position = r[detail::node_id / 4];
        unsigned const x = position & 0x3f;
        unsigned const y = position >> 6 & 0x3f;
        for (unsigned node = 0; node != std::size(l2cpu_y); ++node)
        {
            if (x == l2cpu_x && y == l2cpu_y[node])
                return node;
        }

        HPX_THROW_EXCEPTION(hpx::error::kernel_error, "tensix::card_node",
            "this L2CPU has an unexpected position on the network: ({}, {})", x,
            y);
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

        std::vector<std::uint32_t> program;
        std::uint32_t position;
        file memory;
        detail::core_lock lock;    // released after the windows below
        shared_registers registers;
        window l1;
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

    std::uint32_t card_memory::position() const noexcept
    {
        return data_->position;
    }
}    // namespace hpx::tensix::experimental
