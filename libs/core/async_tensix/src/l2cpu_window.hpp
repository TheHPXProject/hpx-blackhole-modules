//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The 2 MB windows through which the L2CPU this Linux runs on reaches any tile
// of its Blackhole chip over the NoC, mapped from /dev/mem. Used by card_memory
// (one Tensix core) and chip_memory (any tile, for the replay of tt-metal's
// command lists). Not installed: only the sources use it.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/tensix_tile.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/type_support.hpp>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

namespace hpx::tensix::experimental::detail::l2cpu {

    using word = std::uint32_t volatile;

    // Addresses of an L2CPU, see
    // https://github.com/tenstorrent/tt-isa-documentation, BlackholeA0
    inline constexpr std::uint64_t window_config = 0x2ff00000;
    inline constexpr std::uint64_t windows = 0x430000000;
    inline constexpr std::uint64_t window_size = 2 * 1024 * 1024;
    inline constexpr std::uint64_t own_niu = 0x20056000;

    [[noreturn]] inline void throw_errno(std::string const& what)
    {
        HPX_THROW_EXCEPTION(hpx::error::kernel_error, "tensix::l2cpu_window",
            "{}: {}", what, std::strerror(errno));
    }

    class file
    {
    public:
        explicit file(std::string const& name, int const flags = 0)
          : fd_(::open(name.c_str(), O_RDWR | O_SYNC | O_CLOEXEC | flags, 0600))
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
        mapping(
            file const& f, std::uint64_t const address, std::size_t const size)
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
        void point_at(std::uint32_t const position, std::uint64_t const address)
        {
            // NoC 0, normal writes: posted ones can overtake each other
            std::uint32_t const value[4] = {
                static_cast<std::uint32_t>(address / window_size),
                static_cast<std::uint32_t>(address / window_size >> 32),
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

        word* at(std::uint64_t const address) const
        {
            return memory_.get() + address % window_size / 4;
        }

    private:
        mapping configs_;
        mapping memory_;
        word* config_;
    };

    // Only the L2CPUs of the card can reach its Tensix cores through
    // /dev/mem. Elsewhere, for instance as root on a host or on another
    // RISC-V machine, the physical addresses used here are other devices
    // or memory: refuse before /dev/mem is opened.
    inline void check_platform()
    {
        bool on_card = false;
#if defined(__riscv)
        // a list of strings, each with a zero at its end
        using namespace std::string_literals;
        std::ifstream file("/proc/device-tree/compatible", std::ios::binary);
        std::string const names("\0"s +
            std::string(std::istreambuf_iterator<char>(file),
                std::istreambuf_iterator<char>()));
        on_card = names.find("\0tenstorrent,blackhole\0"s) != std::string::npos;
#endif
        check(on_card, "this isn't an L2CPU of a Blackhole card");
    }

    // The network interface of this L2CPU: an L2CPU's endpoint, on a
    // network of 17 x 12 tiles
    inline void check_l2cpu(word const* const r)
    {
        check((r[detail::endpoint_id / 4] >> 8 & 0xffff) == 0x0901 &&
                (r[detail::node_id / 4] >> 12 & 0x3fff) == (17 | 12 << 7),
            "this isn't an L2CPU of a Blackhole card");
    }

    // The same, and that its tiles have translated coordinates, which all
    // positions here are
    inline void check_l2cpu(file const& memory)
    {
        mapping const niu(memory, own_niu, 4096);
        check_l2cpu(niu.get());
        check((niu.get()[detail::niu_cfg_0 / 4] >> 14 & 1) != 0,
            "the Tensix cores aren't renumbered");
    }
}    // namespace hpx::tensix::experimental::detail::l2cpu
