//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/errors.hpp>

#include "host_card.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/ioctl.h>
#include <sys/mman.h>
#endif

namespace hpx::parcelset::policies::blackhole::host_card {

#if defined(__linux__)
    namespace {

        // The part of the interface of the tenstorrent kernel driver (tt-kmd,
        // version 2.13.0) that is used here, declared from its ABI: ioctl
        // command numbers and the layout of their arguments.
        namespace kmd {

            constexpr unsigned magic = 0xFA;
            constexpr unsigned long allocate_dma_buf_cmd = _IO(magic, 3);
            constexpr unsigned long allocate_tlb_cmd = _IO(magic, 11);
            constexpr unsigned long configure_tlb_cmd = _IO(magic, 13);
            constexpr unsigned long set_noc_cleanup_cmd = _IO(magic, 14);

            // memory the driver allocates, also mapped for the network of
            // the chip: noc_address is valid
            constexpr std::uint8_t dma_buf_noc_dma = 2;

            struct allocate_dma_buf
            {
                struct
                {
                    std::uint32_t requested_size;
                    std::uint8_t buf_index;
                    std::uint8_t flags;
                    std::uint8_t reserved0[2];
                    std::uint64_t reserved1[2];
                } in;
                struct
                {
                    std::uint64_t physical_address;
                    std::uint64_t mapping_offset;
                    std::uint32_t size;
                    std::uint32_t reserved0;
                    std::uint64_t noc_address;
                    std::uint64_t reserved1;
                } out;
            };

            struct allocate_tlb
            {
                struct
                {
                    std::uint64_t size;
                    std::uint64_t reserved;
                } in;
                struct
                {
                    std::uint32_t id;
                    std::uint32_t reserved0;
                    std::uint64_t mmap_offset_uc;
                    std::uint64_t mmap_offset_wc;
                    std::uint64_t reserved1;
                } out;
            };

            struct configure_tlb
            {
                struct
                {
                    std::uint32_t id;
                    std::uint32_t reserved;
                    struct
                    {
                        std::uint64_t addr;
                        std::uint16_t x_end;
                        std::uint16_t y_end;
                        std::uint16_t x_start;
                        std::uint16_t y_start;
                        std::uint8_t noc;
                        std::uint8_t mcast;
                        std::uint8_t ordering;
                        std::uint8_t linked;
                        std::uint8_t static_vc;
                        std::uint8_t reserved0[3];
                        std::uint32_t reserved1[2];
                    } config;
                } in;
                struct
                {
                    std::uint64_t reserved;
                } out;
            };

            struct set_noc_cleanup
            {
                std::uint32_t argsz;    // of this struct
                std::uint32_t flags;
                std::uint8_t enabled;
                std::uint8_t x;
                std::uint8_t y;
                std::uint8_t noc;
                std::uint32_t reserved0;
                std::uint64_t addr;
                std::uint64_t data;    // the lower 32 bits are written
            };

            // the layouts as the driver expects them
            static_assert(sizeof(allocate_dma_buf) == 24 + 40);
            static_assert(sizeof(allocate_tlb) == 16 + 32);
            static_assert(sizeof(configure_tlb) == 8 + 32 + 8);
            static_assert(sizeof(set_noc_cleanup) == 16 + 16);
        }    // namespace kmd

        // The windows of 2 MB: the card has 202 of them, and only eight of
        // 4 GB, which tt-bh-linux's host programs use for the nodes' memory.
        // A window maps an address aligned to its size.
        constexpr std::uint64_t window_size = std::uint64_t(1) << 21;

        [[noreturn]] void fail(std::string const& what)
        {
            HPX_THROW_EXCEPTION(hpx::error::network_error,
                "blackhole::host_card", "{} ({})", what, std::strerror(errno));
        }
    }    // namespace

    mapped_blocks map(int const fd, std::vector<node_block> const& nodes,
        std::size_t node_size, std::size_t host_size, int ordering)
    {
        mapped_blocks result;
        result.blocks.reserve(nodes.size() + 1);

        // The ranges of addresses mapped so far, unmapped again (with the
        // windows in them) if not all of the blocks can be mapped. The
        // windows and the host's memory themselves belong to the open device:
        // the driver frees them when the caller closes it (see node_memory).
        struct mapped_ranges
        {
            std::vector<std::pair<void*, std::size_t>> ranges;
            bool keep = false;

            ~mapped_ranges()
            {
                if (keep)
                    return;
                for (auto const& [range, size] : ranges)
                    ::munmap(range, size);
            }
        } mapped;
        // room for all of them before the first is mapped, so that recording
        // one can't fail after it has been mapped
        mapped.ranges.reserve(nodes.size());

        // The block of each node through node_size / window_size windows,
        // write-combined, next to each other in one range of addresses: the
        // writes of a page are merged into larger transfers, and the fence
        // before each counter (see node_memory and mailbox_transport) makes
        // them arrive before it.
        for (node_block const& node : nodes)
        {
            if (node.address % window_size != 0 || node_size % window_size != 0)
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "blackhole::host_card",
                    "the block of a node at {:#lx} isn't aligned to the "
                    "windows of the card",
                    node.address);
            }

            // reserve the range, then put the windows into it
            void* const range = ::mmap(nullptr, node_size, PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (range == MAP_FAILED)
                fail("can't reserve addresses for the block of a node");
            mapped.ranges.emplace_back(range, node_size);
            auto* const base = static_cast<unsigned char*>(range);

            for (std::size_t offset = 0; offset != node_size;
                offset += window_size)
            {
                kmd::allocate_tlb tlb{};
                tlb.in.size = window_size;
                if (::ioctl(fd, kmd::allocate_tlb_cmd, &tlb) != 0)
                    fail("can't allocate a window of the card");

                kmd::configure_tlb config{};
                config.in.id = tlb.out.id;
                config.in.config.addr = node.address + offset;
                config.in.config.x_end = static_cast<std::uint16_t>(node.x);
                config.in.config.y_end = static_cast<std::uint16_t>(node.y);
                config.in.config.ordering = static_cast<std::uint8_t>(ordering);
                if (::ioctl(fd, kmd::configure_tlb_cmd, &config) != 0)
                    fail("can't set up a window of the card");

                if (::mmap(base + offset, window_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, fd,
                        static_cast<off_t>(tlb.out.mmap_offset_wc)) ==
                    MAP_FAILED)
                {
                    fail("can't map a window of the card");
                }
            }
            result.blocks.push_back(base);
        }

        // The host's own block: contiguous memory that the driver allocates
        // and maps for the network of the chip. On x86-64 it is cached and
        // coherent with the card's writes, so the host polls it as it would
        // any memory.
        kmd::allocate_dma_buf buf{};
        buf.in.requested_size = static_cast<std::uint32_t>(host_size);
        buf.in.buf_index = 0;
        buf.in.flags = kmd::dma_buf_noc_dma;
        if (::ioctl(fd, kmd::allocate_dma_buf_cmd, &buf) != 0)
            fail("can't allocate the memory of the host's block");
        if (buf.out.size < host_size || buf.out.noc_address == 0)
        {
            HPX_THROW_EXCEPTION(hpx::error::network_error,
                "blackhole::host_card",
                "the driver gave {} bytes at the address {:#lx} on the network "
                "of the chip for the host's block, it needs {} bytes there",
                buf.out.size, buf.out.noc_address, host_size);
        }

        void* const own = ::mmap(nullptr, host_size, PROT_READ | PROT_WRITE,
            MAP_SHARED, fd, static_cast<off_t>(buf.out.mapping_offset));
        if (own == MAP_FAILED)
            fail("can't map the memory of the host's block");

        // nothing can fail after this: the mappings stay for the run
        mapped.keep = true;
        result.blocks.push_back(static_cast<unsigned char*>(own));
        result.noc_address = buf.out.noc_address;
        return result;
    }

    bool write_when_closed(int const fd, node_block const& where,
        std::uint32_t const value, bool const enabled) noexcept
    {
        kmd::set_noc_cleanup cleanup{};
        cleanup.argsz = sizeof(cleanup);
        cleanup.enabled = enabled ? 1 : 0;
        cleanup.x = static_cast<std::uint8_t>(where.x);
        cleanup.y = static_cast<std::uint8_t>(where.y);
        cleanup.addr = where.address;
        cleanup.data = value;
        return ::ioctl(fd, kmd::set_noc_cleanup_cmd, &cleanup) == 0;
    }
#else
    mapped_blocks map(
        int, std::vector<node_block> const&, std::size_t, std::size_t, int)
    {
        HPX_THROW_EXCEPTION(hpx::error::not_implemented, "blackhole::host_card",
            "the host can only take part in the Blackhole parcelport on Linux");
    }

    bool write_when_closed(int, node_block const&, std::uint32_t, bool) noexcept
    {
        errno = ENOSYS;
        return false;
    }
#endif
}    // namespace hpx::parcelset::policies::blackhole::host_card

#endif
