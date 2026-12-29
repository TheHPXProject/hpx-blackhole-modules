//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/chip_memory.hpp>
#include <hpx/async_tensix/detail/fence_each_core.hpp>
#include <hpx/async_tensix/detail/tensix_tile.hpp>
#include <hpx/modules/execution_base.hpp>
#include <hpx/modules/type_support.hpp>

#include "l2cpu_window.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>

namespace hpx::tensix::experimental {

    namespace {

        namespace l2cpu = detail::l2cpu;

        // The windows of an L2CPU: 224 of 2 MB each
        constexpr unsigned num_l2cpu_windows = 224;

        constexpr unsigned last_card_memory_window =
            detail::first_l1_window + detail::l1_windows - 1;
    }    // namespace

    ///////////////////////////////////////////////////////////////////////////
    struct chip_memory::data
    {
        // A window, held by this process alone, and the 2 MB of the tile it
        // points at
        struct slot
        {
            // The windows of chip_memory aren't covered by the lock of a
            // Tensix core, as those of card_memory are: each has its own.
            // Linux releases it when the process ends, however it ends.
            std::unique_ptr<l2cpu::file> lock;
            std::unique_ptr<l2cpu::window> window;

            std::uint32_t x = 0;
            std::uint32_t y = 0;
            std::uint64_t block = nowhere;
            std::uint64_t last_use = 0;

            // the last word written since the window was pointed here
            l2cpu::word* written = nullptr;
        };

        static constexpr std::uint64_t nowhere =
            (std::numeric_limits<std::uint64_t>::max)();

        data(unsigned const first_window, unsigned const num_windows)
          // the platform before /dev/mem is opened
          : memory((l2cpu::check_platform(), "/dev/mem"))
          , first_window(first_window)
          , slots(num_windows)
        {
            detail::check(num_windows != 0 &&
                    first_window < num_l2cpu_windows &&
                    num_windows <= num_l2cpu_windows - first_window,
                "chip_memory: the windows must be between 0 and 223");
            detail::check(first_window > last_card_memory_window ||
                    first_window + num_windows <= detail::registers_window,
                "chip_memory: card_memory uses the windows 16 to 136");
            l2cpu::check_l2cpu(memory);
        }

        // The windows can't be left pointing at a tile whose writes are still
        // under way.
        ~data()
        {
            for (slot& s : slots)
                wait_for_writes(s);
        }

        // Reading back the last word written makes sure that the writes have
        // arrived, as in card_memory, before the window moves to another tile.
        static void wait_for_writes(slot& s) noexcept
        {
            if (s.written == nullptr)
                return;
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
            [[maybe_unused]] std::uint32_t const arrived = *s.written;
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
            s.written = nullptr;
        }

        // A window that points at the 2 MB of tile (x, y) that hold address:
        // the one that points there already, or else the one used least
        // recently, pointed there. The replay touches few places at a time
        // (the command queue, the prefetcher, the pages of a list in the DRAM
        // banks), so windows are rarely moved.
        slot& find(std::uint32_t const x, std::uint32_t const y,
            std::uint64_t const address)
        {
            std::uint64_t const block = address / l2cpu::window_size;
            slot* oldest = &slots.front();
            for (slot& s : slots)
            {
                if (s.block == block && s.x == x && s.y == y)
                {
                    s.last_use = ++clock;
                    return s;
                }
                if (s.last_use < oldest->last_use)
                    oldest = &s;
            }

            if (!oldest->window)
                take(*oldest);

            wait_for_writes(*oldest);

            // points nowhere if this throws
            oldest->block = nowhere;
            oldest->window->point_at(x | y << 6, address);
            oldest->x = x;
            oldest->y = y;
            oldest->block = block;
            oldest->last_use = ++clock;
            return *oldest;
        }

        // Takes the window of a slot when it is used first
        void take(slot& s)
        {
            // For the writes through the other windows: if this throws, the
            // thread may continue on another core, already while HPX creates
            // the exception (it collects the backtrace on another thread)
            hpx::atomic_thread_fence(std::memory_order_seq_cst);

            unsigned const index =
                first_window + static_cast<unsigned>(&s - slots.data());
            auto lock = std::make_unique<l2cpu::file>(
                "/run/hpx-tensix-window-" + std::to_string(index), O_CREAT);
            detail::check(::flock(lock->get(), LOCK_EX | LOCK_NB) == 0,
                "another program uses this window");

            // The program that had the window before may have been killed, with
            // stores still on their way through it: they could go to the wrong
            // tile if it moved now. No new ones can come, as the lock is free
            // only once that program has ended. For each window, as its
            // program may have ended after the ones before were taken.
            detail::fence_each_core();

            s.window = std::make_unique<l2cpu::window>(memory, index);
            s.lock = HPX_MOVE(lock);
        }

        // Calls f(slot, word pointer, offset into the buffer, words) for
        // each piece of [address, address + size_B) within 2 MB.
        template <typename F>
        void for_each_piece(std::uint32_t const x, std::uint32_t const y,
            std::uint64_t address, std::size_t const size_B, F&& f)
        {
            bool const aligned = address % 4 == 0 && size_B % 4 == 0;
            if (!aligned)    // before throwing, as in take()
                hpx::atomic_thread_fence(std::memory_order_seq_cst);
            detail::check(aligned,
                "chip_memory: addresses and sizes must be multiples of 4");
            std::size_t done = 0;
            while (done != size_B)
            {
                std::uint64_t const in_block =
                    l2cpu::window_size - address % l2cpu::window_size;
                std::size_t const n = static_cast<std::size_t>(
                    (std::min) (in_block, std::uint64_t(size_B - done)));
                slot& s = find(x, y, address);
                f(s, s.window->at(address), done, n / 4);
                done += n;
                address += n;
            }
        }

        l2cpu::file memory;
        unsigned first_window;
        std::vector<slot> slots;
        std::uint64_t clock = 0;
    };

    ///////////////////////////////////////////////////////////////////////////
    chip_memory::chip_memory(
        unsigned const first_window, unsigned const num_windows)
      : data_(std::make_unique<data>(first_window, num_windows))
    {
    }

    chip_memory::~chip_memory() = default;

    void chip_memory::write(std::uint32_t const noc_x,
        std::uint32_t const noc_y, std::uint64_t const address,
        void const* const src, std::size_t const size_B)
    {
        auto const* const bytes = static_cast<std::byte const*>(src);
        data_->for_each_piece(noc_x, noc_y, address, size_B,
            [&](data::slot& s, l2cpu::word* to, std::size_t const offset,
                std::size_t const n) {
                // single 32-bit stores; src needn't be aligned
                for (std::size_t i = 0; i != n; ++i)
                {
                    std::uint32_t value;
                    std::memcpy(&value, bytes + offset + 4 * i, 4);
                    to[i] = value;
                }
                s.written = to + n - 1;
            });
    }

    void chip_memory::read(std::uint32_t const noc_x, std::uint32_t const noc_y,
        std::uint64_t const address, void* const dst, std::size_t const size_B)
    {
        auto* const bytes = static_cast<std::byte*>(dst);
        data_->for_each_piece(noc_x, noc_y, address, size_B,
            [&](data::slot&, l2cpu::word* from, std::size_t const offset,
                std::size_t const n) {
                for (std::size_t i = 0; i != n; ++i)
                {
                    std::uint32_t const value = from[i];
                    std::memcpy(bytes + offset + 4 * i, &value, 4);
                }
            });
        hpx::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void chip_memory::fence()
    {
        // As card_memory: the L2CPU's fence waits for the writes to arrive.
        hpx::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void chip_memory::yield()
    {
        // The thread may continue on another core, whose fences don't wait for
        // the writes of this one.
        hpx::atomic_thread_fence(std::memory_order_seq_cst);
        hpx::execution_base::this_thread::yield("tensix::chip_memory::yield");
    }
}    // namespace hpx::tensix::experimental
