//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/block_layout.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/tensix_core.hpp>
#include <hpx/async_tensix/tensix_executor.hpp>
#include <hpx/modules/assertion.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/futures.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

namespace hpx::tensix::experimental::detail {

    namespace {

        // Run commands[i] on targets[i], and wait for all of them.
        void run_commands(std::vector<target> const& targets,
            std::vector<std::vector<command>> const& commands)
        {
            std::size_t count = 0;
            for (auto const& c : commands)
                count += c.size();
            if (count == 0)
                return;

            std::vector<std::exception_ptr> errors(count);
            command_waiter waiter(count);
            auto* error = errors.data();
            std::vector<tensix_core::batch> batches;
            for (std::size_t i = 0; i != commands.size(); ++i)
            {
                std::vector<tensix_core::invocation> work;
                for (command const& c : commands[i])
                {
                    work.push_back({c,
                        [&waiter, e = error++](
                            std::exception_ptr ep, std::uint32_t const*) {
                            *e = HPX_MOVE(ep);
                            waiter.command_ended();
                        },
                        0});
                }
                batches.push_back(
                    {&targets[i].native_handle().get_device(), HPX_MOVE(work)});
            }
            // all cores at once, see tensix_core::submit
            tensix_core::submit(HPX_MOVE(batches));
            waiter.wait();

            for (auto const& e : errors)
            {
                if (e)
                    std::rethrow_exception(e);
            }
        }

        // The same without waiting. The future has the first error.
        hpx::future<void> async_run_commands(std::vector<target> const& targets,
            std::vector<std::vector<command>> const& commands)
        {
            struct state
            {
                hpx::promise<void> promise;
                std::atomic<std::size_t> open{0};
                std::atomic<bool> failed{false};
                std::exception_ptr error;
            };

            auto s = std::make_shared<state>();
            for (auto const& c : commands)
                s->open += c.size();
            if (s->open == 0)
                return hpx::make_ready_future();

            hpx::future<void> f = s->promise.get_future();
            std::vector<tensix_core::batch> batches;
            for (std::size_t i = 0; i != commands.size(); ++i)
            {
                std::vector<tensix_core::invocation> work;
                for (command const& c : commands[i])
                {
                    work.push_back({c,
                        [s](std::exception_ptr e, std::uint32_t const*) {
                            if (e && !s->failed.exchange(true))
                                s->error = HPX_MOVE(e);
                            if (--s->open != 0)
                                return;
                            if (s->error)
                                s->promise.set_exception(s->error);
                            else
                                s->promise.set_value();
                        },
                        0});
                }
                batches.push_back(
                    {&targets[i].native_handle().get_device(), HPX_MOVE(work)});
            }
            // all cores at once, see tensix_core::submit
            tensix_core::submit(HPX_MOVE(batches));
            return f;
        }
    }    // namespace

    block_layout::block_layout(std::vector<target> const& targets,
        std::size_t const count, std::size_t const element_size,
        std::size_t const halo)
      : targets_(targets)
      , count_(count)
      , element_size_(element_size)
      , halo_(halo)
      , block_size_((count + targets.size() - 1) / targets.size())
    {
        HPX_ASSERT(!targets_.empty());
        HPX_ASSERT(element_size_ % 4 == 0);

        // only the last block that isn't empty can be too small
        if (halo_ != 0 && count_ > block_size_ &&
            (count_ - 1) % block_size_ + 1 < halo_)
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "tensix::block_allocator",
                "a Tensix core has fewer elements than its neighbor needs");
        }

        // a core never gets an answer from a position that doesn't exist
        if (halo_ != 0)
        {
            tensix_core const& core = targets_[0].native_handle().get_device();
            for (target const& t : targets_)
            {
                if (!core.can_reach(t.native_handle().get_device()))
                {
                    HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                        "tensix::block_allocator",
                        "the Tensix cores can't copy to each other");
                }
            }
        }

        std::size_t bytes = (block_size_ + 2 * halo_) * element_size_;
        if (has_halo_copies())
            bytes += sizeof(halo_copies);
        address_ = core_memory::allocate(targets_, bytes) +
            static_cast<std::uint32_t>(halo_ * element_size_);

        if (has_halo_copies())
            write_halo_copies();
    }

    block_layout::~block_layout()
    {
        core_memory::deallocate(targets_,
            address_ - static_cast<std::uint32_t>(halo_ * element_size_));
    }

    void block_layout::read(
        std::size_t first, std::size_t count, void* to) const
    {
        HPX_ASSERT(first + count <= count_);
        auto* p = static_cast<unsigned char*>(to);
        while (count != 0)
        {
            std::size_t const offset = first % block_size_;
            std::size_t const n = (std::min) (count, block_size_ - offset);
            read_block(
                first / block_size_, static_cast<std::ptrdiff_t>(offset), n, p);
            first += n;
            count -= n;
            p += n * element_size_;
        }
    }

    void block_layout::write(
        std::size_t first, std::size_t count, void const* from)
    {
        HPX_ASSERT(first + count <= count_);
        auto const* p = static_cast<unsigned char const*>(from);
        while (count != 0)
        {
            std::size_t const offset = first % block_size_;
            std::size_t const n = (std::min) (count, block_size_ - offset);
            write_block(
                first / block_size_, static_cast<std::ptrdiff_t>(offset), n, p);
            first += n;
            count -= n;
            p += n * element_size_;
        }
    }

    void block_layout::fill(
        std::size_t first, std::size_t count, void const* value)
    {
        HPX_ASSERT(first + count <= count_);
        HPX_ASSERT(element_size_ / 4 <= max_fill_words);

        std::vector<std::vector<command>> commands(targets_.size());
        while (count != 0)
        {
            std::size_t const offset = first % block_size_;
            std::size_t const n = (std::min) (count, block_size_ - offset);
            command c{fill_operation,
                {address_of(static_cast<std::ptrdiff_t>(offset)),
                    static_cast<std::uint32_t>(n),
                    static_cast<std::uint32_t>(element_size_ / 4)},
                command_status::success, {}};
            std::memcpy(c.arguments + 3, value, element_size_);
            commands[first / block_size_].push_back(c);
            first += n;
            count -= n;
        }
        run_commands(targets_, commands);
    }

    void block_layout::update_halo()
    {
        run_commands(targets_, halo_commands());
    }

    hpx::future<void> block_layout::async_update_halo()
    {
        return async_run_commands(targets_, halo_commands());
    }

    void block_layout::set_outer_halo(void const* before, void const* after)
    {
        if (halo_ == 0 || count_ == 0)
            return;

        // directly: for a few elements this is cheaper than commands
        std::size_t const last = (count_ - 1) / block_size_;
        write_block(0, -static_cast<std::ptrdiff_t>(halo_), halo_, before);
        write_block(last,
            static_cast<std::ptrdiff_t>(count_ - last * block_size_), halo_,
            after);
    }

    std::vector<std::vector<command>> block_layout::halo_commands() const
    {
        std::vector<std::vector<command>> commands(targets_.size());
        if (has_halo_copies())
        {
            for (std::size_t i = 0; i != blocks(); ++i)
            {
                commands[i].push_back(
                    update_halo_operation.make_command(halo_copies_address()));
            }
        }
        return commands;
    }

    std::size_t block_layout::size_of(std::size_t const block) const noexcept
    {
        std::size_t const first = block * block_size_;
        return first < count_ ? (std::min) (block_size_, count_ - first) : 0;
    }

    std::uint32_t block_layout::halo_copies_address() const noexcept
    {
        return address_of(static_cast<std::ptrdiff_t>(block_size_ + halo_));
    }

    // The last elements of a block go before the first one of the next block, and
    // the first elements after the last one of the block before.
    void block_layout::write_halo_copies() const
    {
        auto const halo = static_cast<std::ptrdiff_t>(halo_);
        auto const end = static_cast<std::ptrdiff_t>(block_size_);
        auto const bytes = static_cast<std::uint32_t>(halo_ * element_size_);
        auto const core = [this](std::size_t const block) -> tensix_core& {
            return targets_[block].native_handle().get_device();
        };

        for (std::size_t i = 0; i != blocks(); ++i)
        {
            halo_copies h{};
            if (i + 1 != blocks())
            {
                h.copies[h.count++] = {core(i + 1).position(),
                    address_of(-halo), address_of(end - halo), bytes};
            }
            if (i != 0)
            {
                h.copies[h.count++] = {core(i - 1).position(), address_of(end),
                    address_of(0), bytes};
            }

            std::uint32_t words[sizeof(halo_copies) / 4];
            std::memcpy(words, &h, sizeof(h));
            core(i).write(halo_copies_address(), words, std::size(words));
        }
    }

    void block_layout::read_block(std::size_t const block,
        std::ptrdiff_t const first, std::size_t const count, void* to) const
    {
        targets_[block].native_handle().get_device().read(address_of(first),
            static_cast<std::uint32_t*>(to), count * element_size_ / 4);
    }

    void block_layout::write_block(std::size_t const block,
        std::ptrdiff_t const first, std::size_t const count, void const* from)
    {
        targets_[block].native_handle().get_device().write(address_of(first),
            static_cast<std::uint32_t const*>(from), count * element_size_ / 4);
    }

    std::uint32_t block_layout::address_of(
        std::ptrdiff_t const index) const noexcept
    {
        return static_cast<std::uint32_t>(
            address_ + index * static_cast<std::ptrdiff_t>(element_size_));
    }
}    // namespace hpx::tensix::experimental::detail
