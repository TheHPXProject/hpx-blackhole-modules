//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Where the elements of an allocation are. All pointers to it refer to this.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/async_tensix/target.hpp>
#include <hpx/modules/futures.hpp>

#include <cstddef>
#include <cstdint>
#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <vector>
#endif

#include <hpx/config/warnings_prefix.hpp>

namespace hpx::tensix::experimental::detail {

    // The elements are divided among the targets like the indices of the
    // parallel algorithms, see tensix_executor::get_chunk_size: each target has
    // one block, and all have the same size, except that the last ones may be
    // smaller or empty. The blocks have the same address on all targets.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT block_layout
    {
    public:
        // halo: how many elements of the neighboring blocks each target has
        //
        // Throws hpx::exception with hpx::error::out_of_memory if the memory of
        // a target is full.
        block_layout(std::vector<target> const& targets, std::size_t count,
            std::size_t element_size, std::size_t halo);

        block_layout(block_layout const&) = delete;
        block_layout(block_layout&&) = delete;
        block_layout& operator=(block_layout const&) = delete;
        block_layout& operator=(block_layout&&) = delete;
        ~block_layout();

        std::vector<target> const& targets() const noexcept
        {
            return targets_;
        }

        // the first element of each block
        std::uint32_t address() const noexcept
        {
            return address_;
        }
        std::size_t block_size() const noexcept
        {
            return block_size_;
        }
        std::size_t halo() const noexcept
        {
            return halo_;
        }

        // how many blocks aren't empty, and the number of elements of a block
        std::size_t blocks() const noexcept
        {
            return count_ == 0 ? 0 : (count_ - 1) / block_size_ + 1;
        }
        std::size_t size_of(std::size_t block) const noexcept;

        // whether the Tensix cores have neighbors to copy elements to
        bool has_halo_copies() const noexcept
        {
            return halo_ != 0 && blocks() > 1;
        }

        // the address of halo_copies on each target, after its elements
        std::uint32_t halo_copies_address() const noexcept;

        // Copy elements to or from the memory of the application.
        void read(std::size_t first, std::size_t count, void* to) const;
        void write(std::size_t first, std::size_t count, void const* from);

        // Give elements the same value, and wait for it. The Tensix cores do
        // it, for at most max_fill_words words per element.
        void fill(std::size_t first, std::size_t count, void const* value);

        // Let the Tensix cores copy the elements at the ends of their blocks to
        // their neighbors, after everything that was started before. Waits
        // until all of them are there.
        void update_halo();

        // Write the elements before the first and after the last one of all:
        // halo() elements each.
        void set_outer_halo(void const* before, void const* after);
        hpx::future<void> async_update_halo();

    private:
        std::vector<std::vector<command>> halo_commands() const;
        void write_halo_copies() const;

        // within a block, the halo is before its first and after its last one
        void read_block(std::size_t block, std::ptrdiff_t first,
            std::size_t count, void* to) const;
        void write_block(std::size_t block, std::ptrdiff_t first,
            std::size_t count, void const* from);
        std::uint32_t address_of(std::ptrdiff_t index) const noexcept;

        std::vector<target> targets_;
        std::size_t count_;
        std::size_t element_size_;
        std::size_t halo_;
        std::size_t block_size_;
        std::uint32_t address_;
    };
}    // namespace hpx::tensix::experimental::detail

#include <hpx/config/warnings_suffix.hpp>
