//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What card_memory and ttsim_memory have in common: the addresses in a Tensix
// tile, and how to load and start a program.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/kernel/protocol.hpp>
#include <hpx/modules/errors.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace hpx::tensix::experimental::detail {

    // The registers of the network interface (NIU) of the tile
    inline constexpr std::uint32_t tensix_niu = 0xffb20000;
    inline constexpr std::uint32_t node_id = 0x44;
    inline constexpr std::uint32_t endpoint_id = 0x48;
    inline constexpr std::uint32_t niu_cfg_0 = 0x100;
    inline constexpr std::uint32_t id_logical = 0x148;

    // holds processors in reset
    inline constexpr std::uint32_t soft_reset = 0xffb121b0;
    inline constexpr std::uint32_t all_processors = 0x47800;
    inline constexpr std::uint32_t processor_b = 0x800;

    inline void check(bool const ok, char const* what)
    {
        if (!ok)
        {
            HPX_THROW_EXCEPTION(
                hpx::error::kernel_error, "tensix::device_memory", "{}", what);
        }
    }

    // The positions of Tensix cores, in translated coordinates
    inline void check_position(unsigned const x, unsigned const y)
    {
        check(((x >= 1 && x <= 7) || (x >= 10 && x <= 14)) && y >= 2 && y <= 11,
            "there is no Tensix core at this position");
    }

    // The 2 MB windows of an L2CPU that card_memory uses, of the 224 it has:
    // one shared by all cores, for their registers, and behind it one for the
    // L1 of each of the 120 Tensix cores of a card. A core always has the same
    // window, so the lock of the core (core_lock) is also that of its window.
    //
    // Nothing else on the node may use these: the card's firmware is reported
    // to write 0 to 8, and the kernel module bh_nodes reserves 160 to 191.
    inline constexpr unsigned registers_window = 16;
    inline constexpr unsigned first_l1_window = registers_window + 1;
    inline constexpr unsigned l1_windows = 12 * 10;    // columns, rows

    // The position has to be one that check_position accepts.
    constexpr unsigned l1_window(unsigned const x, unsigned const y) noexcept
    {
        // columns 1 to 7 and 10 to 14, rows 2 to 11
        unsigned const column = x < 10 ? x - 1 : x - 3;
        return first_l1_window + column * 10 + (y - 2);
    }

    // The programs for the compute processors follow the program itself in its
    // image, which is filled up to the address of the mailbox then.
    inline constexpr std::size_t main_program_words = mailbox_address / 4;
    inline constexpr std::size_t compute_program_words =
        num_compute_processors * compute_program_size / 4;

    inline bool has_compute_programs(
        std::vector<std::uint32_t> const& words) noexcept
    {
        return words.size() > main_program_words;
    }

    // see device_memory::data_end
    inline std::uint32_t get_data_end(
        std::vector<std::uint32_t> const& words) noexcept
    {
        return has_compute_programs(words) ? compute_program_address : l1_size;
    }

    // A program has to fit below the mailbox, which it uses to receive
    // commands
    inline void check_program(std::vector<std::uint32_t> const& words)
    {
        check(!words.empty() &&
                (!has_compute_programs(words) ||
                    words.size() == main_program_words + compute_program_words),
            "the program for the Tensix core is empty or too large");
    }

    inline std::vector<std::uint32_t> read_program(std::string const& name)
    {
        std::ifstream in(name, std::ios::binary);
        std::vector<char> const bytes(std::istreambuf_iterator<char>(in), {});
        check(!bytes.empty() && bytes.size() % 4 == 0,
            "can't read the program for the Tensix core");

        std::vector<std::uint32_t> words(bytes.size() / 4);
        std::memcpy(words.data(), bytes.data(), bytes.size());
        check_program(words);
        return words;
    }

    // Tile has read and write, see device_memory, which wait until the accesses
    // have happened, and can also reach the registers of the tile.
    template <typename Tile>
    std::uint32_t read_word(Tile& tile, std::uint32_t const address)
    {
        std::uint32_t value;
        tile.read(address, &value, 1);
        return value;
    }

    template <typename Tile>
    void hold_processors(Tile& tile)
    {
        std::uint32_t const value =
            read_word(tile, soft_reset) | all_processors;
        tile.write(soft_reset, &value, 1);
        check((read_word(tile, soft_reset) & all_processors) == all_processors,
            "can't stop the processors of the Tensix core");
    }

    // The processors must be held.
    template <typename Tile>
    void start_program(Tile& tile, std::vector<std::uint32_t> const& program)
    {
        // not to the range of the firmware
        constexpr std::size_t hole = firmware_begin / 4;
        constexpr std::size_t rest = firmware_end / 4;
        check(program.size() > rest, "the program is too short");

        auto const write = [&](std::uint32_t const address,
                               std::uint32_t const* const words,
                               std::size_t const n) {
            tile.write(address, words, n);

            std::vector<std::uint32_t> written(n);
            tile.read(address, written.data(), n);
            check(std::equal(written.begin(), written.end(), words),
                "the program wasn't written correctly");
        };

        // The main loop of the program starts the compute processors.
        std::size_t const size =
            (std::min) (program.size(), main_program_words);
        write(0, program.data(), hole);
        write(firmware_end, program.data() + rest, size - rest);
        if (has_compute_programs(program))
        {
            write(compute_program_address, program.data() + main_program_words,
                compute_program_words);
        }

        std::uint32_t const value = read_word(tile, soft_reset) & ~processor_b;
        tile.write(soft_reset, &value, 1);
    }
}    // namespace hpx::tensix::experimental::detail
