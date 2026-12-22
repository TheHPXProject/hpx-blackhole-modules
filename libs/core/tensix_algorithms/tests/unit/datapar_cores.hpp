//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Tensix cores of the datapar algorithms test and of its benchmark:
//
//   --on=thread        threads stand in for the cores and run the kernels with
//                      the host model of the tile pack
//   --on=ttsim, card   the program built into the executable
//
// and where they are (--x, --y or --node).

#pragma once

#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace datapar_cores {

    namespace ht = hpx::tensix::experimental;

    inline void add_options(hpx::program_options::options_description& desc)
    {
        using namespace hpx::program_options;
        // clang-format off
        desc.add_options()
            ("on", value<std::string>()->default_value("thread"),
             "thread, ttsim or card")
            ("ttsim", value<std::string>(), "the file libttsim_bh.so")
            ("x", value<unsigned>()->default_value(1),
             "position of the first core, the others are below it")
            ("y", value<unsigned>()->default_value(2), "")
            ("node", value<std::string>(),
             "the cores of this node's share of the card, 0 to 3 or auto");
        // clang-format on
    }

    // The position of core i: below the first one (--x, --y), or with --node
    // in the share of that node of the card, as AccretiX takes it: three of
    // the columns 1 to 7 and 10 to 14 per node, all rows of a column before
    // the next, 30 cores (auto: the node this runs on)
    inline std::pair<unsigned, unsigned> position(
        hpx::program_options::variables_map& vm, unsigned const i)
    {
        if (!vm.count("node"))
            return {vm["x"].as<unsigned>(), vm["y"].as<unsigned>() + i};

        constexpr unsigned columns[] = {
            1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14};
        constexpr unsigned rows = 10;
        std::string const node = vm["node"].as<std::string>();
        unsigned const n = node == "auto" ? ht::card_node() : std::stoul(node);
        if (n > 3 || i >= 3 * rows)
        {
            throw std::invalid_argument(
                "--node: 0 to 3 or auto, at most 30 cores");
        }
        return {columns[3 * n + i / rows], 2 + i % rows};
    }

    // Core i, with the kernels of the list Kernels on threads and the program
    // (nullptr if the executable was built without it) otherwise
    template <typename Kernels>
    std::unique_ptr<ht::tensix_core> make_core(
        hpx::program_options::variables_map& vm, unsigned const i,
        ht::program const* const program)
    {
        std::string const on = vm["on"].as<std::string>();
        if (on == "thread")
        {
            using handler = ht::list_program<Kernels>;
            return std::make_unique<ht::tensix_core>(
                std::make_unique<ht::simulated_memory<handler>>(handler()));
        }
        if (program == nullptr)
            throw std::runtime_error("built without the program");

        auto const [x, y] = position(vm, i);
        std::unique_ptr<ht::device_memory> memory;
        if (on == "ttsim")
        {
            memory = std::make_unique<ht::ttsim_memory>(
                vm["ttsim"].as<std::string>(), x, y, program->image);
        }
        else if (on == "card")
        {
            memory = std::make_unique<ht::card_memory>(x, y, program->image);
        }
        else
        {
            throw std::invalid_argument("--on: thread, ttsim or card");
        }
        if (memory->data_end() != ht::compute_program_address)
            throw std::runtime_error("the program's memory doesn't fit");
        return std::make_unique<ht::tensix_core>(std::move(memory));
    }
}    // namespace datapar_cores
