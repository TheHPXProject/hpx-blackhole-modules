//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Where the kernels of the tests run:
//   --on=thread    on threads that stand in for the Tensix cores (default)
//   --on=ttsim     in Tenstorrent's simulator, see --ttsim
//   --on=card      on Tensix cores of the card this Linux runs on

#pragma once

#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "test_kernels.hpp"

inline hpx::program_options::options_description test_options()
{
    using namespace hpx::program_options;
    options_description desc;
    // clang-format off
    desc.add_options()
        ("on", value<std::string>()->default_value("thread"),
         "thread, ttsim or card")
        ("ttsim", value<std::string>(), "the file libttsim_bh.so")
        ("program", value<std::string>(), "program for the Tensix cores")
        ("x", value<unsigned>()->default_value(1),
         "position of the first core, the others are below it")
        ("y", value<unsigned>()->default_value(2), "")
        ("cores", value<unsigned>()->default_value(3),
         "use at most this many cores")
        ("window", value<unsigned>()->default_value(220),
         "for card: the first 2 MB window to use, each core needs two");
    // clang-format on
    return desc;
}

inline std::unique_ptr<tensix::tensix_core> make_core(
    hpx::program_options::variables_map& vm, unsigned const i = 0)
{
    std::string const on = vm["on"].as<std::string>();
    unsigned const x = vm["x"].as<unsigned>();
    unsigned const y = vm["y"].as<unsigned>() + i;

    std::unique_ptr<tensix::device_memory> memory;
    if (on == "thread")
    {
        memory = std::make_unique<
            tensix::simulated_memory<test_program<tensix::device_ptr>>>(
            test_program<tensix::device_ptr>());
    }
    else if (on == "ttsim")
    {
        memory = std::make_unique<tensix::ttsim_memory>(
            vm["ttsim"].as<std::string>(), x, y,
            vm["program"].as<std::string>());
    }
    else if (on == "card")
    {
        memory = std::make_unique<tensix::card_memory>(x, y,
            vm["window"].as<unsigned>() + 2 * i,
            vm["program"].as<std::string>());
    }
    else
    {
        throw std::runtime_error("--on must be thread, ttsim or card");
    }
    return std::make_unique<tensix::tensix_core>(std::move(memory));
}
