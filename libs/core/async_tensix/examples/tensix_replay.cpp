//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The card's half of replaying a command list of tt-metal: on an L2CPU of a
// Blackhole card, replays a command list that tt-metal saved on the host
// (CommandList::save()) through a command queue that tt-metal on the host
// handed over (replay::hand_over(), save_handover()). Needs HPX built with
// HPX_TENSIX_WITH_REPLAY, and tt_metal_replay of TheHPXProject/tt-metal.
//
//  1. host: tt-metal opens the device with its command queues in DRAM
//     (TT_METAL_DRAM_BACKED_CQ=1), hands queue 0 over and saves the handover
//  2. card: tensix_replay --handover=handover.bin --command-list=list.bin
//           --write-list --tensor=input=<words> --handover-out=after.bin
//     It waits for the replay to end. With --repeat=<n> it then replays the
//     list n times, waiting for each, and n times queued at once, and prints
//     how long that took.
//  3. host: loads after.bin and takes the queue back (replay::take_back()
//     with its cq_state and workers)
//
// The replay writes only to the DRAM banks and the dispatcher's cores that the
// handover names, through the 2 MB windows 160 to 191 of the L2CPU.

#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/timing.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tensix = hpx::tensix::experimental;

namespace {

    std::vector<std::byte> read_file(std::string const& name)
    {
        std::ifstream in(name, std::ios::binary);
        if (!in)
            throw std::runtime_error("can't open " + name);
        std::vector<char> const data{std::istreambuf_iterator<char>(in), {}};
        std::vector<std::byte> bytes(data.size());
        for (std::size_t i = 0; i != data.size(); ++i)
            bytes[i] = static_cast<std::byte>(data[i]);
        return bytes;
    }

    // "name=value": a name and what follows the first '='
    std::pair<std::string, std::string> split(std::string const& option)
    {
        auto const eq = option.find('=');
        if (eq == std::string::npos || eq == 0)
            throw std::runtime_error("expected name=value, got " + option);
        return {option.substr(0, eq), option.substr(eq + 1)};
    }

    // "1f00,2a" -> {0x1f00, 0x2a}
    std::vector<std::uint32_t> words(std::string const& list)
    {
        std::vector<std::uint32_t> result;
        std::size_t pos = 0;
        while (pos <= list.size())
        {
            auto const end = (std::min) (list.find(',', pos), list.size());
            result.push_back(static_cast<std::uint32_t>(
                std::stoul(list.substr(pos, end - pos), nullptr, 16)));
            pos = end + 1;
        }
        return result;
    }

    // How long replays take: one at a time, from queueing it until it has run,
    // and queued one after the other, where the chip goes on to the next one
    // by itself.
    void time_replays(tensix::replay_queue& queue,
        tensix::replayed_command_list& list, unsigned const count)
    {
        std::vector<double> single(count);
        for (double& time : single)
        {
            hpx::chrono::high_resolution_timer const timer;
            list.replay();
            queue.wait();
            time = timer.elapsed() * 1e6;
        }
        std::sort(single.begin(), single.end());

        hpx::chrono::high_resolution_timer const timer;
        for (unsigned i = 0; i != count; ++i)
            list.replay();
        double const queueing = timer.elapsed() * 1e6;
        queue.wait();
        double const queued = timer.elapsed() * 1e6;

        std::cout << count << " replays, in microseconds per replay: waiting "
                  << "for each, median " << single[count / 2] << ", smallest "
                  << single.front() << ", largest " << single.back()
                  << "; queued at once " << queued / count << " (of it "
                  << queueing / count << " for queueing)\n";
    }
}    // namespace

int replay_list(hpx::program_options::variables_map& vm)
{
    // the parameters to patch before the replay
    tensix::command_list_args args;
    if (vm.count("tensor"))
    {
        for (auto const& option : vm["tensor"].as<std::vector<std::string>>())
        {
            auto [name, value] = split(option);
            args.tensors[name] = words(value);
        }
    }
    if (vm.count("runtime-arg"))
    {
        for (auto const& option :
            vm["runtime-arg"].as<std::vector<std::string>>())
        {
            auto [name, value] = split(option);
            args.runtime_args[name] =
                static_cast<std::uint32_t>(std::stoul(value, nullptr, 0));
        }
    }

    tensix::replay_queue queue(read_file(vm["handover"].as<std::string>()),
        vm["first-window"].as<unsigned>(), vm["num-windows"].as<unsigned>());
    tensix::replayed_command_list list(
        queue, read_file(vm["command-list"].as<std::string>()));

    // The binaries and the command stream of the list, into the DRAM banks:
    // once, before the first replay on this device.
    if (vm.count("write-list"))
        list.write_to_device();
    list.replay(args);
    queue.wait();

    // The parameters stay patched, so that all of these calculate the same
    if (auto const count = vm["repeat"].as<unsigned>(); count != 0)
        time_replays(queue, list, count);

    // Where the replay left the queue and the workers, for take_back() on the
    // host
    auto const handover = queue.handover();
    std::ofstream out(vm["handover-out"].as<std::string>(), std::ios::binary);
    out.write(reinterpret_cast<char const*>(handover.data()),
        static_cast<std::streamsize>(handover.size()));
    out.close();
    if (!out)
        throw std::runtime_error("can't write the handover");

    std::cout << "replayed the command list of queue "
              << static_cast<unsigned>(list.cq_id()) << "\n";
    return EXIT_SUCCESS;
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    int result = EXIT_FAILURE;
    if (vm.count("handover") == 0 || vm.count("command-list") == 0)
    {
        std::cerr << "tensix_replay: needs --handover and --command-list, "
                     "see --hpx:help\n";
    }
    else
    {
        try
        {
            result = replay_list(vm);
        }
        catch (std::exception const& e)
        {
            std::cerr << "tensix_replay: " << e.what() << "\n";
        }
    }
    hpx::local::finalize();
    return result;
}

int main(int argc, char* argv[])
{
    using namespace hpx::program_options;

    options_description desc_commandline;

    // clang-format off
    desc_commandline.add_options()
        ("handover", value<std::string>(),
         "the handover of the host's tt-metal (save_handover())")
        ("command-list", value<std::string>(),
         "the command list (CommandList::save())")
        ("write-list", "write the list's binaries and commands to the DRAM "
         "banks first, as before its first replay on this device")
        ("tensor", value<std::vector<std::string>>()->composing(),
         "name=words: patch a tensor parameter, words in hexadecimal "
         "separated by commas")
        ("runtime-arg", value<std::vector<std::string>>()->composing(),
         "name=value: patch a runtime argument")
        ("repeat", value<unsigned>()->default_value(0),
         "after the first replay, time this many")
        ("handover-out", value<std::string>()->default_value("handover-after.bin"),
         "where the queue was left, for take_back() on the host")
        ("first-window", value<unsigned>()->default_value(
            160u),
         "the first 2 MB window of the L2CPU to use")
        ("num-windows", value<unsigned>()->default_value(
            32u),
         "the number of windows to use")
    ;
    // clang-format on

    hpx::local::init_params init_args;
    init_args.desc_cmdline = desc_commandline;

    return hpx::local::init(hpx_main, argc, argv, init_args);
}
