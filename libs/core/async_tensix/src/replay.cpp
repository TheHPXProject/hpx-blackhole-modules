//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/chip_memory.hpp>
#include <hpx/async_tensix/replay.hpp>
#include <hpx/modules/functional.hpp>

// tt_metal_replay of TheHPXProject/tt-metal, used by this file and
// chip_memory.hpp alone
#include <tt_metal/replay/command_list.hpp>
#include <tt_metal/replay/command_queue.hpp>
#include <tt_metal/replay/handover.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace hpx::tensix::experimental {

    namespace replay = tt::tt_metal::replay;

    ///////////////////////////////////////////////////////////////////////////
    struct replay_queue::data
    {
        data(std::vector<std::byte> const& file, unsigned const first_window,
            unsigned const num_windows)
          : handover(replay::load_handover(file))
          , memory(first_window, num_windows)
          , queue(memory, handover.cq, handover.cq_state)
        {
        }

        // what the host's tt-metal handed over; the workers' state moves on
        // with each replay
        replay::Handover handover;
        chip_memory memory;
        replay::CommandQueue queue;
    };

    replay_queue::replay_queue(std::vector<std::byte> const& handover,
        unsigned const first_window, unsigned const num_windows)
      : data_(std::make_unique<data>(handover, first_window, num_windows))
    {
    }

    replay_queue::~replay_queue() = default;

    std::vector<std::byte> replay_queue::handover() const
    {
        replay::Handover current = data_->handover;
        current.cq_state = data_->queue.state();

        std::ostringstream out;
        replay::save_handover(current, out);
        std::string const bytes = out.str();
        std::vector<std::byte> result(bytes.size());
        for (std::size_t i = 0; i != bytes.size(); ++i)
            result[i] = static_cast<std::byte>(bytes[i]);
        return result;
    }

    void replay_queue::wait()
    {
        // The marker goes into the queue behind the replays; the dispatcher
        // writes it once the workers of all of them are done
        auto const marker = data_->queue.record_marker(
            data_->handover.device, data_->handover.workers);
        data_->queue.wait_for_marker(marker);
    }

    ///////////////////////////////////////////////////////////////////////////
    struct replayed_command_list::data
    {
        data(replay_queue& queue, std::vector<std::byte> file)
          : queue(*queue.data_)
          , image(HPX_MOVE(file))
          , list(image, this->queue.handover.device)
        {
        }

        replay_queue::data& queue;
        std::vector<std::byte> image;    // the list refers to it
        replay::CommandList list;
    };

    replayed_command_list::replayed_command_list(
        replay_queue& queue, std::vector<std::byte> image)
      : data_(std::make_unique<data>(queue, HPX_MOVE(image)))
    {
    }

    replayed_command_list::~replayed_command_list() = default;

    void replayed_command_list::write_to_device()
    {
        // The caller may be suspended next and continue on another core, see
        // chip_memory; also if this throws
        auto& memory = data_->queue.memory;
        auto const fence =
            hpx::experimental::scope_exit([&] { memory.fence(); });

        data_->list.write_to_device(memory);
    }

    void replayed_command_list::replay(command_list_args const& args)
    {
        auto& queue = data_->queue;

        // As in write_to_device
        auto const fence =
            hpx::experimental::scope_exit([&] { queue.memory.fence(); });

        if (!args.tensors.empty() || !args.runtime_args.empty() ||
            !args.common_runtime_args.empty())
        {
            replay::ArgPatch patch;
            patch.tensor_args = {args.tensors.begin(), args.tensors.end()};
            patch.runtime_args = {
                args.runtime_args.begin(), args.runtime_args.end()};
            patch.common_runtime_args = {args.common_runtime_args.begin(),
                args.common_runtime_args.end()};
            data_->list.update_args(queue.queue, patch);
        }
        data_->list.replay(queue.queue, queue.handover.workers);
    }

    std::uint8_t replayed_command_list::cq_id() const
    {
        return data_->list.cq_id();
    }
}    // namespace hpx::tensix::experimental
