//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/tensix_tile.hpp>
#include <hpx/async_tensix/device_memory.hpp>
#include <hpx/modules/errors.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <dlfcn.h>

namespace hpx::tensix::experimental {

    namespace {

        // The simulated card, as its host sees it. ttsim is one per process,
        // can be started only once, and isn't thread safe. See
        // https://github.com/tenstorrent/ttsim/blob/main/docs/libttsim_api.md
        class simulator
        {
        public:
            static simulator& get(std::string const& library)
            {
                static simulator instance(library);
                return instance;
            }

            void write(std::uint64_t const tile, std::uint32_t const address,
                std::uint32_t const* from, std::size_t const n)
            {
                std::lock_guard<std::mutex> l(mtx_);
                write_bytes_(point_window(tile, address), from,
                    static_cast<std::uint32_t>(n * sizeof(*from)));
            }

            void read(std::uint64_t const tile, std::uint32_t const address,
                std::uint32_t* to, std::size_t const n)
            {
                std::lock_guard<std::mutex> l(mtx_);
                clock_(clocks_per_read);
                read_bytes_(point_window(tile, address), to,
                    static_cast<std::uint32_t>(n * sizeof(*to)));
            }

        private:
            // of the simulation; large enough for a thread that waits
            static constexpr std::uint32_t clocks_per_read = 100;

            // The first 2 MB window of the host, and its configuration:
            // https://github.com/tenstorrent/tt-isa-documentation,
            // BlackholeA0/PCIExpressTile/HostToDeviceTLBs.md
            static constexpr std::uint32_t window_size = 2 * 1024 * 1024;
            static constexpr std::uint64_t window_config = 0x1fc00000;

            explicit simulator(std::string const& library)
            {
                void* const handle =
                    ::dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (handle == nullptr)
                {
                    HPX_THROW_EXCEPTION(hpx::error::kernel_error,
                        "tensix::ttsim_memory", "can't load ttsim: {}",
                        ::dlerror());
                }

                void (*init)();
                std::uint32_t (*read_config)(std::uint32_t, std::uint32_t);
                load(handle, "libttsim_init", init);
                load(handle, "libttsim_clock", clock_);
                load(handle, "libttsim_pci_config_rd32", read_config);
                load(handle, "libttsim_pci_mem_rd_bytes", read_bytes_);
                load(handle, "libttsim_pci_mem_wr_bytes", write_bytes_);

                init();
                detail::check(read_config(0, 0) == 0xb1401e52,
                    "this ttsim doesn't simulate a Blackhole card");
                bar0_ = (read_config(0, 0x10) & ~std::uint32_t(0xf)) |
                    std::uint64_t(read_config(0, 0x14)) << 32;
            }

            template <typename F>
            static void load(void* handle, char const* name, F*& f)
            {
                f = reinterpret_cast<F*>(::dlsym(handle, name));
                detail::check(f != nullptr, "ttsim has another interface");
            }

            // Returns where the host finds an address of a tile.
            std::uint64_t point_window(
                std::uint64_t const tile, std::uint32_t const address)
            {
                // The position is in bits 43 to 54, bit 70 is for strict order.
                std::uint64_t const low = address / window_size | tile << 43;
                std::uint32_t const config[3] = {
                    static_cast<std::uint32_t>(low),
                    static_cast<std::uint32_t>(low >> 32), 1 << 6};
                for (std::size_t i = 0; i != 3; ++i)    // only single words
                {
                    write_bytes_(bar0_ + window_config + 4 * i, config + i, 4);
                }
                return bar0_ + address % window_size;
            }

            std::mutex mtx_;
            std::uint64_t bar0_ = 0;
            void (*clock_)(std::uint32_t) = nullptr;
            void (*read_bytes_)(std::uint64_t, void*, std::uint32_t) = nullptr;
            void (*write_bytes_)(
                std::uint64_t, void const*, std::uint32_t) = nullptr;
        };
    }    // namespace

    ///////////////////////////////////////////////////////////////////////////
    struct ttsim_memory::data
    {
        void write(std::uint32_t const address, std::uint32_t const* from,
            std::size_t const n) const
        {
            sim.write(tile, address, from, n);
        }
        void read(std::uint32_t const address, std::uint32_t* to,
            std::size_t const n) const
        {
            sim.read(tile, address, to, n);
        }

        std::vector<std::uint32_t> program;
        simulator& sim;
        std::uint64_t tile;
    };

    ttsim_memory::ttsim_memory(std::string const& library, unsigned const x,
        unsigned const y, std::string const& program)
      : ttsim_memory(library, x, y, detail::read_program(program))
    {
    }

    ttsim_memory::ttsim_memory(std::string const& library, unsigned const x,
        unsigned const y, std::vector<std::uint32_t> program)
    {
        detail::check_position(x, y);
        detail::check_program(program);
        data_ = std::make_unique<data>(data{HPX_MOVE(program),
            simulator::get(library), x | std::uint64_t(y) << 6});
        detail::hold_processors(*data_);
    }

    ttsim_memory::~ttsim_memory()
    {
        std::uint32_t const value = detail::all_processors;
        data_->write(detail::soft_reset, &value, 1);
    }

    void ttsim_memory::write(std::uint32_t const address,
        std::uint32_t const* from, std::size_t const n)
    {
        data_->write(address, from, n);
    }

    void ttsim_memory::read(
        std::uint32_t const address, std::uint32_t* to, std::size_t const n)
    {
        data_->read(address, to, n);
    }

    void ttsim_memory::start()
    {
        detail::start_program(*data_, data_->program);
    }

    void ttsim_memory::stop()
    {
        detail::hold_processors(*data_);
    }

    std::uint32_t ttsim_memory::data_end() const noexcept
    {
        return detail::get_data_end(data_->program);
    }

    std::uint32_t ttsim_memory::position() const noexcept
    {
        return static_cast<std::uint32_t>(data_->tile);
    }
}    // namespace hpx::tensix::experimental
