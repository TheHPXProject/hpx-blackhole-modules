//  Copyright (c) 2026 Christopher Taylor
//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/errors.hpp>
#include <hpx/modules/parcelport_mailbox.hpp>
#include <hpx/modules/type_support.hpp>
#include <hpx/parcelport_blackhole/device_memcpy.hpp>
#include <hpx/parcelport_blackhole/locality.hpp>
#include <hpx/parcelport_blackhole/node_memory.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hpx::parcelset::policies::blackhole {

    // What mailbox::mailbox_array needs: plain writes into the memory of the
    // other peer, a node or the host, see node_memory.
    class mailbox_transport
    {
    public:
        static constexpr char const* name = "blackhole";
        static constexpr bool report_stalls = false;

        // A page is written straight from the pieces of the message, without
        // a staging copy (put_words): the copy reads them before it returns.
        // There are then no staging pages in the blocks either, which halves
        // the mailboxes there; that matters on the host: its block is only
        // 4 MB.
        static constexpr bool direct_tx = true;

        // Nodes start after the host, leave or die while the others go on:
        // the mailbox keeps the membership, which node_memory updates (see
        // node_memory::connect).
        static constexpr bool dynamic_membership = true;

        mailbox_transport() = default;
        mailbox_transport(mailbox_transport const&) = delete;
        mailbox_transport& operator=(mailbox_transport const&) = delete;

        // The control thread uses the membership, which goes away after this.
        // Also if allocate() failed after starting the thread: the mailbox
        // array's constructor destroys the transport then.
        ~mailbox_transport()
        {
            node_memory::disconnect();
        }

        static constexpr std::size_t scratch_bytes(std::size_t) noexcept
        {
            return node_memory::control_size;
        }
        static constexpr std::size_t credit_batch(std::size_t slots) noexcept
        {
            return slots > 1 ? slots / 2 : 1;
        }

        unsigned char* allocate(mailbox::mailbox_layout const& layout,
            node_memory::membership_type& members)
        {
            // Every peer's mailboxes are at the same place in its block. This
            // depends on the settings and the number of peers, so it is checked
            // in every build: the mailboxes would reach past the end of a block
            // otherwise.
            if (layout.bytes() > node_memory::smallest_block())
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "blackhole::mailbox_transport::allocate",
                    "the mailboxes of {} peers need {} bytes, the smallest "
                    "block has {}: use fewer slots or a smaller mtu",
                    layout.num_pes, layout.bytes(),
                    node_memory::smallest_block());
            }
            node_memory::connect(members);
            return base_ = node_memory::block(layout.my_pe);
        }

        // A peer that leaves has sent all it will send once it has entered
        // its final barrier (see node_memory::finished).
        static bool finished(std::size_t const pe) noexcept
        {
            return node_memory::finished(pe);
        }

        // The run of a peer can't write into this block anymore once a new
        // run of it has started, its heartbeat has stood still, or it has
        // finished (see node_memory::stopped).
        static bool stopped(std::size_t const pe) noexcept
        {
            return node_memory::stopped(pe);
        }

        static constexpr void progress() noexcept {}
        static constexpr void progress_probe(std::size_t) noexcept {}
        static constexpr void progress_to(std::size_t) noexcept {}
        static constexpr bool send_ready(std::size_t) noexcept
        {
            return true;
        }
        static constexpr bool credit_ready(std::size_t) noexcept
        {
            return true;
        }

        class batch
        {
        public:
            static constexpr std::size_t max_pages =
                (std::numeric_limits<std::size_t>::max)();

            batch(mailbox_transport& transport, std::size_t dst) noexcept
              : transport_(transport)
              , dst_(dst)
            {
            }

            void put_page(std::size_t, unsigned char* const to,
                unsigned char const* const from,
                std::size_t const count) noexcept
            {
                // Pages are aligned. Their size is a multiple of 8, so copy
                // whole words: every access is a packet of its own.
                device_memcpy(
                    transport_.remote(dst_, to), from, (count + 7) / 8 * 8);
            }

            // n aligned words to the address to in a page. The mailbox array
            // writes a page from the pieces of a message with these
            // (put_page_words): it gathers short runs and hands over long
            // aligned ones where they are, so that only whole words are
            // written, in as few writes as possible, since every write
            // through the window is a transfer of its own. A page shorter
            // than its buffer, header included, is one write, as by put_page.
            void put_words(std::size_t, unsigned char* const to,
                std::uint64_t const* const words, std::size_t const n) noexcept
            {
                device_memcpy(transport_.remote(dst_, to), words, n * 8);
            }

            void publish(std::size_t, std::uint32_t* const counter,
                std::uint32_t const value) noexcept
            {
                transport_.put_credit(dst_, counter, value);
            }

        private:
            mailbox_transport& transport_;
            std::size_t dst_;
        };

        // also orders the new value of the counter after all earlier accesses
        void put_credit(std::size_t const dst, std::uint32_t* const counter,
            std::uint32_t const value) noexcept
        {
            // waits until earlier writes have arrived at the other node
            hpx::atomic_thread_fence(std::memory_order_seq_cst);
            hpx::atomic_ref<std::uint32_t>(*remote(dst, counter))
                .store(value, std::memory_order_relaxed);
        }

        static constexpr void describe(std::size_t, char*, std::size_t) noexcept
        {
        }

    private:
        template <typename T>
        T* remote(std::size_t const dst, T* const p) const noexcept
        {
            // the blocks are aligned, so the result is aligned as p is
            void* const to = node_memory::block(dst) +
                (reinterpret_cast<unsigned char*>(p) - base_);
            return static_cast<T*>(to);
        }

        unsigned char* base_ = nullptr;
    };

    // What the parcelport_mailbox module has to know about this parcelport.
    struct mailbox_policy
    {
        struct environment : node_memory
        {
            static int size() noexcept
            {
                return num_peers();
            }
        };
        using mailbox_type = mailbox::mailbox_array<mailbox_transport>;
        using locality_type = locality;

        static constexpr char const* name = "blackhole";
        static constexpr char const* verbose_variable = "BLACKHOLE_PP_VERBOSE";
        static constexpr bool deferred_dispatch = false;
        static constexpr bool needs_poll = false;

        static constexpr bool thread_multiple() noexcept
        {
            return true;
        }
        static void barrier() noexcept
        {
            if (node_memory::enabled())
                node_memory::barrier();
        }

        inline static std::atomic<bool> discard_received{false};
    };
}    // namespace hpx::parcelset::policies::blackhole

#endif
