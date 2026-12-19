//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/core_pool.hpp
///
/// The Tensix cores that the components of a locality can use, and the
/// programs that run on them.

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/target.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hpx::tensix::experimental {

    /// \brief A program for the Tensix cores: the plain memory image that
    ///        add_hpx_tensix_program builds.
    ///
    /// It is compiled when the application is built, and comes from the
    /// application, for instance with a component that the host creates and
    /// that carries it when it moves. add_hpx_tensix_program builds it into
    /// the application, with TARGET. So the nodes of a card need no files of
    /// their own. A few kilobytes. An aggregate: HPX serializes it without a
    /// serialize function.
    HPX_CXX_CORE_EXPORT struct program
    {
        std::vector<std::uint32_t> image;

        /// Tells programs apart: a core that has a program with the same
        /// number keeps it. A hash of the image, see read_program.
        std::uint64_t id = 0;
    };

    /// A program from its image, with its number. Checks that the image fits
    /// into the memory of a Tensix core.
    HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT program make_program(
        std::vector<std::uint32_t> image);

    /// Reads a program from the file that add_hpx_tensix_program wrote
    HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT program read_program(
        std::string const& file);

    /// \brief Tensix cores that a pool has handed out, with what keeps them.
    ///
    /// Give them to tensix_executor, which keeps the owner as long as the
    /// executor or a copy of it exists:
    ///
    /// \code
    ///     leased_targets t = pool.acquire(p, 2);
    ///     if (!t.targets.empty())
    ///     {
    ///         tensix_executor exec(std::move(t));
    ///         hpx::future<float> f = hpx::async(exec, kernel, ...);
    ///     }
    /// \endcode
    ///
    /// The cores go back to the pool when the last copy of the owner is gone,
    /// with their program still loaded.
    HPX_CXX_CORE_EXPORT struct leased_targets
    {
        std::vector<target> targets;    // empty if the pool had no free core
        std::shared_ptr<void const> owner;
    };

    /// \brief Where the cores of a pool are, and how many of them it uses
    HPX_CXX_CORE_EXPORT struct pool_options
    {
        enum class kind
        {
            none,     ///< no Tensix cores: the pool hands out none
            card,     ///< the card this Linux runs on (card_memory)
            ttsim,    ///< Tenstorrent's simulator (ttsim_memory)
        };
        kind where = kind::none;

        /// for kind::ttsim: libttsim_bh.so
        std::string ttsim_library;

        /// The cores the pool may take, in translated coordinates, in the
        /// order in which they are tried. With several nodes or cards, a
        /// coordinator (the host) gives each node its share.
        std::vector<std::pair<unsigned, unsigned>> share;

        /// At most this many cores at a time. card_memory needs two windows of
        /// the L2CPU for each, and windows 216 to 223 are free: at most 4.
        std::size_t max_cores = 4;

        /// A kernel that doesn't end within this time fails (see
        /// tensix_core). A setting of the pool: a core keeps its tensix_core
        /// from one user to the next.
        std::chrono::milliseconds timeout = std::chrono::seconds(30);
    };

    /// \brief How much the cores of a pool were used
    HPX_CXX_CORE_EXPORT struct pool_counts
    {
        std::size_t cores = 0;        ///< cores taken, now
        std::size_t leases = 0;       ///< cores handed out, in all
        std::size_t loads = 0;        ///< programs loaded, resets included
        std::size_t refused = 0;      ///< requests without a free core
        std::size_t retired = 0;      ///< cores that failed
        double leased_seconds = 0;    ///< the time cores were handed out
        std::uint64_t kernel_cycles = 0;    ///< the time they ran kernels
    };

    /// \brief The Tensix cores of a locality, handed out to its components.
    ///
    /// A core belongs to whoever holds the owner of its leased_targets, not to
    /// the locality: several components use cores at the same time, and they
    /// move. A core keeps its program when it is given back; the next request
    /// for the same program gets it as it is, another program is loaded only
    /// where it is missing.
    ///
    /// Taking a core that the pool didn't have before resets it (tensix_core's
    /// constructor does): another process may have left its program running.
    /// The lock of the core (see card_memory) keeps two processes of a node
    /// from using it at the same time, also when one of them is killed.
    ///
    /// Safe to use from any HPX thread. Create and destroy it on an HPX
    /// thread: the destructor stops the programs.
    HPX_CXX_CORE_EXPORT class HPX_CORE_EXPORT core_pool
      : public std::enable_shared_from_this<core_pool>
    {
    public:
        explicit core_pool(pool_options options);
        ~core_pool();

        /// Up to \a cores cores with the program, or none if fewer than
        /// \a min_cores are free. Never waits for a core. In this order: free
        /// cores that have the program already; cores that the pool hasn't
        /// taken yet; free cores with another program, which get this one.
        leased_targets acquire(
            program const& p, std::size_t cores = 1, std::size_t min_cores = 1);

        /// The cores of \a t failed (a kernel timed out, or threw): the pool
        /// doesn't hand them out again once they are given back. Cores of \a t
        /// that the pool didn't hand out are ignored.
        void retire(leased_targets const& t);

        pool_counts counts() const;

    private:
        // the slots for the cores, and the owner of leased_targets
        struct data;
        std::unique_ptr<data> data_;
    };

    /// The pool of this locality: set up by the application, for instance
    /// from its options at the start, and reset before HPX ends. Empty if
    /// this locality has no Tensix cores.
    HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT std::shared_ptr<core_pool>
    get_local_pool();
    HPX_CXX_CORE_EXPORT HPX_CORE_EXPORT void set_local_pool(
        std::shared_ptr<core_pool> pool);
}    // namespace hpx::tensix::experimental
