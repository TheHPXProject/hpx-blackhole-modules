//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

/// \file hpx/async_tensix/target.hpp

#pragma once

#include <hpx/config.hpp>
#include <hpx/async_tensix/get_targets.hpp>
#include <hpx/async_tensix/tensix_core.hpp>
#include <hpx/modules/futures.hpp>

#if defined(HPX_HAVE_TEXTUAL_STD_INCLUDES)
#include <memory>
#include <vector>
#endif

#include <hpx/config/warnings_prefix.hpp>

namespace hpx::tensix::experimental {

    /// \brief A place where data can live and kernels can run: one Tensix core.
    ///
    /// Like hpx::compute::host::target and hpx::cuda::experimental::target, it
    /// is used to create executors (tensix_executor) and allocators
    /// (block_allocator). It refers to a tensix_core. Nothing may run on the
    /// target after that is gone, but data that was allocated on it can still
    /// be released.
    HPX_CXX_CORE_EXPORT struct HPX_CORE_EXPORT target
    {
        struct native_handle_type
        {
            explicit native_handle_type(tensix_core& core)
              : memory_(core.memory())
            {
            }

            tensix_core& get_device() const noexcept
            {
                return memory_->core();
            }

        private:
            friend struct target;
            friend class detail::core_memory;

            std::shared_ptr<detail::core_memory> memory_;
        };

        explicit target(tensix_core& core)
          : handle_(core)
        {
        }

        native_handle_type& native_handle() noexcept
        {
            return handle_;
        }
        native_handle_type const& native_handle() const noexcept
        {
            return handle_;
        }

        /// Wait for all kernels that were started on the target before.
        void synchronize() const;

        /// Becomes ready once all kernels have ended that were started on the
        /// target before.
        hpx::future<void> get_future() const;

        static std::vector<target> get_local_targets()
        {
            return tensix::experimental::get_local_targets();
        }

        friend bool operator==(target const& lhs, target const& rhs) noexcept
        {
            return lhs.handle_.memory_ == rhs.handle_.memory_;
        }
        friend bool operator!=(target const& lhs, target const& rhs) noexcept
        {
            return !(lhs == rhs);
        }

    private:
        native_handle_type handle_;
    };
}    // namespace hpx::tensix::experimental

#include <hpx/config/warnings_suffix.hpp>
