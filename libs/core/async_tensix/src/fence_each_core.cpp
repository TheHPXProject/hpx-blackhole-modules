//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/fence_each_core.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/type_support.hpp>

#include <atomic>
#include <cerrno>
#include <cstring>
#include <thread>

#include <sched.h>
#include <unistd.h>

namespace hpx::tensix::experimental::detail {

    int fence_each_core()
    {
        int const cores = static_cast<int>(::sysconf(_SC_NPROCESSORS_CONF));
        int done = 0;
        int error = 0;

        // A thread of its own moves from core to core: the calling one may be a
        // worker of HPX, which is bound to a core and has to stay there.
        std::thread([&] {
            for (/**/; done < cores; ++done)
            {
                cpu_set_t core;
                CPU_ZERO(&core);
                CPU_SET(done, &core);

                // The thread runs on that core once this has returned.
                if (::sched_setaffinity(0, sizeof(core), &core) != 0)
                {
                    error = errno;
                    return;
                }
                if (::sched_getcpu() != done)
                {
                    error = EAGAIN;    // somebody else has moved the thread
                    return;
                }
                hpx::atomic_thread_fence(std::memory_order_seq_cst);
            }
        }).join();

        if (cores < 1 || done != cores)
        {
            HPX_THROW_EXCEPTION(hpx::error::kernel_error,
                "tensix::fence_each_core",
                "can't run on core {} of {} to wait for the stores of an "
                "earlier program: {}",
                done, cores, std::strerror(error));
        }
        return done;
    }
}    // namespace hpx::tensix::experimental::detail
