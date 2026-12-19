//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/async_tensix/detail/core_lock.hpp>
#include <hpx/modules/errors.hpp>

#include <cerrno>
#include <cstring>
#include <string>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace hpx::tensix::experimental::detail {

    core_lock::core_lock(
        unsigned const x, unsigned const y, std::string const& directory)
    {
        std::string const name = directory + "/hpx-tensix-core-" +
            std::to_string(x) + "-" + std::to_string(y);

        // O_CLOEXEC: a program started from this process (as hpxrun.py or
        // the hub start localities) mustn't inherit the lock and keep the
        // core after this process has ended.
        fd_ = ::open(name.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd_ < 0)
        {
            HPX_THROW_EXCEPTION(hpx::error::kernel_error, "tensix::core_lock",
                "can't open {}: {}", name, std::strerror(errno));
        }

        // flock() locks belong to the open file, not to the process. So a
        // second core_lock of the same core in this process conflicts too,
        // which is what the pool of cores of a locality relies on.
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0)
        {
            int const error = errno;
            ::close(fd_);
            if (error == EWOULDBLOCK)
            {
                HPX_THROW_EXCEPTION(hpx::error::lock_error, "tensix::core_lock",
                    "the Tensix core ({}, {}) is in use", x, y);
            }
            HPX_THROW_EXCEPTION(hpx::error::kernel_error, "tensix::core_lock",
                "can't lock {}: {}", name, std::strerror(error));
        }
    }

    core_lock::~core_lock()
    {
        // closing the file releases the lock
        ::close(fd_);
    }
}    // namespace hpx::tensix::experimental::detail
