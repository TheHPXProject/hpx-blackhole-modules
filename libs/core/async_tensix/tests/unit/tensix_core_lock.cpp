//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The lock of a Tensix core that card_memory takes. Needs no card: the lock
// files go into a directory of their own instead of /run.
//
// It doesn't start HPX's runtime, so the process has one thread and may fork:
// a child holds a core and is killed, and the core has to be free afterwards.

#include <hpx/async_tensix/detail/core_lock.hpp>
#include <hpx/async_tensix/detail/tensix_tile.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/testing.hpp>

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <set>
#include <string>

#include <sys/wait.h>
#include <unistd.h>

using hpx::tensix::experimental::detail::core_lock;

namespace {

    // The error with which taking the lock failed, or success
    hpx::error try_lock(unsigned const x, unsigned const y,
        std::string const& directory,
        std::unique_ptr<core_lock>* keep = nullptr)
    {
        try
        {
            auto lock = std::make_unique<core_lock>(x, y, directory);
            if (keep)
                *keep = HPX_MOVE(lock);
            return hpx::error::success;
        }
        catch (hpx::exception const& e)
        {
            return e.get_error();
        }
    }

    // A core is taken once; another core at the same time; and again once
    // released
    void test_in_this_process(std::string const& directory)
    {
        std::unique_ptr<core_lock> first;
        HPX_TEST_EQ(try_lock(1, 2, directory, &first), hpx::error::success);

        // in use, also within the same process
        HPX_TEST_EQ(try_lock(1, 2, directory), hpx::error::lock_error);

        // another core is free
        std::unique_ptr<core_lock> other;
        HPX_TEST_EQ(try_lock(1, 3, directory, &other), hpx::error::success);

        first.reset();
        HPX_TEST_EQ(try_lock(1, 2, directory), hpx::error::success);
    }

    // A process that holds a core is killed, as AccretiX kills a locality:
    // its destructors don't run, but Linux releases the lock.
    void test_killed_process(std::string const& directory)
    {
        int ready[2];
        HPX_TEST_EQ(::pipe(ready), 0);

        pid_t const child = ::fork();
        HPX_TEST(child >= 0);
        if (child == 0)
        {
            // the child: take the core, tell the parent, and wait to be
            // killed. _exit, not exit: nothing of the parent's state may run.
            ::close(ready[0]);
            core_lock const lock(4, 5, directory);
            char const c = 1;
            if (::write(ready[1], &c, 1) != 1)
                ::_exit(EXIT_FAILURE);
            for (;;)
                ::pause();
        }

        ::close(ready[1]);
        char c = 0;
        HPX_TEST_EQ(::read(ready[0], &c, 1), 1);
        ::close(ready[0]);

        // the child holds the core
        HPX_TEST_EQ(try_lock(4, 5, directory), hpx::error::lock_error);

        ::kill(child, SIGKILL);
        int status = 0;
        HPX_TEST_EQ(::waitpid(child, &status, 0), child);
        HPX_TEST(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);

        // free again
        HPX_TEST_EQ(try_lock(4, 5, directory), hpx::error::success);
    }

    // Not a lock conflict, so a pool of cores mustn't take it for one
    void test_missing_directory(std::string const& directory)
    {
        HPX_TEST_EQ(
            try_lock(1, 2, directory + "/missing"), hpx::error::kernel_error);
    }

    // The lock of a core is also that of its window: no two cores may have the
    // same one, or that of the registers
    void test_windows()
    {
        namespace detail = hpx::tensix::experimental::detail;

        std::set<unsigned> windows{detail::registers_window};
        for (unsigned x = 1; x <= 14; ++x)
        {
            if (x == 8 || x == 9)
                continue;    // no Tensix cores in these columns
            for (unsigned y = 2; y <= 11; ++y)
                windows.insert(detail::l1_window(x, y));
        }
        HPX_TEST_EQ(windows.size(), std::size_t(121));
        HPX_TEST_EQ(*windows.begin(), 16u);
        HPX_TEST_EQ(*windows.rbegin(), 136u);
    }
}    // namespace

int main()
{
    // a directory of its own, so that tests running at the same time and
    // real lock files in /run don't interfere
    std::string pattern =
        (std::filesystem::temp_directory_path() / "hpx-core-lock-XXXXXX")
            .string();
    HPX_TEST(::mkdtemp(pattern.data()) != nullptr);
    std::string const directory = pattern;

    test_in_this_process(directory);
    test_killed_process(directory);
    test_missing_directory(directory);
    test_windows();

    std::filesystem::remove_all(directory);
    return hpx::util::report_errors();
}
