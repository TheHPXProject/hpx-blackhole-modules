//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The parts of the host's side that tell the nodes when the host and its keeper
// are gone, one by one, without a card and without HPX running:
//
//  - what the card's driver is asked for (its ioctl is replaced here);
//  - that the keeper holds the files open that the driver waits for;
//  - what a node makes of the driver's mark in the host's heartbeat.
//
// Both sources are compiled into this test: the library doesn't export them.

#include <hpx/config.hpp>
#include <hpx/modules/testing.hpp>

#include "../../src/block_words.hpp"
#include "../../src/host_card.hpp"
#include "../../src/host_keeper.hpp"

#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

    constexpr int driver_fd = 12345;    // not an open file

    // struct tenstorrent_set_noc_cleanup of tt-kmd 2.13.0, ioctl.h
    struct set_noc_cleanup
    {
        std::uint32_t argsz;
        std::uint32_t flags;
        std::uint8_t enabled;
        std::uint8_t x;
        std::uint8_t y;
        std::uint8_t noc;
        std::uint32_t reserved0;
        std::uint64_t addr;
        std::uint64_t data;
    };

    unsigned long request_seen = 0;
    set_noc_cleanup cleanup_seen;
    bool driver_refuses = false;
}    // namespace

extern "C" int ioctl(int fd, unsigned long request, ...) noexcept
{
    va_list arguments;
    va_start(arguments, request);
    void* const argument = va_arg(arguments, void*);
    va_end(arguments);

    if (fd != driver_fd)
        return static_cast<int>(::syscall(SYS_ioctl, fd, request, argument));

    request_seen = request;
    std::memcpy(&cleanup_seen, argument, sizeof(cleanup_seen));
    if (!driver_refuses)
        return 0;
    errno = EINVAL;
    return -1;
}

using namespace hpx::parcelset::policies::blackhole;

namespace {

    void test_driver()
    {
        host_card::node_block const where{
            8, 9, 0x40012ea00000 + closed_mark_offset(4)};
        HPX_TEST(host_card::write_when_closed(driver_fd, where, 0x80000123));
        HPX_TEST_EQ(request_seen, 0xfa0eul);    // _IO(0xfa, 14)
        HPX_TEST_EQ(cleanup_seen.argsz, 32u);
        HPX_TEST_EQ(cleanup_seen.flags, 0u);
        HPX_TEST_EQ(int(cleanup_seen.enabled), 1);
        HPX_TEST_EQ(int(cleanup_seen.x), 8);
        HPX_TEST_EQ(int(cleanup_seen.y), 9);
        HPX_TEST_EQ(int(cleanup_seen.noc), 0);
        HPX_TEST_EQ(cleanup_seen.addr, where.address);
        HPX_TEST_EQ(cleanup_seen.data, std::uint64_t(0x80000123));

        HPX_TEST(host_card::write_when_closed(driver_fd, where, 0, false));
        HPX_TEST_EQ(int(cleanup_seen.enabled), 0);

        driver_refuses = true;
        HPX_TEST(!host_card::write_when_closed(driver_fd, where, 1));
        driver_refuses = false;
    }

    // Whether the other end of the pipe is closed within the given time
    bool is_closed(int const fd, std::chrono::milliseconds const within)
    {
        pollfd p{fd, POLLIN, 0};
        return ::poll(&p, 1, static_cast<int>(within.count())) == 1 &&
            (p.revents & POLLHUP) != 0;
    }

    // Pipes in place of the device: the writing end stays open while the host or
    // its keeper has it. The host closes its own ones and goes on, so what is
    // open then is open in the keeper.
    void test_keeper()
    {
        using namespace std::chrono_literals;

        int kept[2], other[2], more[2];
        HPX_TEST_EQ(::pipe2(kept, O_CLOEXEC), 0);
        HPX_TEST_EQ(::pipe2(other, O_CLOEXEC), 0);
        HPX_TEST_EQ(::pipe2(more, O_CLOEXEC), 0);

        // one byte each: from the host once it has closed its files, and to the
        // host when it may end
        int ready[2], end[2];
        HPX_TEST_EQ(::pipe2(ready, O_CLOEXEC), 0);
        HPX_TEST_EQ(::pipe2(end, O_CLOEXEC), 0);

        pid_t const host = ::fork();
        if (host == 0)
        {
            // so that it ends as well if this program is killed
            ::close(end[1]);
            try
            {
                // not in the order of their numbers; the keeper has closed all
                // others when this returns
                host_keeper::start({}, 1s, {more[1], kept[1]});
            }
            catch (...)
            {
                ::_exit(1);
            }
            for (int const fd : {kept[1], other[1], more[1]})
                ::close(fd);

            char byte = 0;
            ::_exit(::write(ready[1], &byte, 1) == 1 &&
                        ::read(end[0], &byte, 1) == 1 ?
                    0 :
                    1);
        }
        for (int const fd : {kept[1], other[1], more[1], ready[1]})
            ::close(fd);

        // the end of the pipe, if the host has failed
        char byte = 0;
        HPX_TEST_EQ(::read(ready[0], &byte, 1), static_cast<ssize_t>(1));

        HPX_TEST(is_closed(other[0], 0ms));
        HPX_TEST(!is_closed(kept[0], 0ms));
        HPX_TEST(!is_closed(more[0], 0ms));

        HPX_TEST_EQ(::write(end[1], &byte, 1), static_cast<ssize_t>(1));
        int status = -1;
        HPX_TEST_EQ(::waitpid(host, &status, 0), host);
        HPX_TEST_EQ(status, 0);

        // the keeper ends shortly after the host
        HPX_TEST(is_closed(kept[0], 5s));
        HPX_TEST(is_closed(more[0], 5s));

        for (int const fd :
            {kept[0], other[0], more[0], ready[0], end[0], end[1]})
        {
            ::close(fd);
        }
    }

    void test_mark()
    {
        constexpr std::uint64_t run = 0xabc;
        constexpr std::uint64_t beat = 4711;
        auto const marked = [](std::uint64_t const heartbeat,
                                std::uint64_t const by) {
            return std::uint64_t(closed_mark_of(by)) << 32 |
                (heartbeat & 0xffffffff);
        };

        // unmarked, and what the keeper writes
        HPX_TEST_EQ(without_closed_mark(beat, run), beat);
        HPX_TEST_EQ(without_closed_mark(0, run), std::uint64_t(0));
        HPX_TEST_EQ(without_closed_mark(beat << 32, run), beat << 32);
        HPX_TEST_EQ(without_closed_mark(host_block_given_back, 0xfff),
            host_block_given_back);

        // by the driver, on top of a heartbeat or of what the keeper wrote
        for (std::uint64_t const heartbeat :
            {beat, std::uint64_t(0), host_block_given_back})
        {
            HPX_TEST_EQ(without_closed_mark(marked(heartbeat, run), run),
                host_block_given_back);
        }
        HPX_TEST_EQ(without_closed_mark(marked(beat, 0xfff), 0xfff),
            host_block_given_back);

        // of another run
        HPX_TEST_EQ(without_closed_mark(marked(beat, run + 1), run), beat);
    }
}    // namespace

int main()
{
    test_driver();
    test_keeper();
    test_mark();
    return hpx::util::report_errors();
}
