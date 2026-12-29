//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>

#if defined(HPX_HAVE_NETWORKING) && defined(HPX_HAVE_PARCELPORT_BLACKHOLE)
#include <hpx/modules/errors.hpp>
#include <hpx/modules/type_support.hpp>

#include "block_words.hpp"
#include "host_keeper.hpp"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

namespace hpx::parcelset::policies::blackhole::host_keeper {

#if defined(__linux__)
    namespace {

        using clock = std::chrono::steady_clock;

        // How often the keeper looks at the heartbeats while the host runs
        // (only to know since when a node is silent), and after its end.
        constexpr int watch_period_ms = 1000;
        constexpr long release_period_ns = 5'000'000;

        // How long the keeper waits at least: a node that has just read that
        // the host runs may write its first heartbeat only now. This is all
        // that protects from such a node: the keeper can't know about it.
        constexpr auto grace = std::chrono::milliseconds(200);

        // How long after the last heartbeat of a node: what its other cores
        // have written before has arrived by then.
        constexpr auto settling_time = std::chrono::milliseconds(50);

        // more than the control area has room for (see node_memory)
        constexpr std::size_t max_nodes = 64;

        // What the keeper has seen of the heartbeat of a node.
        struct seen_heartbeat
        {
            std::uint64_t value = 0;
            clock::time_point changed;
            // It has written one since the host started, which has cleared what
            // an earlier run had left.
            bool runs = false;
        };
        using seen_heartbeats = std::array<seen_heartbeat, max_nodes>;

        // The host may have had other threads when it forked the keeper, and
        // these may have held any lock (e.g. that of malloc). So everything
        // from here to start() uses only system calls and memory that is
        // there already: no allocation, no stdio, no exceptions.

        // A change counts from after the look, and is compared with a time from
        // before it (see keep): if the keeper isn't scheduled in between, a
        // node seems to have been silent for less time than it was, never for
        // longer.
        void look_at(std::vector<watched_node> const& nodes,
            seen_heartbeats& seen) noexcept
        {
            for (std::size_t i = 0; i != nodes.size(); ++i)
            {
                std::uint64_t const value = get(*nodes[i].heartbeat);
                if (value != seen[i].value)
                    seen[i] = seen_heartbeat{value, clock::now(), true};
            }
        }

        bool takes_part(watched_node const& node) noexcept
        {
            return get(*node.ready) == node.ready_value;
        }

        // Closes all files but the given ones, which aren't among the first
        // three: these become /dev/null. Whoever waits for the end of the
        // host's output would wait for the keeper otherwise.
        void close_other_files(
            int const host, std::vector<int> const& keep_open) noexcept
        {
            int const null = ::open("/dev/null", O_RDWR);
            for (int fd = 0; fd != 3; ++fd)
                ::dup2(null, fd);

            // glibc has a function for this only since 2.34
            auto const close_range = [](unsigned first, unsigned last) {
#if defined(SYS_close_range)
                if (first > last ||
                    ::syscall(SYS_close_range, first, last, 0) == 0)
                    return;
#endif
                // A kernel before 5.9. Files above the limit (the host may have
                // lowered it) or above 65536 stay open: whoever waits for the
                // other end of one waits for the keeper as well.
                long const open_max = ::sysconf(_SC_OPEN_MAX);
                unsigned const end = open_max > 0 && open_max < 65536 ?
                    static_cast<unsigned>(open_max) :
                    65536u;
                for (unsigned fd = first; fd <= last && fd < end; ++fd)
                    ::close(static_cast<int>(fd));
            };

            // what is between two files that stay open, from the lowest on
            for (int first = 3;;)
            {
                int next = host >= first ? host : -1;
                for (int const fd : keep_open)
                {
                    if (fd >= first && (next < 0 || fd < next))
                        next = fd;
                }
                if (next < 0)
                {
                    close_range(static_cast<unsigned>(first), ~0u);
                    return;
                }
                close_range(static_cast<unsigned>(first),
                    static_cast<unsigned>(next) - 1);
                first = next + 1;
            }
        }

        // Returns once the host has ended: the other end of the socket is
        // closed then, by the kernel if need be, and only after the last
        // thread of the host is gone. If the host has forked a child that
        // didn't start another program, that one has to end as well.
        void wait_for_end_of_host(int const host,
            std::vector<watched_node> const& nodes,
            seen_heartbeats& seen) noexcept
        {
            for (;;)
            {
                pollfd p{host, POLLIN, 0};
                int const result = ::poll(&p, 1, watch_period_ms);
                look_at(nodes, seen);
                if (result > 0)
                    return;
            }
        }

        // Whether nothing of the node arrives in the host's block anymore.
        bool has_stopped(seen_heartbeat const& seen,
            clock::time_point const now,
            std::chrono::seconds const silent_timeout) noexcept
        {
            if (!seen.runs)
                return true;
            auto const silent = now - seen.changed;
            return seen.value == 0 ? silent > settling_time :
                                     silent > silent_timeout;
        }

        [[noreturn]] void keep(int const host,
            std::vector<watched_node> const& nodes, seen_heartbeats& seen,
            std::chrono::seconds const silent_timeout) noexcept
        {
            wait_for_end_of_host(host, nodes, seen);

            // 1. Tell the nodes. One that starts from now on doesn't find the
            // host's block anymore.
            for (watched_node const& node : nodes)
            {
                if (takes_part(node))
                {
                    put(*node.host_address, 0);
                    put(*node.host_heartbeat, 0);
                }
            }
            hpx::atomic_thread_fence(std::memory_order_seq_cst);

            // 2. Wait for them.
            auto const end = clock::now();
            for (;;)
            {
                timespec const period{0, release_period_ns};
                ::nanosleep(&period, nullptr);
                auto const now = clock::now();
                look_at(nodes, seen);

                bool all = now - end > grace;
                for (std::size_t i = 0; i != nodes.size(); ++i)
                    all = all && has_stopped(seen[i], now, silent_timeout);
                if (all)
                    break;
            }

            // 3. One that was only stopped (e.g. in a debugger) finds this
            // when it goes on. Reading it back makes sure that it has arrived.
            for (watched_node const& node : nodes)
            {
                if (takes_part(node))
                {
                    put(*node.host_heartbeat, host_block_given_back);
                    hpx::atomic_thread_fence(std::memory_order_seq_cst);
                    (void) get(*node.host_heartbeat);
                }
            }

            // 4. The mappings and keep_open were the last references to the
            // device.
            ::_exit(0);
        }

        [[noreturn]] void run_keeper(int const socket,
            std::vector<watched_node> const& nodes,
            std::chrono::seconds const silent_timeout,
            std::vector<int> const& keep_open) noexcept
        {
            // What ends the host mustn't end the keeper: Ctrl-C and whatever
            // else is sent to the host's process group or its session.
            // Signals are blocked already (see start).
            ::setsid();

            // The keeper isn't a child of the host, which may wait for its
            // children, and mustn't find one it doesn't know.
            if (pid_t const pid = ::fork(); pid != 0)
                ::_exit(pid < 0 ? 1 : 0);

            ::prctl(PR_SET_NAME, "bh-host-keeper");
            (void) !::chdir("/");
            int const host = ::fcntl(socket, F_DUPFD, 3);
            if (host < 0)
                ::_exit(1);
            close_other_files(host, keep_open);

            seen_heartbeats seen;
            auto const now = clock::now();
            for (std::size_t i = 0; i != nodes.size(); ++i)
                seen[i] = seen_heartbeat{get(*nodes[i].heartbeat), now, false};

            // the host waits for this
            char const started = 1;
            if (::send(host, &started, 1, MSG_NOSIGNAL) != 1)
                ::_exit(1);
            keep(host, nodes, seen, silent_timeout);
        }
    }    // namespace

    void start(std::vector<watched_node> const& nodes,
        std::chrono::seconds const silent_timeout,
        std::vector<int> const& keep_open)
    {
        auto const fail = [](char const* what) {
            HPX_THROW_EXCEPTION(hpx::error::network_error,
                "blackhole::host_keeper",
                "can't start the process that keeps the memory of the host's "
                "block: {} ({})",
                what, std::strerror(errno));
        };

        if (nodes.size() > max_nodes)
        {
            errno = EINVAL;
            fail("too many nodes");
        }

        // The host's end stays open until its process ends, whatever the
        // reason, and isn't passed on to the programs it starts (only to a
        // child that it forks without starting one).
        int sockets[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) != 0)
            fail("socketpair");

        // The keeper blocks all signals, from its first moment on.
        sigset_t all, before;
        ::sigfillset(&all);
        ::pthread_sigmask(SIG_SETMASK, &all, &before);
        pid_t const pid = ::fork();
        if (pid == 0)
            run_keeper(sockets[1], nodes, silent_timeout, keep_open);

        int const error = errno;
        ::pthread_sigmask(SIG_SETMASK, &before, nullptr);
        ::close(sockets[1]);
        if (pid < 0)
        {
            ::close(sockets[0]);
            errno = error;
            fail("fork");
        }
        while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR)
            ;

        char started = 0;
        ssize_t received;
        while ((received = ::recv(sockets[0], &started, 1, 0)) < 0 &&
            errno == EINTR)
            ;
        if (received != 1)
        {
            ::close(sockets[0]);
            errno = ECHILD;
            fail("it has ended");
        }
    }
#else
    // Only the card needs the keeper, and the host reaches the card only on
    // Linux (see host_card.cpp). Files stay as long as anybody maps them.
    void start(std::vector<watched_node> const&, std::chrono::seconds,
        std::vector<int> const&)
    {
    }
#endif
}    // namespace hpx::parcelset::policies::blackhole::host_keeper

#endif
