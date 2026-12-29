//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The host is killed while a node runs: nobody may write into the host's block
// once it was given back. On the card, the block is memory that the driver
// frees then, and that belongs to somebody else afterwards. Here it is a file
// (no card needed), and it counts as given back once its lock is free: the
// lock belongs to the open file, as the memory on the card belongs to the open
// device (see host_keeper.hpp in the sources).
//
// This program runs without HPX. For each case it starts itself again as the
// host, which launches one node (the worker of blackhole_come_and_go), kills
// the host, and watches the files:
//
//  1. the node runs, and the two are exchanging messages: it stops writing and
//     says so, and the block is given back long before peer_timeout;
//  2. the node is stopped (SIGSTOP) before the host is killed: the block is
//     given back after peer_timeout. The node goes on then, and doesn't write
//     there anymore;
//  3. the node is killed right before the host, and a new host starts at once:
//     it waits until the block of the first one is given back, and runs;
//  4. the node is still starting (HPX waits for one more locality, which never
//     comes), so nobody progresses its mailbox: as in case 1;
//  5. the host's keeper is killed right before the host, while messages are
//     exchanged. On the card, the driver marks the host's heartbeat in the
//     block of the node then (closed_mark in block_words.hpp), which this
//     program does here: the node stops writing at once, not only after
//     peer_timeout. The mark of another run of the host changes nothing.

#include <hpx/config.hpp>

#include "../../src/block_words.hpp"
#include "blackhole_come_and_go.hpp"

#include <hpx/include/process.hpp>
#include <hpx/modules/filesystem.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace process = hpx::components::process;
namespace fs = hpx::filesystem;

namespace {

    using clock_type = std::chrono::steady_clock;
    using namespace std::chrono_literals;

    // Tells this program that it is the host, and where to write the process
    // id of the node once that has joined.
    constexpr char const* pid_file_variable = "BLACKHOLE_HOST_DIES_PID_FILE";

    // Whether the host and the node exchange messages until the host dies.
    constexpr char const* messages_variable = "BLACKHOLE_HOST_DIES_MESSAGES";

    constexpr char const* device_variable = "HPX_PARCELPORT_BLACKHOLE_DEVICE";

    // as set for this test
    constexpr auto peer_timeout = 8s;

    // The words in the control areas that are looked at: peer n writes into the
    // 64 bytes number n + 1 of a block (control in node_memory.cpp). The node
    // is peer 0, the host is peer 1.
    constexpr std::size_t echo_word = 1;
    constexpr std::size_t address_word = 4;
    constexpr std::size_t heartbeat_word = 5;

    // The block of a peer, to look at: a file that is open and mapped.
    class block
    {
    public:
        block(std::string const& name, std::size_t const size)
          : fd_(::open(name.c_str(), O_RDWR | O_CLOEXEC))
          , size_(size)
        {
            HPX_TEST(fd_ >= 0);
            void* const p =
                ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
            if (p == MAP_FAILED)
                throw std::runtime_error("can't map " + name);
            data_ = static_cast<unsigned char const*>(p);
        }

        block(block const&) = delete;
        block& operator=(block const&) = delete;

        ~block()
        {
            ::munmap(const_cast<unsigned char*>(data_), size_);
            ::close(fd_);
        }

        // Whether nobody has the file open or mapped anymore that had locked
        // it: true from then on, as this one has the lock.
        bool lock() const
        {
            return ::flock(fd_, LOCK_EX | LOCK_NB) == 0;
        }

        std::uint64_t word(std::size_t const peer, std::size_t const n) const
        {
            std::uint64_t value;
            std::memcpy(&value, data_ + 64 * (peer + 1) + n * sizeof(value),
                sizeof(value));
            return value;
        }

        std::uint64_t heartbeat(std::size_t const peer) const
        {
            return word(peer, heartbeat_word);
        }

        // What the card's driver does when the host's block is gone: 32 bits,
        // into the upper half of the host's heartbeat
        void mark_closed(std::size_t const peer, std::uint64_t const run) const
        {
            using namespace hpx::parcelset::policies::blackhole;
            std::uint32_t const mark = closed_mark_of(run);
            HPX_TEST_EQ(::pwrite(fd_, &mark, sizeof(mark),
                            static_cast<off_t>(closed_mark_offset(peer))),
                static_cast<ssize_t>(sizeof(mark)));
        }

        std::vector<unsigned char> copy() const
        {
            return std::vector<unsigned char>(data_, data_ + size_);
        }

    private:
        int fd_;
        std::size_t size_;
        unsigned char const* data_ = nullptr;
    };

    template <typename Pred>
    bool wait_until(Pred&& pred, std::chrono::seconds const within)
    {
        auto const deadline = clock_type::now() + within;
        while (!pred())
        {
            if (clock_type::now() > deadline)
                return false;
            std::this_thread::sleep_for(1ms);
        }
        return true;
    }

    // A process that is killed when this goes out of scope, however that
    // happens: none may be left, it would keep the files locked for the next
    // run.
    struct guarded_process
    {
        pid_t pid = 0;

        guarded_process() = default;
        guarded_process(guarded_process const&) = delete;
        guarded_process& operator=(guarded_process const&) = delete;

        ~guarded_process()
        {
            if (pid > 0)
                ::kill(pid, SIGKILL);
        }
    };

    // Whether the process hasn't ended. kill(pid, 0) isn't enough: it succeeds
    // as well for one that has ended, but that nobody has waited for yet.
    bool is_running(pid_t const pid)
    {
        std::string stat;
        std::getline(
            std::ifstream("/proc/" + std::to_string(pid) + "/stat") >> std::ws,
            stat);

        // "pid (name) state ...", the name may contain anything
        auto const name_end = stat.rfind(')');
        if (name_end == std::string::npos || name_end + 2 >= stat.size())
            return false;
        char const state = stat[name_end + 2];
        return state != 'Z' && state != 'X';
    }

    // The keeper of the host that uses the given file as its block. The keeper
    // isn't a child of the host, but has its name and the block mapped.
    pid_t find_keeper(std::string const& host_file)
    {
        for (auto const& entry : fs::directory_iterator("/proc"))
        {
            std::string const pid = entry.path().filename().string();
            if (pid.find_first_not_of("0123456789") != std::string::npos)
                continue;
            std::string name;
            std::getline(
                std::ifstream("/proc/" + pid + "/comm") >> std::ws, name);
            if (name != "bh-host-keeper")
                continue;
            std::ifstream maps("/proc/" + pid + "/maps");
            for (std::string line; std::getline(maps, line);)
            {
                if (line.size() >= host_file.size() &&
                    line.compare(line.size() - host_file.size(),
                        host_file.size(), host_file) == 0)
                {
                    return static_cast<pid_t>(std::stol(pid));
                }
            }
        }
        return 0;
    }

    // Starts this program again as the host or a node, see main.
    pid_t start_self(char* const* argv)
    {
        pid_t const pid = ::fork();
        if (pid == 0)
        {
            ::execv("/proc/self/exe", argv);
            ::_exit(127);
        }
        return pid;
    }

    // A host and its node. The node isn't a child of this process in general.
    struct host_and_node
    {
        guarded_process node;
        guarded_process host;

        // Starts this program again as the host, and waits until the node has
        // joined it. The two use the given files.
        void start(char* argv[], std::string const& files, bool const messages)
        {
            std::string const pid_file = files + ".pid";
            std::remove(pid_file.c_str());
            ::setenv(device_variable, files.c_str(), 1);
            ::setenv(pid_file_variable, pid_file.c_str(), 1);
            ::setenv(messages_variable, messages ? "1" : "0", 1);

            host.pid = start_self(argv);
            bool const joined = wait_until(
                [&] { return bool(std::ifstream(pid_file) >> node.pid); }, 60s);
            std::remove(pid_file.c_str());
            if (!joined)
                throw std::runtime_error("the node hasn't joined the host");
        }

        void kill_host()
        {
            HPX_TEST_EQ(::kill(host.pid, SIGKILL), 0);
            HPX_TEST_EQ(::waitpid(host.pid, nullptr, 0), host.pid);
            host.pid = 0;
        }
    };

    auto milliseconds_since(clock_type::time_point const start)
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            clock_type::now() - start)
            .count();
    }

    // The host was just killed and its node runs: the node writes a last
    // heartbeat of 0, nothing after it, and the block is given back at once.
    void check_node_runs(char const* const what, pid_t const node,
        block const& node_block, block const& host_block)
    {
        auto const start = clock_type::now();
        bool said_so = false;
        std::vector<unsigned char> last;
        HPX_TEST(wait_until(
            [&] {
                if (!said_so && host_block.heartbeat(0) == 0)
                {
                    said_so = true;
                    last = host_block.copy();
                }
                return host_block.lock();
            },
            peer_timeout - 1s));

        // not before the node has said so
        HPX_TEST(said_so);
        std::cout << what << ": the block of the host was given back after "
                  << milliseconds_since(start) << " ms" << std::endl;

        // a node that comes too late finds this
        HPX_TEST_EQ(node_block.heartbeat(1), ~std::uint64_t(0));

        // still runs, and writes nothing
        std::this_thread::sleep_for(1500ms);
        HPX_TEST(is_running(node));
        HPX_TEST(host_block.copy() == last);
    }

    // cases 1 and 2
    void kill_host(
        char* argv[], std::string const& device, bool const node_stopped)
    {
        // each case has files of its own
        std::string const files =
            device + (node_stopped ? "_stopped" : "_runs");
        host_and_node processes;
        processes.start(argv, files, !node_stopped);
        pid_t const node = processes.node.pid;

        using hpx::parcelset::policies::blackhole::node_memory;
        block const node_block(files + ".0", node_memory::size);
        block const host_block(files + ".1", node_memory::host_size);
        HPX_TEST(!host_block.lock());    // the host has it

        std::this_thread::sleep_for(200ms);    // messages are on their way
        if (node_stopped)
            HPX_TEST_EQ(::kill(node, SIGSTOP), 0);
        processes.kill_host();

        if (!node_stopped)
        {
            check_node_runs("1. the node runs", node, node_block, host_block);
            return;
        }

        // the block outlives the host until it is safe
        auto const start = clock_type::now();
        HPX_TEST(wait_until([&] { return host_block.lock(); }, 20s));
        auto const kept = clock_type::now() - start;
        std::vector<unsigned char> const given_back = host_block.copy();
        std::cout << "2. the node is stopped: the block of the host was given "
                     "back after "
                  << milliseconds_since(start) << " ms" << std::endl;

        // The node was last heard of at most a second (the period of the
        // keeper) and a bit before the host died.
        HPX_TEST(kept > peer_timeout - 2s);
        HPX_TEST_NEQ(host_block.heartbeat(0), std::uint64_t(0));
        HPX_TEST_EQ(::kill(node, SIGCONT), 0);

        // a node that comes too late finds this
        HPX_TEST_EQ(node_block.heartbeat(1), ~std::uint64_t(0));

        // Nobody writes there anymore, while the node still runs.
        std::this_thread::sleep_for(1500ms);
        HPX_TEST(is_running(node));
        HPX_TEST(host_block.copy() == given_back);
    }

    // case 3
    void start_again(char* argv[], std::string const& device)
    {
        std::string const files = device + "_again";
        {
            host_and_node first;
            first.start(argv, files, false);
            // the node first: it can't say anymore that it has stopped
            HPX_TEST_EQ(::kill(first.node.pid, SIGKILL), 0);
            first.kill_host();
        }

        auto const start = clock_type::now();
        host_and_node second;
        second.start(argv, files, false);
        auto const waited = clock_type::now() - start;
        std::cout << "3. a new host started after " << milliseconds_since(start)
                  << " ms" << std::endl;
        HPX_TEST(waited > peer_timeout - 2s);
        second.kill_host();
    }

    // case 5
    void kill_keeper(char* argv[], std::string const& device)
    {
        std::string const files = device + "_keeper";
        host_and_node processes;
        processes.start(argv, files, true);
        pid_t const node = processes.node.pid;

        using hpx::parcelset::policies::blackhole::node_memory;
        block const node_block(files + ".0", node_memory::size);
        block const host_block(files + ".1", node_memory::host_size);
        std::uint64_t const run = node_block.word(1, address_word) & 0xfff;
        HPX_TEST_NEQ(run, std::uint64_t(0));

        // The mark of an earlier run comes late. The host overwrites it within
        // a millisecond, so the node may miss one: several.
        for (int i = 0; i != 50; ++i)
        {
            node_block.mark_closed(1, run == 1 ? 2 : run - 1);
            std::this_thread::sleep_for(3ms);
        }
        std::uint64_t const beat = host_block.heartbeat(0);
        std::this_thread::sleep_for(100ms);
        HPX_TEST_LT(beat, host_block.heartbeat(0));    // goes on
        HPX_TEST_EQ(node_block.heartbeat(1) >> 32, std::uint64_t(0));

        guarded_process keeper;
        keeper.pid = find_keeper(files + ".1");
        HPX_TEST_NEQ(keeper.pid, 0);
        if (keeper.pid == 0)
            return;
        HPX_TEST_EQ(::kill(keeper.pid, SIGKILL), 0);
        keeper.pid = 0;
        processes.kill_host();

        // nobody keeps the block, and the node doesn't know it yet
        HPX_TEST(wait_until([&] { return host_block.lock(); }, 1s));
        std::uint64_t const last = host_block.heartbeat(0);
        std::this_thread::sleep_for(100ms);
        HPX_TEST_LT(last, host_block.heartbeat(0));

        // the driver
        node_block.mark_closed(1, run);
        auto const start = clock_type::now();
        std::uint64_t seen = host_block.heartbeat(0);
        auto changed = start;
        while (clock_type::now() - start < 100ms)
        {
            if (std::uint64_t const now = host_block.heartbeat(0); now != seen)
            {
                seen = now;
                changed = clock_type::now();
            }
        }
        std::cout
            << "5. the keeper was killed as well: the node wrote its last "
               "heartbeat "
            << std::chrono::duration_cast<std::chrono::microseconds>(
                   changed - start)
                   .count()
            << " us after the driver's mark" << std::endl;

        // nothing at all after that, also no last heartbeat of 0
        std::vector<unsigned char> const after = host_block.copy();
        HPX_TEST_NEQ(host_block.heartbeat(0), std::uint64_t(0));
        std::this_thread::sleep_for(1500ms);
        HPX_TEST(is_running(node));
        HPX_TEST(host_block.copy() == after);
    }

    // case 4
    void node_starts(char* argv[], std::string const& device)
    {
        std::string const files = device + "_starts";
        ::setenv(device_variable, files.c_str(), 1);

        // new files: what an earlier run has left would look as if the node
        // had joined
        using hpx::parcelset::policies::blackhole::node_memory;
        std::string const node_file = files + ".0", host_file = files + ".1";
        std::remove(node_file.c_str());
        std::remove(host_file.c_str());

        // three localities are expected, only two are started
        char agas[] = "--hpx:agas=127.0.0.1:7910";
        char threads[] = "--hpx:threads=2";
        char localities[] = "--hpx:localities=3";
        char console[] = "--hpx:console";
        char worker[] = "--hpx:worker";
        char host_port[] = "--hpx:hpx=127.0.0.1:7910";
        char node_port[] = "--hpx:hpx=127.0.0.1:7911";
        char* const host_arguments[] = {
            argv[0], agas, host_port, threads, localities, console, nullptr};
        char* const node_arguments[] = {
            argv[0], agas, node_port, threads, worker, nullptr};

        host_and_node processes;
        processes.host.pid = start_self(host_arguments);
        processes.node.pid = start_self(node_arguments);

        auto const is_there = [](std::string const& name,
                                  std::size_t const size) {
            std::error_code ec;
            return fs::file_size(name, ec) == size && !ec;
        };
        if (!wait_until(
                [&] {
                    return is_there(node_file, node_memory::size) &&
                        is_there(host_file, node_memory::host_size);
                },
                60s))
        {
            throw std::runtime_error("the host and the node haven't started");
        }

        // the node has answered the host: both are members for each other
        block const node_block(node_file, node_memory::size);
        block const host_block(host_file, node_memory::host_size);
        HPX_TEST(wait_until(
            [&] {
                return host_block.word(0, echo_word) != 0 &&
                    node_block.word(1, echo_word) != 0;
            },
            60s));
        std::this_thread::sleep_for(500ms);

        processes.kill_host();
        check_node_runs(
            "4. the node starts", processes.node.pid, node_block, host_block);

        ::kill(processes.node.pid, SIGKILL);
        ::waitpid(processes.node.pid, nullptr, 0);
        processes.node.pid = 0;
    }
}    // namespace

// The host: launches the node, says so, and runs until it is killed.
int hpx_main(hpx::program_options::variables_map& vm)
{
    fs::path worker_exe = fs::path(hpx::util::find_prefix()) / "bin" /
        "blackhole_come_and_go_worker" HPX_EXECUTABLE_EXTENSION;
    if (vm.contains("launch"))
        worker_exe = vm["launch"].as<std::string>();

    process::child worker = process::launch_connecting_locality(
        fs::to_string(worker_exe), come_and_go_worker_arguments(0));
    hpx::id_type const node = worker.locality(hpx::launch::sync);

    // Without the link there is nothing to test. The other process waits in
    // vain then, and fails: the checks of this one are lost when it is killed.
    if (!wait_for_link(hpx::find_here(), 0, true, 10s) ||
        !wait_for_link(node, 1, true, 10s))
    {
        std::cerr << "the node hasn't joined" << std::endl;
        worker.terminate(hpx::launch::sync);
        std::_Exit(1);
    }

    // under another name first: the other process may read it at any time
    std::string const pid_file = std::getenv(pid_file_variable);
    std::ofstream out(pid_file + ".new");
    out << hpx::async(come_and_go_pid_action(), node).get() << std::endl;
    if (!out || std::rename((pid_file + ".new").c_str(), pid_file.c_str()) != 0)
    {
        // the other process can't end a node that it doesn't know
        std::cerr << "can't write " << pid_file << std::endl;
        worker.terminate(hpx::launch::sync);
        std::_Exit(1);
    }

    // several pages each way, all the time
    bool const messages = std::getenv(messages_variable) == std::string("1");
    std::vector<std::uint32_t> const values(100000, 1);
    for (;;)
    {
        if (messages)
            hpx::async(come_and_go_increment_action(), node, values).get();
        else
            hpx::this_thread::sleep_for(10ms);
    }
}

int main(int argc, char* argv[])
{
    if (std::getenv(pid_file_variable) != nullptr)
    {
        hpx::init_params params;
        hpx::program_options::options_description desc;
        come_and_go_configure(argc, argv, params, desc);
        return hpx::init(argc, argv, params);
    }

    char const* const device = std::getenv(device_variable);
    HPX_TEST(device != nullptr);
    if (device != nullptr)
    {
        try
        {
            kill_host(argv, device, false);
            kill_host(argv, device, true);
            start_again(argv, device);
            node_starts(argv, device);
            kill_keeper(argv, device);
        }
        catch (std::exception const& e)
        {
            std::cerr << e.what() << std::endl;
            HPX_TEST(false);
        }
    }
    return hpx::util::report_errors();
}
