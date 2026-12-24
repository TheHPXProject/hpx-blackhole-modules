//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The smoke test of the tensix area of hpx_tune: on threads it measures and
// writes nothing (only the card's times are written), and its check finds the
// cost of a core that a file gives, and a value the runtime doesn't take.

#include <hpx/modules/format.hpp>
#include <hpx/modules/ini.hpp>
#include <hpx/modules/testing.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

namespace {

    std::string const directory = TENSIX_AREA_TEST_DIRECTORY;
    std::string const thread_file = directory + "/tensix_area_thread.ini";
    std::string const given_file = directory + "/tensix_area_given.ini";
    std::string const wrong_file = directory + "/tensix_area_wrong.ini";

    // the text in double quotes, an argument of a command line
    std::string quote_text(std::string const& text)
    {
        return '"' + text + '"';
    }

    // run hpx_tune with the given arguments, return its exit code
    int run_tool(std::string const& arguments)
    {
        std::string const command = hpx::util::format(
            "{} {}", quote_text(HPX_TUNE_EXECUTABLE), arguments);
        hpx::util::format_to(std::cout, "running: {}\n", command) << std::flush;
        return std::system(command.c_str());
    }

    std::string read_file(std::string const& name)
    {
        std::ifstream in(name);
        return std::string(std::istreambuf_iterator<char>(in),
            std::istreambuf_iterator<char>());
    }

    // the file the area wrote, with the cost of a core
    void write_given(std::string const& name, std::string const& value)
    {
        std::ofstream out(name);
        out << read_file(thread_file)
            << "\n[hpx.task_size_chunk_size.tensix]\ncore_cost_ns = " << value
            << "\n";
    }
}    // namespace

int main()
{
    HPX_TEST_EQ(run_tool(hpx::util::format(
                    "--tensix --tensix-on=thread --tensix-cores=1,2 "
                    "--tensix-runs=1 --tensix-calls=2 --output {}",
                    quote_text(thread_file))),
        0);
    {
        hpx::util::section file;
        file.read(thread_file);
        HPX_TEST(
            !file.has_entry("hpx.task_size_chunk_size.tensix.core_cost_ns"));
        HPX_TEST(
            read_file(thread_file).find("not written") != std::string::npos);
    }

    // without a value: the module's default
    HPX_TEST_EQ(run_tool("--tensix --check=" + quote_text(thread_file)), 0);

    write_given(given_file, "1234");
    HPX_TEST_EQ(run_tool("--tensix --check=" + quote_text(given_file)), 0);

    // more than HPX takes: the executor keeps the default
    write_given(wrong_file, "2000000");
    HPX_TEST_NEQ(run_tool("--tensix --check=" + quote_text(wrong_file)), 0);

    return hpx::util::report_errors();
}
