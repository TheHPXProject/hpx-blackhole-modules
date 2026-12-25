//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/config.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/ini.hpp>
#include <hpx/modules/program_options.hpp>
#include <hpx/modules/tuning.hpp>

#include "area.hpp"
#include "child.hpp"
#include "tensix_area.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hpx_tune {

    namespace {

        namespace po = hpx::program_options;
        namespace tuning = hpx::tuning;
        namespace ht = hpx::tensix::experimental;

        char const* const core_cost_key =
            "hpx.task_size_chunk_size.tensix.core_cost_ns";
        char const* const start_cost_key =
            "hpx.task_size_chunk_size.tensix.start_cost_ns";

        // the time of a call of tensix_launch_costs on a number of cores
        struct launch_time
        {
            std::size_t cores = 0;
            double median_ns = 0.0;
            double min_ns = 0.0;
            double max_ns = 0.0;
        };

        // a line through the times: ns = intercept + slope * cores
        struct line
        {
            double intercept = 0.0;
            double slope = 0.0;
        };

        // least squares, over at least two numbers of cores
        line fit(std::vector<launch_time> const& times)
        {
            double const n = static_cast<double>(times.size());
            auto const sum = [&](auto&& f) {
                return std::accumulate(times.begin(), times.end(), 0.0,
                    [&](double s, launch_time const& t) { return s + f(t); });
            };
            double const sx =
                sum([](launch_time const& t) { return double(t.cores); });
            double const sy =
                sum([](launch_time const& t) { return t.median_ns; });
            double const sxx = sum([](launch_time const& t) {
                return double(t.cores) * double(t.cores);
            });
            double const sxy = sum([](launch_time const& t) {
                return double(t.cores) * t.median_ns;
            });
            double const d = n * sxx - sx * sx;
            if (d <= 0.0)
            {
                throw std::invalid_argument(
                    "--tensix-cores: at least two different numbers");
            }
            double const slope = (n * sxy - sx * sy) / d;
            return {(sy - slope * sx) / n, slope};
        }

        std::string number(double const v)
        {
            return hpx::util::format("{:.3f}", v);
        }

        std::string cores_text(std::size_t const n)
        {
            return hpx::util::format("{} core{}", n, n == 1 ? "" : "s");
        }

        // where the cores are: card, ttsim or thread; auto is card on a card
        // and nothing elsewhere (empty)
        std::string where(po::variables_map const& vm)
        {
            std::string const on = vm["tensix-on"].as<std::string>();
            if (on != "auto")
                return on;
            try
            {
                ht::card_node();
                return "card";
            }
            catch (...)
            {
                return {};
            }
        }

        // tensix_launch_costs: given, or next to this executable, or found
        // as a program without a directory is
        std::string launch_program(area_context const& context)
        {
            if (context.vm.count("tensix-program"))
                return context.vm["tensix-program"].as<std::string>();
            std::filesystem::path const self(context.executable);
            std::filesystem::path const next =
                self.parent_path() / "tensix_launch_costs";
            return self.has_parent_path() ? next.string() :
                                            std::string("tensix_launch_costs");
        }

        // the arguments of tensix_launch_costs for where the cores are
        std::vector<std::string> where_arguments(
            po::variables_map const& vm, std::string const& on)
        {
            std::vector<std::string> args = {"--on=" + on};
            if (on == "card")
                args.push_back("--node=" + vm["tensix-node"].as<std::string>());
            if (on == "ttsim")
            {
                if (!vm.count("tensix-ttsim"))
                {
                    throw std::invalid_argument(
                        "--tensix-on=ttsim needs --tensix-ttsim");
                }
                args.push_back(
                    "--ttsim=" + vm["tensix-ttsim"].as<std::string>());
            }
            return args;
        }

        child_output run(
            area_context const& context, std::vector<std::string> const& args)
        {
            std::vector<std::string> argv = {launch_program(context)};
            argv.insert(argv.end(), args.begin(), args.end());
            child_output out =
                run_program(argv, "tensix", {}, std::chrono::seconds(1800));
            if (out.exit_code != 0)
            {
                throw std::runtime_error(hpx::util::format(
                    "tensix: {} ended with exit code {}{}", argv.front(),
                    out.exit_code, out.timed_out ? " (out of time)" : ""));
            }
            return out;
        }

        // the cost of a core from the given file's entries, as the module
        // takes it: the configured value, else its default
        std::int64_t configured(hpx::util::section const& file, char const* key,
            std::chrono::nanoseconds const fallback)
        {
            if (!file.has_entry(key))
                return fallback.count();
            return static_cast<std::int64_t>(
                std::llround(std::stod(file.get_entry(key))));
        }
    }    // namespace

    po::options_description tensix_options()
    {
        po::options_description desc("Options of the tensix area");
        // clang-format off
        desc.add_options()
            ("tensix-on", po::value<std::string>()->default_value("auto"),
                "where the Tensix cores are: card, ttsim, thread, or auto "
                "(the card if this Linux runs on one, else measure nothing). "
                "Only the card's times are written")
            ("tensix-node", po::value<std::string>()->default_value("auto"),
                "on the card: the node whose cores are used, 0 to 3 or auto")
            ("tensix-ttsim", po::value<std::string>(),
                "with --tensix-on=ttsim: the file libttsim_bh.so")
            ("tensix-cores", po::value<std::string>(),
                "the numbers of cores to time a loop on, separated by commas "
                "(default: 1,2,4,8,16,30 on the card, 1,2,4 elsewhere)")
            ("tensix-runs", po::value<std::size_t>()->default_value(5),
                "how many times the calls of each number of cores are timed; "
                "the median is used")
            ("tensix-calls", po::value<std::size_t>()->default_value(100),
                "how many calls each run times")
            ("tensix-policy", po::value<std::string>()->default_value(
                "par_simd"),
                "the policy of the timed loop, par_simd or par: the cost of "
                "a core is that of starting it, so both should give about "
                "the same")
            ("tensix-program", po::value<std::string>(),
                "the program tensix_launch_costs (default: next to hpx_tune)");
        // clang-format on
        return desc;
    }

    area_result tune_tensix(area_context const& context)
    {
        po::variables_map const& vm = context.vm;
        std::string const on = where(vm);
        if (on.empty())
        {
            std::cout << "tensix: not on a card, nothing measured\n";
            return area_result{{},
                {"tensix: not on a card, nothing measured (--tensix-on)"},
                tuning::json_object({{"on", "null"}})};
        }
        if (on != "card" && on != "ttsim" && on != "thread")
        {
            throw std::invalid_argument(
                "--tensix-on: card, ttsim, thread or auto");
        }

        std::string const cores = vm.count("tensix-cores") ?
            vm["tensix-cores"].as<std::string>() :
            std::string(on == "card" ? "1,2,4,8,16,30" : "1,2,4");
        std::vector<std::string> args = where_arguments(vm, on);
        args.push_back("--cores=" + cores);
        args.push_back(hpx::util::format(
            "--runs={}", vm["tensix-runs"].as<std::size_t>()));
        args.push_back(hpx::util::format(
            "--calls={}", vm["tensix-calls"].as<std::size_t>()));
        std::string const policy = vm["tensix-policy"].as<std::string>();
        args.push_back("--policy=" + policy);

        std::vector<launch_time> times;
        for (std::string const& l : run(context, args).lines)
        {
            std::istringstream in(l);
            std::string tag;
            launch_time t;
            if (in >> tag >> t.cores >> t.median_ns >> t.min_ns >> t.max_ns &&
                tag == "launch")
            {
                times.push_back(t);
            }
        }
        if (times.size() < 2)
        {
            throw std::runtime_error(
                "tensix: tensix_launch_costs reported fewer than two numbers "
                "of cores");
        }
        line const l = fit(times);

        std::vector<std::string> comments;
        std::vector<std::string> items;
        for (launch_time const& t : times)
        {
            comments.push_back(
                hpx::util::format("tensix: a loop on {} takes {} us ({} to {})",
                    cores_text(t.cores), number(t.median_ns / 1e3),
                    number(t.min_ns / 1e3), number(t.max_ns / 1e3)));
            items.push_back(
                tuning::json_object({{"cores", std::to_string(t.cores)},
                    {"median_ns", tuning::json_number(t.median_ns)},
                    {"min_ns", tuning::json_number(t.min_ns)},
                    {"max_ns", tuning::json_number(t.max_ns)}}));
        }
        comments.push_back(hpx::util::format(
            "tensix: {} us and {} us per core (a line through the times; the "
            "first part, which every loop pays, isn't written: "
            "tensix_executor never runs a loop on the calling thread)",
            number(l.intercept / 1e3), number(l.slope / 1e3)));

        // only the card's times, and only a cost that makes sense
        std::vector<tuning::ini_section> sections;
        std::int64_t const core_cost = std::llround(l.slope);
        bool const written = on == "card" && core_cost > 0;
        if (written)
        {
            sections.push_back(tuning::ini_section{"hpx.task_size_chunk_size",
                {tuning::tuned_setting{core_cost_key, std::to_string(core_cost),
                    hpx::util::format("what one more Tensix core costs a "
                                      "loop, from {} numbers of cores",
                        times.size())}}});
            context.fingerprint.add("tensix_node",
                vm["tensix-node"].as<std::string>() == "auto" ?
                    std::to_string(ht::card_node()) :
                    vm["tensix-node"].as<std::string>());
        }
        else
        {
            comments.push_back(on != "card" ?
                    hpx::util::format(
                        "tensix: not written, the times on {} say nothing "
                        "about the card",
                        on) :
                    std::string("tensix: not written, more cores took no "
                                "longer"));
        }

        hpx::util::format_to(std::cout,
            "tensix: on {} with {}, {} us and {} us per core{}\n", on, policy,
            number(l.intercept / 1e3), number(l.slope / 1e3),
            written ? "" : " (not written)");
        if (context.verbose)
        {
            for (std::string const& c : comments)
                std::cout << "  " << c << "\n";
        }

        std::string json = tuning::json_object({{"on", tuning::json_string(on)},
            {"policy", tuning::json_string(policy)},
            {"loops", tuning::json_array(items)},
            {"intercept_ns", tuning::json_number(l.intercept)},
            {"core_cost_ns", tuning::json_number(l.slope)},
            {"written", written ? "true" : "false"}});
        return area_result{
            HPX_MOVE(sections), HPX_MOVE(comments), HPX_MOVE(json)};
    }

    verify_result verify_tensix(verify_context const& context)
    {
        hpx::util::section file;
        file.read(context.file);
        std::int64_t const core_cost =
            configured(file, core_cost_key, ht::detail::default_core_cost);
        std::int64_t const start_cost =
            configured(file, start_cost_key, ht::detail::default_start_cost);

        // the costs don't depend on where the cores are: threads do
        std::vector<std::string> const args = {"--on=thread", "--cores=1,2",
            "--verify", "--hpx:config=" + context.file};

        verify_result result;
        std::vector<std::string> items;
        for (std::string const& l : run(context.context, args).lines)
        {
            std::istringstream in(l);
            std::string tag;
            std::size_t cores = 0;
            std::int64_t runtime_core = 0;
            std::int64_t runtime_start = 0;
            if (!(in >> tag >> cores >> runtime_core >> runtime_start) ||
                tag != "costs")
            {
                continue;
            }
            bool const holds =
                runtime_core == core_cost && runtime_start == start_cost;
            result.lines.push_back(hpx::util::format(
                "{}: a core costs {} ns, starting {} ns (the file: {}, {})",
                cores_text(cores), runtime_core, runtime_start, core_cost,
                start_cost));
            if (!holds)
            {
                result.failures.push_back(hpx::util::format(
                    "{}: tensix_executor has {} ns and {} ns, the file says {} "
                    "ns and {} ns",
                    cores_text(cores), runtime_core, runtime_start, core_cost,
                    start_cost));
            }
            items.push_back(
                tuning::json_object({{"cores", std::to_string(cores)},
                    {"runtime_core_cost_ns", std::to_string(runtime_core)},
                    {"file_core_cost_ns", std::to_string(core_cost)},
                    {"runtime_start_cost_ns", std::to_string(runtime_start)},
                    {"file_start_cost_ns", std::to_string(start_cost)},
                    {"holds", holds ? "true" : "false"}}));
        }
        if (items.empty())
            result.failures.push_back("tensix_launch_costs reported no costs");
        result.report =
            tuning::json_object({{"checks", tuning::json_array(items)}});
        return result;
    }
}    // namespace hpx_tune

// after the chunk area (10), whose values for HPX's executors it doesn't
// touch, before the parcel area (20)
HPX_TUNE_REGISTER_AREA(tensix,
    hpx_tune::area{"tensix",
        "tune what one more Tensix core costs a loop on tensix_executor (on "
        "the card)",
        12, &hpx_tune::tensix_options, &hpx_tune::tune_tensix, nullptr,
        &hpx_tune::verify_tensix})
