//  Copyright (c) 2014-2026 Hartmut Kaiser
//  Copyright (c) 2014 Patricia Grubel
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The example 1d_stencil_4 with the partitions in the memory of Tensix cores, and
// its algorithms running there. Two things differ from the original: the
// allocator of the partitions' data, and the execution policy. Each partition is
// divided among the cores, which copy the elements at their borders to each
// other.
//
// Without a card, it runs in Tenstorrent's simulator:
//
//      1d_stencil_4_tensix --program=1d_stencil_4_tensix_kernel.bin
//          --ttsim=<libttsim_bh.so> --cores=4 --verify

#include <hpx/algorithm.hpp>
#include <hpx/assert.hpp>
#include <hpx/chrono.hpp>
#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/compute_local.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/modules/synchronization.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "1d_stencil_4_tensix_operators.hpp"

///////////////////////////////////////////////////////////////////////////////
// Command-line variables
bool header = true;    // print csv heading
real k = 0.5f;         // heat transfer coefficient
real dt = 1.;          // time step
real dx = 1.;          // grid spacing

inline std::size_t idx(std::size_t i, int dir, std::size_t size)
{
    if (i == 0 && dir == -1)
        return size - 1;
    if (i == size - 1 && dir == +1)
        return 0;

    HPX_ASSERT((i + dir) < size);

    return i + dir;
}

///////////////////////////////////////////////////////////////////////////////
// The partitions' data lives in the memory of Tensix cores, and the algorithms
// run there. Each partition is divided among all cores of the policy.
using allocator_type = hpx::tensix::experimental::block_allocator<real>;
using pointer = hpx::tensix::experimental::device_ptr<real>;
using const_pointer = hpx::tensix::experimental::device_ptr<real const>;
using hpx::execution::experimental::num_cores;
inline auto policy =
    hpx::execution::par.on(hpx::tensix::experimental::tensix_device)
        .with(num_cores(1));

// with room for one element of each neighboring core and partition
inline allocator_type get_allocator()
{
    return allocator_type(policy, 1);
}
// for the operators, which run on the Tensix cores
template <typename T>
auto get_data(hpx::tensix::experimental::target_ptr<T> p)
{
    return p.device_ptr();
}
using vector_type = hpx::compute::vector<real, allocator_type>;

// Creating a vector of a given size initializes all of its elements. Each time
// step needs a new vector for every partition, so we keep the vectors of
// finished time steps and hand them out again.
class vector_store
{
public:
    static vector_store& instance()
    {
        static vector_store store;
        return store;
    }

    vector_type get(std::size_t size)
    {
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            if (!free_.empty() && free_.back().size() == size)
            {
                vector_type v = std::move(free_.back());
                free_.pop_back();
                return v;
            }
        }
        return vector_type(size, get_allocator());
    }

    void put(vector_type&& v)
    {
        std::lock_guard<hpx::spinlock> l(mtx_);
        free_.push_back(std::move(v));
    }

private:
    hpx::spinlock mtx_;
    std::vector<vector_type> free_;
};

///////////////////////////////////////////////////////////////////////////////
// Our partition data type: a vector (see vector_type above). The vector goes
// back to the store once the partition is gone.
struct partition_data
{
public:
    partition_data() = default;

    explicit partition_data(std::size_t size)
      : data_(vector_store::instance().get(size))
    {
    }

    // the initial values (the policy waits for the algorithm)
    partition_data(std::size_t size, real initial_value)
      : data_(vector_store::instance().get(size))
    {
        real base_value = initial_value * real(size);
        hpx::for_each_n(policy, hpx::util::counting_iterator<index_type>(0),
            size, hpx::nano_task(initial_value_operator{data(), base_value}));
        update_halo(policy, data_);
    }

    // a moved-from partition is left without a vector
    partition_data(partition_data&& rhs) noexcept
      : data_(std::exchange(rhs.data_, vector_type()))
    {
    }
    partition_data& operator=(partition_data&& rhs) noexcept
    {
        if (this != &rhs)
        {
            release();
            data_ = std::exchange(rhs.data_, vector_type());
        }
        return *this;
    }

    ~partition_data()
    {
        release();
    }

    std::size_t size() const
    {
        return data_.size();
    }

    real operator[](std::size_t i) const
    {
        return data_[i];
    }

    const_pointer data() const
    {
        return get_data(data_.data());
    }
    pointer data()
    {
        return get_data(data_.data());
    }

    // The elements of the neighboring partitions next to this one. They aren't
    // part of its value: only the time step that computes the next state of
    // this partition uses them.
    void set_neighbors(real left, real right) const
    {
        set_outer_halo(data_, &left, &right);
    }

    vector_type& vector()
    {
        return data_;
    }
    vector_type const& vector() const
    {
        return data_;
    }

private:
    void release()
    {
        if (!data_.empty())
            vector_store::instance().put(std::move(data_));
    }

    mutable vector_type data_;    // see set_neighbors
};

std::ostream& operator<<(std::ostream& os, partition_data const& c)
{
    std::vector<real> h(c.size());
    hpx::copy(c.vector().begin(), c.vector().end(), h.begin());

    os << "{";
    for (std::size_t i = 0; i != h.size(); ++i)
    {
        if (i != 0)
            os << ", ";
        os << h[i];
    }
    os << "}";
    return os;
}

///////////////////////////////////////////////////////////////////////////////
struct stepper
{
    // Our data for one time step
    typedef hpx::shared_future<partition_data> partition;
    typedef std::vector<partition> space;

    // The partitioned operator, it invokes the heat operator above on all
    // elements of a partition. The future it returns becomes ready once the new
    // partition can be used.
    static hpx::future<partition_data> heat_part(partition const& left_future,
        partition const& middle_future, partition const& right_future)
    {
        partition_data const& left = left_future.get();
        partition_data const& middle = middle_future.get();
        partition_data const& right = right_future.get();

        std::size_t size = middle.size();
        partition_data next(size);

        middle.set_neighbors(left[left.size() - 1], right[0]);

        // each core does the second right after its part of the first
        auto const task = policy(hpx::execution::task);
        auto loop = hpx::for_each_n(task,
            hpx::util::counting_iterator<index_type>(0), size,
            hpx::nano_task(
                heat_operator{middle.data(), next.data(), k * dt / (dx * dx)}));
        auto halo = update_halo(task, next.vector());

        // keeps the old partition until the new one is ready
        return hpx::dataflow(
            hpx::launch::sync,
            [next = std::move(next), middle_future](
                auto loop, auto halo) mutable {
                loop.get();
                halo.get();
                return std::move(next);
            },
            std::move(loop), std::move(halo));
    }

    // do all the work on 'np' partitions, 'nx' data points each, for 'nt'
    // time steps, limit depth of dependency tree to 'nd'
    hpx::future<space> do_work(
        std::size_t np, std::size_t nx, std::size_t nt, std::uint64_t nd)
    {
        using hpx::dataflow;

        // U[t][i] is the state of position i at time t.
        std::vector<space> U(2);
        for (space& s : U)
            s.resize(np);

        // Initial conditions: f(0, i) = i
        auto range = hpx::util::counting_shape(np);
        using hpx::execution::par;
        hpx::ranges::for_each(par, range, [&U, nx](std::size_t i) {
            U[0][i] = hpx::make_ready_future(partition_data(nx, real(i)));
        });

        // limit depth of dependency tree
        auto sem = std::make_shared<hpx::sliding_semaphore>(nd);

        // Actual time step loop
        for (std::size_t t = 0; t != nt; ++t)
        {
            space const& current = U[t % 2];
            space& next = U[(t + 1) % 2];

            for (std::size_t i = 0; i != np; ++i)
            {
                // the step returns a future as well: only one for both
                next[i] =
                    hpx::future<partition_data>(dataflow(hpx::launch::async,
                        &stepper::heat_part, current[idx(i, -1, np)],
                        current[i], current[idx(i, +1, np)]));
            }

            // every nd time steps, attach additional continuation which will
            // trigger the semaphore once computation has reached this point
            if ((t % nd) == 0)
            {
                next[0].then([sem, t](partition&&) {
                    // inform semaphore about new lower limit
                    sem->signal(static_cast<std::int64_t>(t));
                });
            }

            // suspend if the tree has become too deep, the continuation above
            // will resume this thread once the computation has caught up
            sem->wait(static_cast<std::int64_t>(t));
        }

        // Return the solution at time-step 'nt'.
        return hpx::when_all(U[nt % 2]);
    }
};

///////////////////////////////////////////////////////////////////////////////
// Starts the program on the Tensix cores
std::vector<std::unique_ptr<hpx::tensix::experimental::tensix_core>> make_cores(
    hpx::program_options::variables_map& vm)
{
    namespace tensix = hpx::tensix::experimental;

    unsigned const count = vm["cores"].as<unsigned>();
    unsigned const x = vm["x"].as<unsigned>();
    unsigned const y = vm["y"].as<unsigned>();
    std::string const program = vm["program"].as<std::string>();
    if (count == 0)
        throw std::runtime_error("--cores must be at least 1");

    std::vector<std::unique_ptr<tensix::tensix_core>> cores;
    for (unsigned i = 0; i != count; ++i)
    {
        std::unique_ptr<tensix::device_memory> memory;
        if (vm.count("ttsim"))
        {
            memory = std::make_unique<tensix::ttsim_memory>(
                vm["ttsim"].as<std::string>(), x, y + i, program);
        }
        else
        {
            memory = std::make_unique<tensix::card_memory>(
                x, y + i, vm["window"].as<unsigned>() + 2 * i, program);
        }
        cores.push_back(
            std::make_unique<tensix::tensix_core>(std::move(memory)));
    }
    return cores;
}

// Compares the solution with the same calculation in the memory of the
// application. Small differences are possible, as the compiler may use fused
// multiply-add there.
bool verify(stepper::space const& solution, std::size_t np, std::size_t nx,
    std::size_t nt)
{
    // one more element at each end, see heat_operator
    std::vector<real> current(np * nx + 2);
    std::vector<real> next(np * nx + 2);
    for (std::size_t i = 0; i != np; ++i)
    {
        for (std::size_t k = 0; k != nx; ++k)
            current[i * nx + k + 1] = real(i) * real(nx) + real(k);
    }
    for (std::size_t t = 0; t != nt; ++t)
    {
        current.front() = current[np * nx];
        current.back() = current[1];
        heat_operator const op{
            current.data() + 1, next.data() + 1, k * dt / (dx * dx)};
        for (std::size_t i = 0; i != np * nx; ++i)
            op(index_type(i));
        std::swap(current, next);
    }

    real const largest = real(np * nx);    // of the initial values
    std::size_t wrong = 0;
    for (std::size_t i = 0; i != np; ++i)
    {
        std::vector<real> values(nx);
        auto const& v = solution[i].get().vector();
        hpx::copy(v.begin(), v.end(), values.begin());
        for (std::size_t k = 0; k != nx; ++k)
        {
            real const difference = values[k] - current[i * nx + k + 1];
            if (!(std::abs(difference) <= 1e-5f * largest))
                ++wrong;
        }
    }
    if (wrong != 0)
        std::cerr << wrong << " of " << np * nx << " values are wrong\n";
    return wrong == 0;
}

///////////////////////////////////////////////////////////////////////////////
int hpx_main(hpx::program_options::variables_map& vm)
{
    std::size_t np = vm["np"].as<std::size_t>();    // Number of partitions.
    std::size_t nx = vm["nx"].as<std::size_t>();    // Number of grid points.
    std::size_t nt = vm["nt"].as<std::size_t>();    // Number of steps.
    std::uint64_t nd =
        vm["nd"].as<std::uint64_t>();    // Max depth of dep tree.

    if (vm.count("no-header"))
        header = false;

    auto const cores = make_cores(vm);
    policy = policy.with(num_cores(cores.size()));

    // Create the stepper object
    stepper step;

    // Measure execution time.
    std::uint64_t t = hpx::chrono::high_resolution_clock::now();

    // Execute nt time steps on nx grid points and print the final solution.
    hpx::future<stepper::space> result = step.do_work(np, nx, nt, nd);

    stepper::space solution = result.get();
    hpx::wait_all(solution);

    std::uint64_t elapsed = hpx::chrono::high_resolution_clock::now() - t;

    // Print the final solution
    if (vm.count("results"))
    {
        for (std::size_t i = 0; i != np; ++i)
            std::cout << "U[" << i << "] = " << solution[i].get() << std::endl;
    }

    if (header)
    {
        std::cout << "OS_Threads,Tensix_Cores,Execution_Time_sec,"
                     "Points_per_Partition,Partitions,Time_Steps\n";
    }
    std::cout << hpx::get_os_thread_count() << ", " << cores.size() << ", "
              << static_cast<double>(elapsed) / 1e9 << ", " << nx << ", " << np
              << ", " << nt << std::endl;

    bool const success =
        vm.count("verify") == 0 || verify(solution, np, nx, nt);
    hpx::local::finalize();
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char* argv[])
{
    using namespace hpx::program_options;

    // Configure application-specific options.
    options_description desc_commandline;

    // clang-format off
    desc_commandline.add_options()
        ("results", "print generated results (default: false)")
        ("verify", "compare the results with those of the CPU")
        ("nx", value<std::size_t>()->default_value(10),
         "Local x dimension (of each partition)")
        ("nt", value<std::size_t>()->default_value(45),
         "Number of time steps")
        ("nd", value<std::uint64_t>()->default_value(10),
         "Number of time steps to allow the dependency tree to grow to")
        ("np", value<std::size_t>()->default_value(10),
         "Number of partitions")
        ("k", value<real>(&k)->default_value(0.5f),
         "Heat transfer coefficient (default: 0.5)")
        ("dt", value<real>(&dt)->default_value(1.0f),
         "Timestep unit (default: 1.0[s])")
        ("dx", value<real>(&dx)->default_value(1.0f),
         "Local x dimension")
        ("program", value<std::string>()->default_value("kernel.bin"),
         "the program for the Tensix cores")
        ("cores", value<unsigned>()->default_value(1),
         "number of Tensix cores, on the card at most 4 per node")
        ("ttsim", value<std::string>(),
         "use this simulator (the file libttsim_bh.so) instead of the card")
        ("x", value<unsigned>()->default_value(1),
         "position of the first core, the others are at the next y")
        ("y", value<unsigned>()->default_value(2), "")
        ("window", value<unsigned>()->default_value(216),
         "card: the first 2 MB window to use, each core needs two")
        ("no-header", "do not print out the csv header row")
    ;
    // clang-format on

    // Initialize and run HPX
    hpx::local::init_params init_args;
    init_args.desc_cmdline = desc_commandline;

    return hpx::local::init(hpx_main, argc, argv, init_args);
}
