..
    Copyright (c) 2026 TheHPXProject

    SPDX-License-Identifier: BSL-1.0
    Distributed under the Boost Software License, Version 1.0. (See accompanying
    file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

.. _modules_async_tensix:

============
async_tensix
============

This module runs kernels on the Tensix cores of a Tenstorrent Blackhole card and
returns futures for them. It is for applications that run on the card itself, on
Linux on its RISC-V CPUs. Build |hpx|_ with the repository of this module in
``HPX_WITH_EXTERNAL_MODULES``. The |cmake|_ option ``HPX_WITH_TENSIX=OFF`` leaves
it out.

A program on the Tensix core is loaded once and then waits for commands. It is
compiled separately, with Tenstorrent's compiler, and doesn't depend on |hpx|_:
it only needs the two headers in ``hpx/async_tensix/kernel``, which are plain
C++. The |cmake|_ function ``add_hpx_tensix_program`` compiles such a program. It
is there after ``find_package(HPX)``, if |hpx|_ was built with
``HPX_WITH_TENSIX``:

.. code-block:: cmake

    find_package(HPX REQUIRED)
    add_executable(app app.cpp)
    target_link_libraries(app PRIVATE HPX::hpx HPX::wrap_main)

    # creates kernel.bin in the build directory
    add_hpx_tensix_program(kernel SOURCES kernel.cpp DEPENDS operators.hpp)
    add_dependencies(app kernel)

The options of ``add_hpx_tensix_program`` are:

* ``SOURCES``: The source files of the program.
* ``HEADER``: Instead of ``SOURCES``, a header with kernels written as function
  objects, plain C++. The program serves them, and the application includes the
  same header and runs them with ``tensix_executor`` on the Tensix cores or with
  any other executor on the CPUs: they are compiled for both sides. ``CALL``
  lists the function objects that are called once, ``FUNCTION`` those for the
  parallel algorithms.
* ``TARGET``: Builds the program into this target. The generated header
  ``<name>.hpp`` declares the function ``<name>()``, which returns the program,
  so that no file has to be found at run time.
* ``DEPENDS``: Other files that the program is made of, like headers. It is
  compiled again if they change.
* ``COMPILE_FLAGS``: Flags for the compiler, in addition to those of |hpx|_.
* ``LINKER_SCRIPT``: A linker script to use instead of the one of |hpx|_.
* ``VECTOR_UNIT``: The program uses Tenstorrent's types for the vector unit
  (``sfpi.h``). Such a program can't run on the processor that takes the commands
  of the application, only on the other ones of the core.

* ``IMAGE``: The program compiled by another build, instead of compiling it
  here (see below).

Set ``SFPI_ROOT`` if Tenstorrent's compiler isn't in ``/opt/tenstorrent/sfpi``.

Tenstorrent's compiler exists only for x86_64, so a build on the nodes of a card
takes the programs from a build on a host. Each program comes with a digest of
what it is made from: its sources or kernels, the headers of |hpx|_ it includes,
and the flags. The host's build copies the programs and their digests into the
directory ``tensix_programs`` of its binary directory. A build that sets
``HPX_TENSIX_PROGRAM_DIR`` to that directory takes every program from there
instead of compiling it, with the same calls of ``add_hpx_tensix_program``, and
fails if a digest isn't that of what the program is made from in this build: an
image of other kernels would run the wrong code. ``IMAGE <file>.bin`` does the
same for one program; ``<file>.digest`` has to be next to it.

.. code-block:: bash

    # on the host, with Tenstorrent's compiler
    cmake -S app -B build-host -DHPX_DIR=...
    cmake --build build-host
    # for the card's nodes, without it
    cmake -S app -B build-card -DHPX_DIR=... \
        -DHPX_TENSIX_PROGRAM_DIR=$PWD/build-host/tensix_programs

Parallel algorithms
===================

``hpx::for_each`` and ``hpx::for_each_n`` run on the Tensix cores with the
executor ``tensix_device``. The data is in a ``hpx::compute::vector`` whose
allocator, ``block_allocator``, uses the memory of the cores:

.. code-block:: c++

    // a header for both sides, plain C++
    struct scale
    {
        float factor;

        void operator()(float& value) const
        {
            value *= factor;
        }
    };

    // the program on the Tensix core
    int main()
    {
        using namespace hpx::tensix::experimental;
        serve_commands(kernel_environment(),
            function_program<for_each_element<scale, block_ptr<float>>>());
    }

    // the application
    namespace tensix = hpx::tensix::experimental;
    using vector = hpx::compute::vector<float, tensix::block_allocator<float>>;

    tensix::tensix_core core(
        std::make_unique<tensix::card_memory>(1, 2, 220, "program.bin"));
    vector v(values.begin(), values.end());    // from a std::vector<float>
    hpx::for_each(hpx::execution::par.on(tensix::tensix_device), v.begin(),
        v.end(), scale{2.0f});
    hpx::copy(v.begin(), v.end(), values.begin());

The application and the program find each other's function objects by the name
of their type. With ``hpx::execution::par(hpx::execution::task)`` instead of
``par`` the algorithms return futures.

``hpx::copy`` moves whole blocks. The application can also access single
elements, as in ``v[0] = 1.0f``, but each such access goes to the memory of the
Tensix core. A vector can't be resized.

Indices instead of elements
---------------------------

A function object that needs more than one element runs for indices, and has
pointers as members:

.. code-block:: c++

    template <typename ConstPointer, typename Pointer>
    struct difference
    {
        ConstPointer from;
        Pointer to;

        void operator()(std::uint32_t i) const
        {
            to[i] = from[i + 1] - from[i];
        }
    };

    // the program on the Tensix core
    function_program<difference<block_ptr<float const>, block_ptr<float>>>

    // the application
    using iterator = hpx::util::counting_iterator<std::size_t>;
    hpx::for_each_n(policy, iterator(0), v.size() - 1,
        difference{std::as_const(v).data().device_ptr(), w.data().device_ptr()});

Targets
=======

A ``target`` is one Tensix core, as a place for data and kernels. It has the same
role as those of the modules :ref:`compute_local <modules_compute_local>` and
:ref:`async_cuda <modules_async_cuda>`. ``get_local_targets`` returns one for
each ``tensix_core`` that the application has created. Executors and allocators
can be created for some of them:

.. code-block:: c++

    std::vector<tensix::target> targets = tensix::get_local_targets();
    tensix::tensix_executor exec(targets[0]);
    vector v(1000, targets[0]);

``tensix_device`` is the ``tensix_executor`` for all targets.

Several cores
-------------

The algorithms use all targets of the executor, or fewer with the parameters
object ``num_cores``. |hpx|_'s algorithms ask the executor for this number, and
give it one chunk for each core:

.. code-block:: c++

    using hpx::execution::experimental::num_cores;
    auto const policy =
        hpx::execution::par.on(tensix::tensix_device).with(num_cores(4));

    using allocator = tensix::block_allocator<float>;
    vector v(values.begin(), values.end(), allocator(policy));
    hpx::for_each(policy, v.begin(), v.end(), scale{2.0f});

``block_allocator`` divides the elements into the same chunks. An allocator with
the policy of the algorithm has the elements where the algorithm needs them. On
several cores, an algorithm has to run for all elements of its vectors. With
their iterators, anything else gives an error. With indices, only a first index
other than 0 does.

A core can't read the elements of the others. If a function object needs the
neighbors of an element, give the allocator a *halo*, the number of elements
that are copied from each neighboring block, and call ``update_halo`` after the
elements have changed:

.. code-block:: c++

    vector u(1000, allocator(policy, 1));
    hpx::for_each(policy, u.begin(), u.end(), scale{2.0f});
    update_halo(u);

The cores copy these elements directly to each other, all at the same time. The
application only starts it, and waits until it is done. With the policy
``policy(hpx::execution::task)``, ``update_halo`` returns a future instead. It can
then follow an algorithm directly, as each core runs its commands in order:

.. code-block:: c++

    auto const task = policy(hpx::execution::task);
    auto f1 = hpx::for_each_n(task, iterator(0), u.size(), smooth{...});
    auto f2 = update_halo(task, u);
    hpx::when_all(f1, f2).then(...);    // or hpx::dataflow

An algorithm that is followed in this way must not read neighbors from the
vector that it changes.

``update_halo_after`` does both in one step. It wraps the function object, and
each core copies its elements right after its part of the algorithm. This needs
only one command for each core, and one future:

.. code-block:: c++

    auto f = hpx::for_each_n(
        task, iterator(0), u.size(), update_halo_after(u, smooth{...}));

The halo also has room before the first and after the last element of the vector.
The application writes these elements with ``set_outer_halo(u, &before,
&after)``. A function object then needs no checks for the ends.

Kernels
=======

``tensix_executor`` runs kernels with any arguments, and returns their results.
A header for both sides names them:

.. code-block:: c++

    inline constexpr tensix::kernel<float(std::uint32_t, float)> sum{1};

    // the application
    tensix::tensix_executor exec(core);
    hpx::future<float> f =
        hpx::async(exec, sum, v.data().device_ptr().address(), 2.0f);

``hpx::sync`` waits for the kernel, and is cheaper than waiting for a future.
``bulk_async_execute`` runs a kernel for each element of a range, and
``bulk_sync_execute`` also waits for all of them. With an executor for several
cores, the kernels on different cores run concurrently. The kernels on one core
run one after the other.

The futures become ready in the same way as those of the module
:ref:`async_cuda <modules_async_cuda>`: the worker threads of the first thread
pool poll for the end of the commands between two tasks.

Without a card
==============

A ``tensix_core`` gets an object that reaches the memory of the core. The type of
this object decides whether it is a real core or a simulated one:

.. code-block:: c++

    std::unique_ptr<tensix::device_memory> memory;
    if (simulate)
        memory = std::make_unique<tensix::ttsim_memory>(
            "libttsim_bh.so", 1, 2, "kernel.bin");
    else
        memory = std::make_unique<tensix::card_memory>(1, 2, 216, "kernel.bin");

    tensix::tensix_core core(std::move(memory));

Nothing else in the application changes.

* ``card_memory`` is a core of the card. Its arguments are the position of the
  core, the first of two windows of the CPU to reach it with, and the program.
* ``ttsim_memory`` runs the same program in `ttsim
  <https://github.com/tenstorrent/ttsim>`_, Tenstorrent's simulator. All simulated
  cores of an application are on one card and can copy to each other. The results
  are those of the hardware, the times aren't.
* ``simulated_memory`` runs kernels on a thread of the application instead, and
  needs neither the simulator nor Tenstorrent's compiler.

Example
=======

``1d_stencil_4_tensix`` is the example ``1d_stencil_4`` (see
:ref:`examples_1d_stencil`) with its data in the memory of Tensix cores, and its
algorithms running there. It is built with ``HPX_WITH_EXAMPLES=ON``, if
Tenstorrent's compiler is found:

.. code-block:: shell-session

    $ cmake --build . --target 1d_stencil_4_tensix
    $ bin/1d_stencil_4_tensix --cores=4 --verify \
          --program=libs/core/async_tensix/examples/1d_stencil_4_tensix_kernel.bin \
          --ttsim=<libttsim_bh.so>

Without ``--ttsim`` it uses the card. ``--verify`` compares the result with the
same calculation on the CPU. The tests of |hpx|_ run it in this way in the
simulator, if ``TTSIM_ROOT`` is set.

See the :ref:`API reference <modules_async_tensix_api>` of this module for more
details.
