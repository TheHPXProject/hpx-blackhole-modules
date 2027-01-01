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
it only needs the headers in ``hpx/async_tensix/kernel``, which are plain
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
* ``COMPUTE_HEADER``: A header with kernels for the compute processors of the
  core, listed with ``HPX_TENSIX_KERNELS`` in ``COMPUTE_NAMESPACE`` (see below).
  ``COMPUTE_FLAGS`` are additional flags for them. ``SIMULATOR`` compiles them
  for Tenstorrent's simulator, which doesn't have everything that a card has.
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

Targets
=======

A ``target`` is one Tensix core, as a place for data and kernels. It has the same
role as those of the modules :ref:`compute_local <modules_compute_local>` and
:ref:`async_cuda <modules_async_cuda>`. ``get_local_targets`` returns one for
each ``tensix_core`` that the application has created. Executors can be
created for some of them:

.. code-block:: c++

    std::vector<tensix::target> targets = tensix::get_local_targets();
    tensix::tensix_executor exec(targets[0]);

``tensix_device`` is the ``tensix_executor`` for all targets. The allocator
``block_allocator`` and the parallel algorithms are in the module
:ref:`tensix_algorithms <modules_tensix_algorithms>`.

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

A core on the card reports the end of each command to a word in the memory of
its node, which the poll reads much faster than the core's own memory: each
node has a 16 MB block of its memory reserved for the nodes (see the Blackhole
parcelport), and the core writes to a word for it in the last 64 KB, through
the block's uncached alias. The reports need that reservation. They are
switched off with ``--hpx:ini=hpx.tensix.completion_reports!=0`` (the ``!``
as HPX doesn't know the entry); the poll then reads the core's mailbox. A core
whose reports don't arrive fails as one that doesn't answer. ``simulated_memory`` reports to a word of the application, and
``ttsim_memory`` doesn't report.

Kernels as senders
==================

``tensix_scheduler`` is a scheduler for the same cores. A kernel written as a
function object runs on the first core with ``then``, and ``bulk`` or
``bulk_unchunked`` run one that is called with an index on all cores, each with
one block of the indices:

.. code-block:: c++

    namespace ex = hpx::execution::experimental;
    tensix::tensix_scheduler sched(exec);

    auto next = [&](float x) {
        return ex::schedule(sched) | ex::then(scale{x, 3.0f});
    };
    hpx::future<float> f = ex::make_future(next(2.0f) | ex::let_value(next));

Here the second kernel starts when the first one ends, without an HPX thread or
a future in between. That is where senders save time: a single kernel followed
by ``make_future`` or ``sync_wait`` costs as much as ``async_execute``.

``bind_kernel`` makes such a function object of a kernel with a number, or of a
lambda in a kernel list, and its arguments. The executor of HPX that returns
senders takes this scheduler: ``ex::explicit_scheduler_executor(sched)``.

Functions of the application can't run on this scheduler, so they have to come
after ``continues_on`` with another one. Only the function of ``let_value`` and
those that handle errors can follow a kernel directly. They run between two
tasks on the worker thread that has seen the end of the kernel, so they must be
short and must not wait.

Kernels on the compute processors
=================================

The kernels so far run on the first processor of a Tensix core. Three more, the
compute processors, control the coprocessor of the core, which calculates with
tiles of 1,024 values. Kernels for them use the tile pack of the module
:ref:`tensix_execution <modules_tensix_execution>`, mostly through the datapar
loops of :ref:`tensix_algorithms <modules_tensix_algorithms>`. They are written
as function objects and listed like all others, but in a header of their own:

.. code-block:: c++

    // tiles.hpp
    #include <hpx/async_tensix/kernel/compute.hpp>
    #include <hpx/async_tensix/kernel/kernel_list.hpp>
    #include <hpx/tensix_algorithms/datapar/for_each.hpp>

    namespace tiles {

        struct scale
        {
            std::uint32_t data, count;    // an address in the core's memory
            float factor;

            void operator()() const
            {
                tensix::experimental::datapar::for_each_n(
                    hpx::tensix::experimental::core_pointer<float>(data), count,
                    [f = *this](auto& v) { v = v * f.factor; });
            }
        };

        HPX_TENSIX_KERNELS(scale);
    }

.. code-block:: cmake

    add_hpx_tensix_program(app_program
        HEADER kernels.hpp NAMESPACE app    # for the first processor, optional
        COMPUTE_HEADER tiles.hpp COMPUTE_NAMESPACE tiles
        TARGET app)

.. code-block:: c++

    // the application
    tensix::tensix_executor exec(pool.acquire(app_program()));
    hpx::future<void> f = hpx::async(exec, tiles::scale{address, 5000, 2.0f});

The first processor still takes the commands. It hands those that it has no
kernel for to the compute processors, which it has started once, and waits until
all three have finished. So the kernels of a core run one after the other, on
whichever processors. Handing one over takes about 300 cycles.

- All three processors run the same kernel, each does its part. The control flow
  of a kernel must not depend on values that only one of them has.
- Such a program has 92 KB, 60 KB of them at the end of the core's memory.
  ``block_allocator`` leaves them out; ``tensix_core::data_end`` returns where
  they begin. Each processor has 16 KB for its code.
- ``algorithm<F>`` entries aren't possible, as they work element by element.
- A program without ``SIMULATOR`` is for a card, and may end the simulator.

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
        memory = std::make_unique<tensix::card_memory>(1, 2, "kernel.bin");

    tensix::tensix_core core(std::move(memory));

Nothing else in the application changes.

* ``card_memory`` is a core of the card. Its arguments are the position of the
  core and the program. It uses the 2 MB windows 16 to 136 of the CPU, which
  nothing else on the node may use.
* ``ttsim_memory`` runs the same program in `ttsim
  <https://github.com/tenstorrent/ttsim>`_, Tenstorrent's simulator. All simulated
  cores of an application are on one card and can copy to each other. The results
  are those of the hardware, the times aren't.
* ``simulated_memory`` runs kernels on a thread of the application instead, and
  needs neither the simulator nor Tenstorrent's compiler.

Replaying command lists of tt-metal
===================================

With ``HPX_TENSIX_WITH_REPLAY=ON`` (off by default), an application on the CPUs of
the card can replay a command list that tt-metal saved on the host. This needs
``tt_metal_replay`` of `TheHPXProject/tt-metal
<https://github.com/TheHPXProject/tt-metal>`_, which is built and installed on its
own; CMake finds it through ``CMAKE_PREFIX_PATH``. tt-metal on the host opens the
card and hands over a command queue as a file:

.. code-block:: c++

    #include <hpx/async_tensix/replay.hpp>

    tensix::replay_queue queue(handover);    // the contents of the file
    tensix::replayed_command_list list(queue, saved_list);
    list.write_to_device();    // once
    list.replay();
    queue.wait();              // until the Tensix cores have run it

``list.replay()`` returns as soon as the commands are in the queue. Several replays run
in the order they were queued in; ``queue.wait()`` waits for all of them.
``queue.handover()`` tells the host where the queue was left. The example
``tensix_replay`` does this from the command line. The replay uses the 2 MB windows
160 to 191 of the CPU.

An application that uses ``tt_metal_replay`` itself, for instance to read and write
tensors in the card's memory between the replays, reaches the chip through
``chip_memory`` from ``hpx/async_tensix/chip_memory.hpp``, the ``DeviceMemory`` of
``tt_metal_replay``. That header includes those of ``tt_metal_replay``, so it has to be
included explicitly, and the application links with ``TT::Metalium::Replay``. The
process mustn't be confined to some of the CPUs of its node by a cpuset (HPX's own
binding is fine): ``chip_memory`` waits on each of them for the writes of an earlier
program before it uses a window, and throws if it can't.

.. warning::

   On a card whose CPUs run Linux, tt-metal on the host must keep off the memory of
   Linux, the DRAM channels 5, 6 and 7. Otherwise it overwrites it as soon as it opens
   the card. TheHPXProject's tt-metal does with
   ``TT_METAL_RESERVED_DRAM_CHANNELS=4,5,6,7`` (it needs a number of channels that is
   a power of two).

See the :ref:`API reference <modules_async_tensix_api>` of this module for more
details.
