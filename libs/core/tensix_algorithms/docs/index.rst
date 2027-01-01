..
    Copyright (c) 2026 TheHPXProject

    SPDX-License-Identifier: BSL-1.0
    Distributed under the Boost Software License, Version 1.0. (See accompanying
    file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

.. _modules_tensix_algorithms:

=================
tensix_algorithms
=================

This module runs |hpx|_'s parallel algorithms on the Tensix cores of a
Tenstorrent Blackhole card, with the executors and the programs of the module
:ref:`async_tensix <modules_async_tensix>`. It needs the same build.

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
        std::make_unique<tensix::card_memory>(1, 2, "program.bin"));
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

Elements of several vectors
---------------------------

Instead of indices, a ``hpx::util::zip_iterator`` can join the iterators of
several vectors, or of one vector at several offsets. The function object gets a
tuple of references. The same algorithm then runs on the CPUs too, with ``seq``,
``par`` or ``simd``:

.. code-block:: c++

    // next, middle, left, right
    struct smooth
    {
        float factor;

        template <typename Tuple>
        void operator()(Tuple&& t) const
        {
            get<0>(t) = get<1>(t) +
                factor * (get<2>(t) - 2.0f * get<1>(t) + get<3>(t));
        }
    };

    // the program on the Tensix core
    using in = block_ptr<float const>;
    function_program<
        for_each_element<smooth, zip_ptr<block_ptr<float>, in, in, in>>>

    // the application, for the elements that have two neighbors
    auto const middle = std::as_const(u).begin() + 1;
    hpx::for_each_n(policy,
        hpx::util::zip_iterator(next.begin() + 1, middle, middle - 1, middle + 1),
        u.size() - 2, smooth{0.25f});

``get`` has no namespace, as the tuples of the two sides have different types.
There can be 9 iterators, as many as a stencil in three dimensions needs.
Members of the function object take the place of iterators, one for 4 bytes. On
several cores, the first iterator has to run over all elements of its vector,
and the others may also reach the elements of the halo, see below.

Several cores
=============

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

``hpx::for_each`` and ``hpx::for_each_n`` also run on a ``tensix_scheduler``
(see :ref:`async_tensix <modules_async_tensix>`). They return a sender then, so
that they can be part of a chain:

.. code-block:: c++

    namespace ex = hpx::execution::experimental;
    ex::explicit_scheduler_executor const exec{
        tensix::tensix_scheduler(tensix::tensix_device)};
    auto const on_cores = hpx::execution::par(hpx::execution::task).on(exec);

    auto s = hpx::for_each(on_cores, v.begin(), v.end(), scale{2.0f}) |
        ex::let_value([&](auto const&) {
            return hpx::for_each(on_cores, v.begin(), v.end(), scale{3.0f});
        });
    hpx::this_thread::experimental::sync_wait(std::move(s));

Only the policy with ``hpx::execution::task`` works there.

The halo also has room before the first and after the last element of the vector.
The application writes these elements with ``set_outer_halo(u, &before,
&after)``. A function object then needs no checks for the ends.

Datapar loops
=============

The headers in ``hpx/tensix_algorithms/datapar`` are the loops of the
algorithms for the Tensix cores themselves: plain C++ on the tile pack of the
module :ref:`tensix_execution <modules_tensix_execution>`, compiled into a
Tensix program, with no header of |hpx|_. |hpx|_'s algorithm stays on the CPU
and hands each core its chunk; the loop runs the function object over the
chunk as packs, as |hpx|_'s own datapar loops do on the CPU:

.. code-block:: c++

    #include <hpx/tensix_algorithms/datapar/for_each.hpp>

    namespace dp = tensix::experimental::datapar;

    // single elements until first is aligned for a tile, whole tiles, then
    // single elements for the rest; each pack is stored back
    dp::for_each_n(first, count, [](auto& v) { v = v * 3.0f - 2.0f; });

``transform_n`` and ``transform`` (``datapar/transform.hpp``) do the same for
``hpx::transform`` with one and with two inputs: ``f`` gets the packs of the
inputs and returns the pack that is stored. Whole tiles are taken only where
all ranges are aligned for a tile at the same element, as the unpacker and the
packer take only aligned tiles; elsewhere every element is done alone. They
return the ends of the ranges (``in_out_result``, ``in_in_out_result``).

A loop step has four tiles of the register file for its packs, and every pack,
copies and temporaries included, takes one until it is destroyed (an operator
with a temporary operand reuses its tile). Function objects should therefore take
their packs by ``const`` reference:

.. code-block:: c++

    // the two inputs and two temporaries: all four tiles
    dp::transform_n(first1, count, first2, dest,
        [](auto const& a, auto const& b) { return a * 2.0f + b * 3.0f; });

``reduce_n`` and ``reduce`` (``datapar/reduce.hpp``) combine the elements and an
initial value: the tiles element by element into one tile, which is reduced to a
single value at the end. That runs on the vector unit of the core for
``std::plus`` (the default), ``std::multiplies``, and ``minimum`` and
``maximum`` of ``tensix::experimental``, and lane by lane, therefore slowly, for
any other operation. As for ``hpx::reduce``, the order of the operations isn't
specified:

.. code-block:: c++

    float const sum = dp::reduce_n(first, count, 0.0f);
    float const largest = dp::reduce_n(
        first, count, first[0], tensix::experimental::maximum());

``transform_reduce_n`` and ``transform_reduce``
(``datapar/transform_reduce.hpp``) do the same with the results of a function
object, for one and for two inputs. With two inputs and no operations it is the
sum of the products. The accumulator takes one tile, so with two inputs one is
left for the result of the function object:

.. code-block:: c++

    float const dot = dp::transform_reduce_n(first1, count, first2, 0.0f);

    float const squares = dp::transform_reduce_n(
        first1, count, first2, 0.0f, std::plus<>(),
        [](auto const& a, auto const& b) {
            auto d = a - b;
            d *= d;
            return d;
        });

``fill_n`` and ``fill`` (``datapar/fill.hpp``) make one tile of the value and
store it as often as a section of the register file can hold stores
(``max_stores_per_section``, 8). ``copy_n`` and ``copy``
(``datapar/copy.hpp``) are ``transform`` without a calculation, so they need both
ranges aligned for a tile at the same element as well.

``count_if_n``, ``count_if`` and ``count`` (``datapar/count.hpp``),
``find_if_n``, ``find_if`` and ``find`` (``datapar/find.hpp``), and
``mismatch_n``, ``mismatch``, ``equal_n`` and ``equal``
(``datapar/mismatch.hpp``) take function objects that return a mask, a tile of
ones and zeros. The searches stop at the first tile that has the element: for
every tile the vector unit reduces the mask, and the math processor sends the
result to the other two, which makes these loops slower per tile than the
others. ``count_if`` only adds up the masks:

.. code-block:: c++

    std::size_t const n = dp::count_if_n(
        first, count, [](auto const& v) { return v > 0.5f; });
    float const* const p = dp::find(first, last, 0.0f);

``min_element_n``, ``max_element_n`` and ``minmax_element_n``, and the forms with
an end (``datapar/minmax.hpp``), find the value with ``reduce`` first and then its
position with ``find``. The values must not be NaN.

The unit tests ``datapar_*`` check the loops against |hpx|_'s algorithms with the
CPU model of the tile pack. The global header of the module leaves these headers
out.

The kernels in ``tests/kernels`` run the loops and the operations of the tile pack
on a Tensix core in Tenstorrent's simulator, with the test harness of
`tt-llk <https://github.com/tenstorrent/tt-metal/tree/main/tt_metal/tt-llk>`_. They
don't need |hpx|_ to be built:

.. code-block:: shell-session

    $ TTSIM_ROOT=<directory of libttsim_bh.so> \
          libs/core/tensix_algorithms/tests/kernels/run_kernels.sh ~/tt-llk -n 8

The first run downloads the harness, its compiler and its Python packages to the
given directory, about 1.5 GB. The arguments after it go to ``pytest``; for
instance ``-k reduce`` selects kernels.

Tuning the cost of a core
=========================

How many cores a loop runs on is chosen by HPX's ``task_size_chunk_size``,
which weighs the work of the loop against what each core costs it:
``hpx.task_size_chunk_size.tensix.core_cost_ns`` (2800 by default, the
module's measurement on the card). With ``HPX_WITH_TUNING_TOOL=ON`` the module
adds the area ``--tensix`` to ``hpx_tune``, which measures that cost on the
card this Linux runs on and writes it into the tool's file:

.. code-block:: shell-session

    $ hpx_tune --tensix --tensix-node=1 -o tensix.ini
    $ my_application --hpx:config=tensix.ini

The area starts ``tensix_launch_costs``, a program of the module next to
``hpx_tune``, which times ``hpx::copy`` with one tile per core on 1, 2, 4, 8,
16 and 30 cores (``--tensix-cores``); the slope of a line through the times is
the cost of a core. With ``--tensix-on=thread`` or ``ttsim`` the area measures
but writes nothing, as those times say nothing about the card.
``hpx_tune --tensix --check=tensix.ini`` checks that ``tensix_executor``, started
with the file, has the value the file gives.

Example
=======

``1d_stencil_4_tensix`` is the example ``1d_stencil_4`` (see
:ref:`examples_1d_stencil`) with its data in the memory of Tensix cores, and its
algorithms running there. It is built with ``HPX_WITH_EXAMPLES=ON``, if
Tenstorrent's compiler is found:

.. code-block:: shell-session

    $ cmake --build . --target 1d_stencil_4_tensix
    $ bin/1d_stencil_4_tensix --cores=4 --verify \
          --program=libs/core/tensix_algorithms/examples/1d_stencil_4_tensix_kernel.bin \
          --ttsim=<libttsim_bh.so>

Without ``--ttsim`` it uses the card. ``--verify`` compares the result with the
same calculation on the CPU. The tests of |hpx|_ run it in this way in the
simulator, if ``TTSIM_ROOT`` is set.

See the :ref:`API reference <modules_tensix_algorithms_api>` of this module for more
details.
