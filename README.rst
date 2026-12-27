..
    Copyright (c) 2026 TheHPXProject

    SPDX-License-Identifier: BSL-1.0
    Distributed under the Boost Software License, Version 1.0. (See accompanying
    file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

===============================
HPX modules for Blackhole cards
===============================

Modules that let `HPX <https://github.com/TheHPXProject/hpx>`_ use Tenstorrent's
Blackhole cards. They are for applications that run on the card itself, on Linux
on its RISC-V CPUs.

* ``async_tensix``: runs kernels on the Tensix cores, see its `documentation
  <libs/core/async_tensix/docs/index.rst>`_.
* ``tensix_execution``: the tile pack for the datapar loops on the Tensix
  cores, see its `documentation <libs/core/tensix_execution/docs/index.rst>`_.
* ``tensix_algorithms``: runs ``hpx::for_each`` on the Tensix cores, and has
  the datapar loops for them, see its `documentation
  <libs/core/tensix_algorithms/docs/index.rst>`_. The example
  ``1d_stencil_4_tensix`` is a 1D stencil.
* ``parcelport_blackhole``: connects the localities on the four CPUs of a card
  over the network of the chip, see its `documentation
  <libs/full/parcelport_blackhole/docs/index.rst>`_.

Building
========

The modules are built as a part of HPX:

.. code-block:: shell-session

    $ cmake -S <HPX> -B build \
          -DHPX_WITH_EXTERNAL_MODULES=https://github.com/TheHPXProject/hpx-blackhole-modules.git ...

This can also be the path of a local directory. ``-DHPX_WITH_TENSIX=OFF`` leaves
out the support for the Tensix cores, ``-DHPX_WITH_PARCELPORT_BLACKHOLE=OFF`` the
parcelport. The parcelport is also left out without ``HPX_WITH_NETWORKING`` or
``HPX_WITH_DISTRIBUTED_RUNTIME``.

HPX needs the option ``HPX_WITH_EXTERNAL_MODULES`` and the function
``hpx::atomic_thread_fence``.

Build everything for the card's nodes with the vector extension of their X280
cores, ``-march=rv64gcv``: HPX with the modules, and the applications. Put it
into the toolchain file for the nodes (``CMAKE_C_FLAGS_INIT``,
``CMAKE_CXX_FLAGS_INIT``) or into ``CMAKE_C_FLAGS`` and ``CMAKE_CXX_FLAGS``, for
every build type. The parcelport copies with vector instructions when the
compiler uses the extension, and with 8-byte stores otherwise, which makes it
much slower; its configuration warns then. Code built with ``-march=rv64gcv``
doesn't run on riscv64 cores without the vector extension (RVV 1.0). QEMU's user
mode (8.2 and later) runs it.

Programs for the Tensix cores need Tenstorrent's compiler `sfpi
<https://github.com/tenstorrent/sfpi>`_. Set ``SFPI_ROOT`` if it isn't in
``/opt/tenstorrent/sfpi``. The CI uses version 8.6.0, the one of tt-metal
v0.85.0-rc1.

Programs for the compute processors of these cores (``COMPUTE_HEADER`` of
``add_hpx_tensix_program``) also need headers of tt-metal, from the CMake package
``tt_metal_llk`` of `our fork <https://github.com/TheHPXProject/tt-metal>`_
(``tt_metal/llk_headers``), and the version of sfpi that they are made for. Set
``tt_metal_llk_ROOT`` to the directory where it is installed. Without it, the
tests of these programs are left out.

Testing without a card
======================

The tests and the example for the Tensix cores also run in Tenstorrent's simulator
`ttsim <https://github.com/tenstorrent/ttsim>`_. The tests of the parcelport use
files instead of the memory of the card. This directory can be built for that. It
fetches HPX and builds it with the modules:

.. code-block:: shell-session

    $ cmake -S . -B build -DTTSIM_ROOT=<directory of libttsim_bh.so> \
          -DHPX_WITH_TESTS=ON -DHPX_WITH_EXAMPLES=ON ...
    $ cmake --build build --target check

Add ``-DHPX_WITH_SUPERVISION=ON`` for the tests of nodes that die or start
again, most of them are built only with it (or with
``HPX_WITH_FORCE_DISCONNECT``).

Set ``HPX_COMMIT`` to use another version of HPX, or
``FETCHCONTENT_SOURCE_DIR_HPX`` to use an existing directory.
