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

* ``async_tensix``: runs kernels and ``hpx::for_each`` on the Tensix cores, see
  its `documentation <libs/core/async_tensix/docs/index.rst>`_. The example
  ``1d_stencil_4_tensix`` is a 1D stencil.

Building
========

The modules are built as a part of HPX:

.. code-block:: shell-session

    $ cmake -S <HPX> -B build \
          -DHPX_WITH_EXTERNAL_MODULES=https://github.com/TheHPXProject/hpx-blackhole-modules.git ...

This can also be the path of a local directory. ``-DHPX_WITH_TENSIX=OFF`` leaves
out the support for the Tensix cores.

HPX needs the option ``HPX_WITH_EXTERNAL_MODULES`` and the function
``hpx::atomic_thread_fence``.

Programs for the Tensix cores need Tenstorrent's compiler `sfpi
<https://github.com/tenstorrent/sfpi>`_. Set ``SFPI_ROOT`` if it isn't in
``/opt/tenstorrent/sfpi``.

Testing without a card
======================

The tests and the example also run in Tenstorrent's simulator `ttsim
<https://github.com/tenstorrent/ttsim>`_. This directory can be built for that. It
fetches HPX and builds it with the modules:

.. code-block:: shell-session

    $ cmake -S . -B build -DTTSIM_ROOT=<directory of libttsim_bh.so> \
          -DHPX_WITH_TESTS=ON -DHPX_WITH_EXAMPLES=ON ...
    $ cmake --build build --target check

Set ``HPX_COMMIT`` to use another version of HPX, or
``FETCHCONTENT_SOURCE_DIR_HPX`` to use an existing directory.
