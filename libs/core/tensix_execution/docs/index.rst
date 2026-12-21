..
    Copyright (c) 2026 TheHPXProject

    SPDX-License-Identifier: BSL-1.0
    Distributed under the Boost Software License, Version 1.0. (See accompanying
    file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

.. _modules_tensix_execution:

================
tensix_execution
================

This module has the tile pack, ``tensix::experimental::simd<float,
simd_abi::tile>``: the interface of ``std::experimental::simd`` for a pack of
1,024 floats, one 32x32 tile in the register file of a Tensix core. The datapar
loops of the module :ref:`tensix_algorithms <modules_tensix_algorithms>` are
written with it.

``hpx/tensix_execution/datapar/simd.hpp`` is plain C++ and includes no header
of |hpx|_. A Tensix program compiles it three times, once for each compute
processor of the core (unpack, math, pack, selected by ``LLK_TRISC_UNPACK``,
``LLK_TRISC_MATH`` and ``LLK_TRISC_PACK`` with ``TENSIX_SIMD_DEVICE``), with
Tenstorrent's kernels: tt-llk for the data movement and tt-metal's SFPU
kernels, those of its compute kernel API, for the arithmetic. Each processor
does its part of every operation: the unpacker loads a tile into the register
file, the SFPU computes, the packer stores it. Without ``TENSIX_SIMD_DEVICE``
a model of the same operations runs on the CPU, for tests.

Only ``float`` is implemented. The control flow must not depend on the values
of the lanes, as only the math processor sees them. Tiles are loaded and
stored at 16-byte aligned addresses (``memory_alignment_v``); a one-lane pack,
``simd<float, simd_abi::scalar>``, does the elements before and after them,
and only the pack processor stores it. The module's global header leaves the
pack out: it isn't for the CPUs of the card.

``hpx/tensix_execution/compute_program.hpp`` is the main loop of these
processors. ``add_hpx_tensix_program`` compiles it with the kernels of its
``COMPUTE_HEADER``, see :ref:`async_tensix <modules_async_tensix>`.
