..
    Copyright (c) 2026 TheHPXProject

    SPDX-License-Identifier: BSL-1.0
    Distributed under the Boost Software License, Version 1.0. (See accompanying
    file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

.. _modules_parcelport_blackhole:

====================
parcelport_blackhole
====================

The four RISC-V CPUs of a Tenstorrent Blackhole card run a Linux of their own
each. This parcelport connects |hpx|_ localities on these nodes over the network
of the chip. Build |hpx|_ with the repository of this module in
``HPX_WITH_EXTERNAL_MODULES`` and with ``HPX_WITH_NETWORKING=ON``. The |cmake|_
option ``HPX_WITH_PARCELPORT_BLACKHOLE=OFF`` leaves it out.

Every node has a block of 16 MB that the other nodes write to. The protocol is
that of the module ``parcelport_mailbox`` of |hpx|_, which the GASNet-EX and the
OpenSHMEM parcelports use as well.

The parcelport can't start an application: TCP does that. Once the localities
know each other, the parcelport is preferred over TCP for all pairs of nodes. TCP
still connects other localities, for instance one on the host of the card.

Requirements
============

* One locality per node. Only one application at a time can use the parcelport.
* Linux must not use the block: it has to be reserved in the device tree of each
  node, with ``no-map``. It is the 16 MB at ``0x4000aea00000`` on node 2, and at
  ``0x40012ea00000`` on the other nodes. The parcelport checks this, and that it
  runs on the expected node of a Blackhole card.
* Access to the memory of the other nodes, one of:

  * ``/dev/bh-nodes``, a kernel module that offers just these blocks,
  * ``/dev/mem``, which needs root.

Using the parcelport
====================

It is off unless the number of nodes is given. All nodes need the same number,
and each one its rank:

.. code-block:: shell-session

    $ export HPX_PARCELPORT_BLACKHOLE_NODES=4
    $ export HPX_PARCELPORT_BLACKHOLE_RANK=<0 to 3, the number of this node>

These are the settings in the section ``[hpx.parcel.blackhole]``:

.. list-table::
   :header-rows: 1

   * * Setting
     * Default
     * Meaning
   * * ``nodes``
     * ``${HPX_PARCELPORT_BLACKHOLE_NODES:0}``
     * The number of nodes that take part. The parcelport is off if this is less
       than 2.
   * * ``rank``
     * ``${HPX_PARCELPORT_BLACKHOLE_RANK:0}``
     * The number of this node, starting at 0.
   * * ``device``
     * ``${HPX_PARCELPORT_BLACKHOLE_DEVICE:}``
     * ``/dev/bh-nodes`` or ``/dev/mem``. If it is empty, the first one is used
       if it exists, otherwise the second one. Anything else is the prefix of
       files to use instead, see below.
   * * ``checksum``
     * ``1``
     * Whether to check the data that arrives. It has to be the same on all
       nodes.
   * * ``uncached``
     * ``${HPX_PARCELPORT_BLACKHOLE_UNCACHED:0}``
     * Whether to reach the blocks through their uncached aliases, which
       ``/dev/bh-nodes`` offers from offset 4 * 16 MB on and the windows 28 to
       31, instead of their own addresses, whose accesses go through the L3
       cache of the node that owns the block. It has to be the same on all
       nodes.
   * * ``uniform_check``
     * ``1``
     * Whether the nodes compare their settings when they start.
   * * ``sendimm``
     * ``1``
     * Whether to send parcels without queueing them first.
   * * ``worker_progress``
     * ``1``
     * Whether the worker threads receive parcels as well.
   * * ``stop_timeout``
     * ``30``
     * How long to wait for the other nodes at the end, in seconds.

Testing without a card
======================

If ``device`` is the prefix of files, the localities run on one machine and share
these files, one for each node (``<prefix>.0``, ``<prefix>.1``, ...). Everything
else is the same as on the card: the start, the messages and the end. The tests
of this module do this, so they need no card.

This doesn't test what only the card has: the windows into the memory of the
other nodes, and the order in which writes arrive there. Tenstorrent's simulator
ttsim can't help with that, as it has no CPU nodes. To test it, run
``blackhole_remote_actions_test`` on the nodes, without the option ``--files``.
