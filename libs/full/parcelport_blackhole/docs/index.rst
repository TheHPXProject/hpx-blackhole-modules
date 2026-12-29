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

The host of the card can take part as well, as the peer after the nodes. It
writes into the nodes' blocks through windows of the card (TLB windows of the
card's driver, tt-kmd), and the nodes write into a block of 4 MB in the host's
memory that the driver allocates, through a window that points at the card's
PCIe tile.

The parcelport can't start an application: TCP does that. Once the localities
know each other, the parcelport is preferred over TCP for all pairs of peers.
TCP still connects other localities, for instance one on the host when the host
doesn't take part.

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

* Everything on the nodes built with ``-march=rv64gcv``: the parcelport copies
  into the other nodes' memory with the vector instructions of the X280 cores.
  Without them it falls back to 8-byte stores and is much slower; its
  configuration warns then.
* With the host: one locality on the host, with access to the card's device
  ``/dev/tenstorrent/<n>`` (no root). The nodes need root then, to point their
  window at the host's block, also with ``/dev/bh-nodes``. The host opens the
  device without changing the card's power state, so the clock of the nodes'
  CPUs stays as it is.

Using the parcelport
====================

It is off unless the number of nodes is given. All nodes need the same number:

.. code-block:: shell-session

    $ export HPX_PARCELPORT_BLACKHOLE_NODES=4

With the host, the nodes keep their numbers and the host is the peer after them,
with the rank of the number of nodes:

.. code-block:: shell-session

    $ export HPX_PARCELPORT_BLACKHOLE_NODES=4 HPX_PARCELPORT_BLACKHOLE_HOST=1

Each peer finds its own number (its rank): the node's number from the driver
``bh_nodes``, the number of nodes on the host, which is the console. Set it
where that doesn't work, on a node without the driver, or to start a peer as
another one:

.. code-block:: shell-session

    $ export HPX_PARCELPORT_BLACKHOLE_RANK=<0 to 3 on the nodes, 4 on the host>

These are the settings in the section ``[hpx.parcel.blackhole]``:

.. list-table::
   :header-rows: 1

   * * Setting
     * Default
     * Meaning
   * * ``nodes``
     * ``${HPX_PARCELPORT_BLACKHOLE_NODES:0}``
     * The number of nodes that take part. The parcelport is off if fewer than
       two peers take part, the nodes and the host together: one node and the
       host are enough.
   * * ``host``
     * ``${HPX_PARCELPORT_BLACKHOLE_HOST:0}``
     * Whether the host takes part (0 or 1), as the peer after the nodes. It has
       to be the same on all peers.
   * * ``rank``
     * ``${HPX_PARCELPORT_BLACKHOLE_RANK:}``
     * The number of this peer, starting at 0: the node's number on a node, the
       number of nodes on the host. If it is empty, it follows from where the
       locality runs, so that every locality can be started with the same
       settings (e.g. by ``launch_connecting_locality``): the console is the
       host if the host takes part; on a node with the driver ``bh_nodes`` it
       is the number the driver gives; with files it is the first node no
       other program uses. On a node without the driver it has to be set.
   * * ``device``
     * ``${HPX_PARCELPORT_BLACKHOLE_DEVICE:}``
     * On a node ``/dev/bh-nodes`` or ``/dev/mem``. If it is empty, the first
       one is used if it exists, otherwise the second one. On the host the
       card's device, ``/dev/tenstorrent/0`` if it is empty. Anything else is
       the prefix of files to use instead, see below.
   * * ``host_ordering``
     * ``0``
     * The ordering of the host's writes through the card's windows: 0 relaxed,
       1 strict, 2 posted. With relaxed ordering the fence before each counter
       keeps it after the data; strict ordering costs a factor of 30 in
       bandwidth.
   * * ``pcie_x``, ``pcie_y``
     * ``19``, ``24``
     * The PCIe tile through which the nodes write into the host's memory, in
       the chip's translated coordinates. (19, 24) reaches the active PCIe
       tile on production cards.
   * * ``checksum``
     * ``${HPX_PARCELPORT_BLACKHOLE_CHECKSUM:1}``
     * Whether to check the data that arrives. It has to be the same on all
       nodes. Turn it off for measurements only: the checksum is what notices
       a page that was damaged or didn't arrive completely.
   * * ``uniform_check``
     * ``1``
     * Whether the nodes compare their settings when they start.
   * * ``peer_timeout``
     * ``${HPX_PARCELPORT_BLACKHOLE_PEER_TIMEOUT:30}``
     * How many seconds the heartbeat of a peer that takes part may stand still
       before the others take it for dead: the messages that are being sent to
       it fail, the parcels still queued for it go through another parcelport
       (e.g. TCP) if there is one, and fail there if the peer has died, and a
       new run of it may join. 0 turns it off. Each peer's control thread
       counts its heartbeat up every millisecond, also while all its worker
       threads are busy, so it stands still only when the peer has died or is
       stopped (e.g. in a debugger: raise it there). A peer that HPX's failure
       detection has fenced is taken for dead after one second of silence
       already, unless this is 0.
       It also says how long a host that has ended waits for silent nodes
       (see `If the host ends`_).
   * * ``sendimm``
     * ``1``
     * Whether to send parcels without queueing them first.
   * * ``worker_progress``
     * ``1``
     * Whether the worker threads receive parcels as well.
   * * ``stop_timeout``
     * ``30``
     * How long to wait for the other nodes at the end, in seconds.

If the host ends
================

The nodes write into the memory of the host's process. The card's driver frees
that memory when the process ends, also when it crashes or is killed, while the
nodes don't know about it yet. So the host starts a second process,
``bh-host-keeper``, which holds the memory and does nothing while the host runs.
Once the host has ended, it tells the nodes, waits until each of them has
stopped writing, and ends. That usually takes a fraction of a second. A node
whose heartbeat stands still for ``peer_timeout`` (at least 2 seconds, and 30 if
it is 0) is taken for dead. One that runs, but whose worker threads are all busy
while it exchanges messages with the host, delays the end until one of them is
free. So does one that was sending the host a message of more than 512 KB, until
HPX gives up waiting for locality 0 (``hpx.agas.rpc_timeout``, 60 seconds). A new
host waits until the process has ended, but not much longer than
``peer_timeout``.

If that process is killed as well, the card's driver tells the nodes. The host
registers this with ``TENSTORRENT_IOCTL_SET_NOC_CLEANUP`` of tt-kmd 2.13.0, and
doesn't start if the driver doesn't have that. If only registering it for a node
fails later on, the host prints a warning and goes on: the driver won't tell
that node then. The nodes stop writing within about a millisecond after the
driver has told them, not only after ``peer_timeout``. The driver doesn't wait
for that: it frees the memory and switches off its address right after telling
them, so a write that is on its way at that moment may still arrive in the freed
memory.

The nodes' processes don't end by themselves when the host is gone. All of them
have to be ended before the application starts again, also those on nodes that
the new one doesn't use: they would still exchange messages with the new nodes,
which then can't end.

What this process can't protect from:

* It is killed itself: then only the card's driver tells the nodes, see above.
  It ignores all signals but ``SIGKILL`` (and ``SIGSTOP``, which only delays it
  until it is continued). ``pkill -9 -f``
  with the name of the application finds it too, as it has the same command
  line, and batch systems and containers may kill all processes of a job at
  once. If the host is the first process of a container, the kernel always kills
  the other ones with it. End the nodes first in these cases. The host doesn't
  notice if only this process is killed.
* A node was stopped (e.g. in a debugger) for longer than ``peer_timeout``, and
  goes on after its host has ended: it may still write for a moment, also whole
  messages.
* A node that starts just when the host dies, and isn't scheduled for more than
  200 milliseconds right before its first heartbeat.

The process is a copy of the host's, made when HPX starts, and HPX doesn't start
on the host if it can't be made. It keeps the memory that the application has
filled before that, even if the application frees or changes it afterwards.

Testing without a card
======================

If ``device`` is the prefix of files, the localities run on one machine and share
these files, one for each node (``<prefix>.0``, ``<prefix>.1``, ...). Everything
else is the same as on the card: the start, the messages and the end. The tests
of this module do this, so they need no card.

The test ``blackhole_remote_actions_host`` runs four nodes and the host this
way. Most tests of localities that come and go (``blackhole_come_and_go`` and
others) need HPX to be built with ``HPX_WITH_SUPERVISION`` or
``HPX_WITH_FORCE_DISCONNECT``, ``blackhole_abort_detection`` needs the former.

This doesn't test what only the card has: the windows into the memory of the
other nodes and of the host, and the order in which writes arrive there.
Tenstorrent's simulator ttsim can't help with that, as it has no CPU nodes. To
test it, run ``blackhole_remote_actions_test`` on the nodes, without the option
``--files``.
