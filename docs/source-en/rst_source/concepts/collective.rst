Connection and P2P Communication
================================

This component provides point-to-point (P2P) and broadcast data transfer between workers with **strict ordering** and **async handles**, backed by RLinf's unified transport layer.
It consists of two public-facing layers:

- **ClusterRendezvous**: per-worker rendezvous helper that exchanges peer metadata through the cluster connection manager and builds a symmetric connection specification for participating workers.
- **Connection**: a symmetric multi-rank communication endpoint that implements ordered P2P ``send``/``recv``, direct pre-allocated tensor transfer, and ``broadcast`` across CPU and accelerator planes.


Connection Creation & Caching
----------------------------------------

Each worker caches connections by peer set and connection name.
When workers first exchange data or broadcast, the master peer registers the participants with the cluster connection manager to build a symmetric specification (sorted peers, master address/port, and monotonic epoch). Each peer then resolves its rank and reuses the cached connection on subsequent calls.


.. _collectivegroup_p2p:

P2P Communication
-------------------------------------

A ``Connection`` manages point-to-point and broadcast communication between participating peers.
It determines the local rank from the negotiated specification and **lazily initializes** its underlying transport planes on first use:

- **CPU plane**: handles metadata headers, control frames, and CPU tensors over POSIX shared memory and Unix domain sockets when peers share a host, or persistent TCP streams across nodes.
- **Accelerator plane**: lazily created only when an accelerator tensor is transferred. Peers on the same device exchange handles via native device IPC (or shared host memory when IPC is unavailable); peers across devices or nodes use multi-channel stateless CCL collectives (NCCL / RCCL / MCCL / KCCL / BCCL).

Each direction maintains a work queue backed by a dedicated accelerator stream when an accelerator is present, preserving operation ordering and preventing message interleaving.

With a ``Connection`` established, the main APIs are:

- **Send**: ``send(obj, async_op=False)`` sends a tensor or arbitrarily nested container (dicts, lists, tuples, sets, dataclasses, NumPy arrays, mixed CPU and accelerator tensors, and picklable leaf objects) to the peer.
  Bare tensors take a fast single-tensor path; nested containers are split in one pass so CPU tensors travel over the CPU plane and accelerator tensors travel over the accelerator plane.

- **Recv**: ``recv(async_op=False)`` receives an object from the peer, reads the wire header over the CPU plane, receives any CPU and accelerator tensors on their respective planes, and reassembles the original structure.

- **Direct Tensor Send/Recv**: direct pre-allocated tensor send/receive avoids the extra metadata round-trip when transferring one tensor into a receiver-owned buffer.

.. note::
   All tensors must be contiguous; non-contiguity raises a helpful error. CPU
   and accelerator tensors may coexist inside arbitrarily nested containers and
   are routed automatically onto their respective transport planes.

.. warning::
   Direct tensor sends and receives **must** be paired with each other. Do not mix them with generic ``send``/``recv`` for the same message.


Ascend NPU Native Communication
--------------------------------

On Ascend NPUs an eligible group automatically sends accelerator tensors over
HCCL when the installed torch-npu build supports it, instead of staging them
through host memory and the CPU plane. No configuration is required to enable
HCCL. To force host staging for every NPU group in a job, set:

.. code-block:: yaml

   cluster:
     collective:
       disable_npu_ccl: true

A group is eligible when every participant reports the same NPU model and no two
ranks share one physical NPU. CPU tensors, mixed-model groups, and groups with
missing device identity always use host staging. Same-device pairs move tensors
through host shared memory because an NPU has no cross-process device IPC
equivalent to CUDA IPC.

RLinf probes HCCL availability once per process. If the build does not provide
HCCL, eligible groups log one warning per accelerator type and use host staging.
Qualified groups create their HCCL communicators while the transport
initializes. If creation fails on any rank, all ranks agree through the
rendezvous store, tear down the HCCL communicators already created, and fall
back to host staging together, so ranks in one group never use different
backends. Runtime fallback logs one warning per affected group; expected static
fallback and explicit disabling log at debug level. The setting is job-wide, so
every Worker must see the same value.


Tensor Compression
---------------------------------

Enable lossless CPU tensor compression when network transfer time outweighs the
extra CPU work. Compression is optional and job-wide: the driver validates one
configuration and propagates it to every Worker.

Scope
~~~~~

Compression applies to CPU tensors (and contiguous NumPy arrays) carried by
``Worker.send``/``Worker.recv``: bare tensors as well as CPU tensors extracted
from arbitrarily nested lists, tuples, dicts, sets, or dataclasses (even when
mixed with accelerator tensors or picklable leaves). A Channel communicating
through Worker send/recv inherits the same behavior.

Non-tensor picklable leaves, accelerator tensors, ``broadcast``, and direct
pre-allocated tensor transfers are not compressed. These boundaries are
deliberate:

- Non-tensor control payloads and metadata are usually small, so an extra codec
  pass, buffer lease, and compression header would cost more than the bytes saved.
- Accelerator tensors use high-throughput device communication such as CCL
  collectives or same-device IPC. Compressing them on CPU would add device
  synchronization and host copies, slowing down the pipeline.
- Direct pre-allocated tensor send/recv omits metadata exchange because the
  receiver already owns the destination buffer; variable-length compression
  headers would break that fast path.
- ``broadcast`` uses multi-receiver topology-aware transfer paths and keeps
  payloads raw so broadcast scheduling and buffer lifetimes remain uniform.

Tensor-list elements also remain separate wire payloads; this feature reduces
their byte counts but does not coalesce them.

Choose a Codec
~~~~~~~~~~~~~~

Both codecs are lossless, operate on the raw bytes of a contiguous CPU tensor,
and restore the original dtype and shape byte-for-byte. They write directly
between tensors and preallocated ``torch.uint8`` buffers without creating an
intermediate Python ``bytes`` object.

.. list-table:: Codec trade-offs
   :header-rows: 1
   :widths: 14 30 24 32

   * - Codec
     - Characteristics
     - Codec parameters
     - Choose it when
   * - ``lz4``
     - Prioritizes compression and decompression speed with relatively low CPU
       cost, usually at a lower compression ratio than Zstd.
     - ``acceleration`` controls LZ4 fast compression. Higher values favor speed
       and may reduce the compression ratio.
     - CPU time matters or the link is only moderately bandwidth-bound. Start
       here.
   * - ``zstd``
     - Usually reduces wire bytes more than LZ4, with higher compression and
       decompression cost.
     - ``level`` controls the compression ratio/CPU trade-off;
       ``max_inflight`` bounds concurrent reusable contexts.
     - The network is slow enough that reducing bytes dominates codec time.

Measure with representative payloads before choosing. Already compressed or
high-entropy tensors may not shrink, while dense tensors containing many zeros
or repeated values can benefit substantially. LZ4 also has a per-tensor input
limit; unsupported tensor sizes automatically follow the raw path.

Configure Compression
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: yaml

   cluster:
     collective:
       tensor_buffer_pool:
         max_bytes: 2147483648
       tensor_compression:
         enabled: true
         codec: lz4
         min_bytes: 16384
         excluded_dtypes: [float32]
         acceleration: 1

For Zstd, select it with ``codec`` and pass only Zstd parameters:

.. code-block:: yaml

   cluster:
     collective:
       tensor_compression:
         enabled: true
         codec: zstd
         min_bytes: 16384
         excluded_dtypes: [float32]
         level: 1
         max_inflight: 4

Omit ``tensor_compression`` or set ``enabled: false`` to use the original wire
path. The compression options and defaults are:

.. list-table:: Compression options
   :header-rows: 1
   :widths: 20 16 64

   * - Option
     - Default
     - Meaning
   * - ``enabled``
     - ``true``
     - Enables compression when the ``tensor_compression`` block is present.
   * - ``codec``
     - required
     - Selects the codec config that owns the rest of the block: ``lz4`` or
       ``zstd``.
   * - ``min_bytes``
     - ``16384``
     - Skips tensors smaller than this raw byte count.
   * - ``excluded_dtypes``
     - ``[float32]``
     - Skips codec attempts for tensors whose dtype is listed. Set it to ``[]``
       to make every dtype eligible.
   * - codec parameters
     - codec-specific
     - Declared by the selected codec and given in the same block. LZ4 accepts
       ``acceleration`` (default ``1``). Zstd accepts ``level`` (default ``1``)
       and ``max_inflight`` (default ``4``).

``codec`` selects a codec configuration class, and only that class's parameters
are accepted alongside it. The contract is exact:

.. list-table:: Codec parameters
   :header-rows: 1
   :widths: 16 20 14 50

   * - Codec
     - Parameter
     - Default
     - Validation and behavior
   * - ``lz4``
     - ``acceleration``
     - ``1``
     - Must be at least ``1``. Higher values ask LZ4 to spend less time finding
       matches, usually trading compression ratio for speed. LZ4 is stateless,
       so the Worker shares one codec without an acquisition limit.
   * - ``zstd``
     - ``level``
     - ``1``
     - Must be at least ``1``. Higher levels generally spend more CPU time to
       seek a better compression ratio.
   * - ``zstd``
     - ``max_inflight``
     - ``4``
     - Must be at least ``1``. It bounds the reusable Zstd codecs shared by
       compression and decompression within each Worker. A sender falls back to
       raw transfer rather than waiting for a busy codec; a receiver waits for a
       codec after an already-compressed payload arrives.

A codec only accepts its own parameters: LZ4 rejects ``max_inflight`` while
Zstd rejects ``acceleration``, and both are reported like any other unknown
``cluster`` key. The driver validates the block once as part of the cluster
configuration, which then reaches every Worker; wire metadata therefore only
has to identify the codec, since each receiver already holds the same job-wide
parameters.

``tensor_buffer_pool`` is independent of ``tensor_compression``. Its
``max_bytes`` option limits the combined active and cached CPU buffer capacity
per Worker and defaults to 2 GiB. Configuring compression without this block
automatically supplies the default pool.

Runtime and Fallback
~~~~~~~~~~~~~~~~~~~~

Each Worker probes the configured system codec library while loading its
job-wide configuration, so a missing dependency fails during Worker startup.
Native codec contexts and buffers remain lazy: each Worker creates an empty
``TensorBufferPool`` while loading its configuration, then creates one
``TensorCodecProvider`` when an eligible tensor first needs compression. Both
resources are shared across all of the Worker's ``Connection`` instances.
LZ4 shares one stateless codec without a lock or slot limit. Zstd leases an
exclusive codec from one bounded LIFO queue shared by compression and
decompression. A send uses them as follows:

1. It obtains the provider's codec. LZ4 access cannot be saturated. Zstd does
   not wait for a busy codec queue; a saturated queue keeps the transfer raw.
2. It visits CPU tensors in their original order, filters them by ``min_bytes``
   and ``excluded_dtypes``, and tries to lease a buffer for each eligible tensor.
   A tensor stays raw when its codec bound is unsupported or no buffer fits
   within the budget.
3. It keeps the compressed result only when it is smaller than the original.
   Otherwise, the tensor stays raw and that buffer is discarded rather than
   cached.
4. It sends per-tensor compression sizes in the existing metadata. The receiver
   restores compressed tensors directly into their preallocated destinations.
5. It releases the codec immediately after compression. Compressed payload
   buffers remain leased until their synchronous payload sends finish, then
   return to the Worker buffer pool. The receiver acquires a decoder only after
   the compressed wire payload has arrived and releases it after decompression.

When ``cluster.net_emulation`` is also enabled, bandwidth is charged against the
actual compressed CPU tensor bytes while preserving the original payload's
metadata estimate. Raw and ineligible tensors keep their original accounting.

The buffer pool indexes idle buffers by capacity and finds the smallest cached
size that fits. It reuses that buffer when its capacity is at most twice the
requested size, or when allocating an exact-size buffer would exceed the budget;
otherwise it allocates an exact-size buffer. It maintains separate lists for
repeated sizes and tracks active plus cached capacity against ``max_bytes``. When
a new allocation needs room, it evicts buffers starting with the largest idle
size bucket. Buffer acquisition never waits; an unavailable buffer therefore
preserves baseline behavior for that tensor.

The common dependency installation installs the LZ4 and Zstandard system
libraries required by these codecs. Ensure the same RLinf version and its
compression dependencies are available on all worker nodes.


Asynchronous API 
---------------------------------

All P2P APIs support asynchronous operation and return awaitable **work handles** when ``async_op=True``. Internally, we expose a small hierarchy:

- ``AsyncWork``: abstract base with ``wait()``, ``async_wait()``, ``then(func, *args, **kwargs)``, ``done()``, and chaining helpers (``get_next_work()``, ``get_last_work()``).
- ``AsyncFuncWork``: executes a Python callback when its predecessor completes, records a CUDA event, and can be chained via ``then``. If the callback returns another ``AsyncWork``, completion is deferred until the **last** work in that chain finishes.
- **Collective work handle**: wraps a ``torch.distributed`` or CPU-plane socket work handle into our awaitable interface, with single-step ``then`` chaining.
- **Channel work handle**: wraps an ordered channel RPC future as an awaitable.

Key properties:

* **Waiting:** ``wait()`` is blocking ; ``async_wait()`` is ``asyncio``-friendly. Both ensure the recorded CUDA event has completed before returning.
* **Chaining:** ``then`` schedules a follow-up callback.
* **Completion:** ``done()`` is a non-blocking query to check whether the underlying work finished.

Minimal examples:

.. code-block:: python

   # Async object send/recv with await
   send_work = conn.send(obj, async_op=True)       # AsyncWork
   await send_work.async_wait()                    # non-blocking await

   recv_work = conn.recv(async_op=True)            # AsyncWork
   obj = recv_work.wait()                          # blocking wait; returns received object

.. code-block:: python

   # Chaining a post-processing step
   def postprocess(buf):
       # e.g., move to CPU, cast, or notify another subsystem
       return None

   w = conn.recv_tensor(tensor, async_op=True)     # receiver-side preallocated tensor
   w2 = w.then(postprocess)                        # AsyncFuncWork
   w2.wait()                                       # ensure postprocess finished

Where to Go Next
----------------

- Expose or connect to HTTP services built on the same connection layer in :doc:`http_transport`.
- Use producer-consumer queues on top of worker connections in :doc:`channel`.
- Review ``Worker`` communication methods in :doc:`worker`.
