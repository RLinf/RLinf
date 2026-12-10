HTTP Transport
==============

RLinf's HTTP transport moves nested Python dictionaries, PyTorch tensors, and NumPy arrays over a standard HTTP URL without ``pickle``. Clients connect to one ``http://host:port`` endpoint and automatically negotiate shared memory, zero-copy TCP streams, CUDA IPC, or CCL, while external clients still reach the exact same routes with plain JSON.

Server and Client Usage
-----------------------

Define binary-frame routes on the transport server (HTTPTransportServer) and call them from the client (HTTPTransportClient). Both sides use ``transport="auto"`` by default, so application code needs no transport configuration:

.. code-block:: python

   import asyncio
   import torch
   from rlinf.scheduler.transport import HTTPTransportClient, HTTPTransportServer


   async def main() -> None:
       server = HTTPTransportServer(host="127.0.0.1", port=0)

       async def echo(payload, request):
           del request
           return {"step": payload["step"], "obs": payload["obs"] + 1.0}

       server.add_frame_route("/echo", echo)

       async with server:
           async with HTTPTransportClient(server.url) as client:
               reply = await client.post_frame(
                   "/echo", {"step": 1, "obs": torch.zeros((256, 256))}
               )
               print(client.active_transport, reply["obs"].shape)


   asyncio.run(main())

The ``/echo`` route accepts both binary frames (``application/x-rlinf-frame``) and standard ``application/json``. Clients such as ``curl`` or ``urllib`` receive plain JSON with no extra setup.

Automatic Negotiation and GPU Channels
--------------------------------------

On the first ``post_frame`` call, the client probes ``GET /__rlinf_transport__`` once and selects the fastest reachable data plane for that peer:

1. **Same-host CPU** (``shm``): connects to the server's Unix domain socket and offloads large tensors to a bounded POSIX shared-memory pool, reclaiming slots on reply.
2. **Cross-host CPU** (``tcp-stream``): opens a persistent ``TCP_NODELAY`` binary stream that reads large payloads directly into reusable receive buffers with zero intermediate copies.
3. **L7-proxy fallback** (``ws-stream`` -> ``http-frame`` -> ``http-json``): when only the HTTP port is reachable, traffic stays on same-port binary WebSockets or ``RLF1`` HTTP binary frames (with optional LZ4/Zstd compression), and falls back to standard JSON for non-RLinf servers.

When a request or response carries a GPU tensor larger than ``direct_threshold_bytes`` (default 64 KB) between two separate processes on accelerators, ``transport="auto"`` opens a direct GPU channel for tensor data and keeps small control metadata on the binary stream:

- **Same physical GPU across processes** (matched by physical GPU UUID): selects CUDA ``ipc`` (exchanges IPC handles and acknowledges copies).
- **Different physical GPUs on the same host or across nodes**: selects ``ccl`` using a dedicated 2-rank NCCL/RCCL/HCCL/MCCL group outside PyTorch's default process group, falling back to ``ipc`` on the same host if CCL is unavailable.
- **CPU-only workloads**: never open a GPU channel and never initialize a CUDA context.

Measured 16 MB round-trip p50 latency (8 tensors, 2x NVIDIA A100-SXM4-80GB nodes) comparing standard HTTP baselines against ``transport="auto"``:

.. list-table::
   :header-rows: 1
   :widths: 24 18 18 24 16

   * - Scenario (16 MB)
     - HTTP JSON
     - HTTP Pickle+B64
     - RLinf Transport (``auto``)
     - Speedup vs Pickle
   * - Intra-node CPU
     - 2516.0 ms
     - 176.3 ms
     - 2.18 ms (``uds-shm``)
     - 80.9x
   * - Intra-node GPU (same GPU)
     - 2478.4 ms
     - 192.1 ms
     - 5.56 ms (``auto -> ipc``)
     - 34.5x
   * - Intra-node GPU (cross GPU)
     - 2478.4 ms
     - 192.1 ms
     - 1.38 ms (``auto -> ccl``)
     - 139.7x
   * - Cross-node CPU (``eth0``)
     - -
     - 178.4 ms
     - 4.42 ms (``tcp-stream``)
     - 40.3x
   * - Cross-node GPU (eth0 / net1)
     - 2473.8 ms
     - 182.0 ms
     - 8.27 ms (``tcp-stream``) / 3.10 ms (``ccl``)
     - 22.0x / 58.7x

Shared Scheduler Data Plane
---------------------------

RLinf's scheduler builds its channels and collectives on the same transport layer. For CPU tensors, CPUTensorGroup replaces PyTorch Gloo with shared memory on one host and zero-copy TCP across hosts (1.39x faster than Gloo at 16 MB intra-node and 1.56x faster at 1 KB cross-node). Collective metadata and CUDA IPC tensors share the same zero-pickle codec.

Custom Wire Types and Direct Backends
-------------------------------------

The binary codec refuses unknown Python types instead of falling back to ``pickle``. To pass custom dataclasses over HTTP transport or collectives, register them explicitly on BinaryFrameCodec before sending.

To plug in a custom RDMA or vendor accelerator direct channel, subclass DirectTensorBackend (implementing host probing and channel creation) and register it with ``@DirectTensorBackend.register("my_backend")``.

Where to Go Next
----------------

- Use HTTP transport through pre-warmed environment serving in :doc:`../guides/env_runtime`.
- See how worker queues and collectives build on the scheduler in :doc:`channel` and :doc:`collective`.
