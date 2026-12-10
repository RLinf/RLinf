HTTP Transport
==============

RLinf's HTTP transport moves nested Python dictionaries, PyTorch tensors, and NumPy arrays over a standard HTTP URL without ``pickle``. Clients connect to one ``http://host:port`` endpoint and automatically upgrade to a 2-rank scheduler connection over shared memory, zero-copy TCP streams, CUDA IPC, or CCL, while external clients still reach the exact same routes with plain JSON.

Server and Client Usage
-----------------------

Import the HTTP server and client directly from ``rlinf.scheduler``. Both sides use ``transport="auto"`` by default, so application code needs no transport configuration:

.. code-block:: python

   import asyncio
   import torch
   from rlinf.scheduler import HTTPClient, HTTPServer


   async def main() -> None:
       server = HTTPServer(host="127.0.0.1", port=0)

       async def echo(payload):
           return {"step": payload["step"], "obs": payload["obs"] + 1.0}

       server.add_frame_route("/echo", echo)

       async with server:
           async with HTTPClient(server.url) as client:
               reply = await client.post_frame(
                   "/echo", {"step": 1, "obs": torch.zeros((256, 256))}
               )
               print(client.negotiated_transport, reply["obs"].shape)


   asyncio.run(main())

Inside a scheduler worker, use the built-in lifecycle methods ``self.create_http_server(name, register=False)`` and ``self.connect_http_server(url_or_name)`` (along with the matching close methods). Setting ``register=True`` publishes the URL in ``ConnectionManager`` so peer workers can connect by name.

The ``/echo`` route accepts RLinf connections, binary WebSockets, ``RLF1`` HTTP frames, and standard ``application/json``. Clients such as ``curl`` or ``urllib`` receive plain JSON with no extra setup.

Connection Handshake and Dual-Plane Routing
-------------------------------------------

On the first ``post_frame`` call, ``transport="auto"`` performs one HTTP handshake to exchange peer topology and establish a 2-rank connection backed by the shared scheduler transport:

1. **CPU plane**: same-host peers sharing IPC and network namespaces connect over a Unix domain socket and offload large tensors (≥ 256 KB, up to 32 MB per slot by default) to POSIX shared memory while keeping small messages inline; cross-host peers use persistent ``TCP_NODELAY`` zero-copy streams.
2. **Accelerator plane** (initialized lazily on first GPU tensor): when a payload carries GPU tensors (≥ 64 KB by default on RPCs), each tensor routes by physical GPU UUID. Same-GPU cross-process pairs use zero-pickle CUDA IPC; cross-GPU and cross-node pairs use a standalone 2-rank CCL group (NCCL, RCCL, MCCL, KCCL, or BCCL) outside PyTorch's default process group. Pure-CPU workloads never initialize the accelerator plane or CUDA.
3. **Mixed CPU and GPU payloads**: a single nested dictionary, list, or dataclass containing both CPU and GPU tensors splits in one pass so CPU tensors stay on the CPU plane and GPU tensors transfer directly over the accelerator plane with no redundant host copies.
4. **Proxy and external fallback** (``ws-stream`` -> ``http-frame`` -> ``http-json``): when only the HTTP port is reachable through an L7 proxy, traffic stays on same-port binary WebSockets or ``RLF1`` HTTP frames (with optional LZ4 or Zstd compression), and falls back to plain JSON for external non-RLinf servers.

Measured 16 MB round-trip p50 latency (8 tensors, 2x NVIDIA A100-SXM4-80GB nodes; ``client.negotiated_transport`` reports ``"connection"`` with the active data plane noted in parentheses):

.. list-table::
   :header-rows: 1
   :widths: 24 18 18 24 16

   * - Scenario (16 MB)
     - HTTP JSON
     - HTTP Pickle+B64
     - RLinf Connection (``auto``)
     - Speedup vs Pickle
   * - Intra-node CPU
     - 2528.3 ms
     - 173.1 ms
     - 3.01 ms (UDS + SHM)
     - 57.6x
   * - Intra-node GPU (same GPU)
     - 2538.0 ms
     - 173.9 ms
     - 3.04 ms (CUDA IPC; 0.84 ms / 19.1 GB/s for 1 tensor)
     - 57.2x
   * - Intra-node GPU (cross GPU)
     - 2538.0 ms
     - 173.9 ms
     - 0.82 ms (NCCL; 0.47 ms / 34.4 GB/s for 1 tensor)
     - 211.3x
   * - Cross-node CPU (net1)
     - 2608.3 ms
     - 191.0 ms
     - 7.84 ms (TCP stream)
     - 24.4x
   * - Cross-node GPU (net1)
     - 2496.4 ms
     - 175.2 ms
     - 3.55 ms (cross-node NCCL)
     - 49.4x

Shared Scheduler Data Plane
---------------------------

Cluster worker point-to-point communication, channels, and HTTP endpoints all share the same connection and dual-plane transport implementation. On the CPU plane, the zero-Gloo socket and shared-memory group replaces PyTorch Gloo (1.39x faster at 16 MB intra-node and 1.56x faster at 1 KB cross-node). Dead-peer teardown closes the CPU plane locally and aborts CCL communicators locally so a crashed client never stalls a resident server.

Custom Wire Types
-----------------

To send custom dataclasses with zero pickle over HTTP or worker connections, call ``BinaryFrameCodec.register_wire_dataclass(...)`` before sending (or ``codec.register_dataclass(...)`` on a dedicated codec instance).

Where to Go Next
----------------

- Use HTTP transport through pre-warmed environment serving in :doc:`../guides/env_runtime`.
- See how worker queues and peer connections build on the scheduler in :doc:`channel` and :doc:`collective`.
