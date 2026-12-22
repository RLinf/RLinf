HTTP Transport
==============

Training and inference jobs often need to talk across processes, containers, or machines—for example, a simulator in its own virtual environment, a policy or reward service on another node, or an external evaluation script. Standard HTTP is easy to wire up, inspect with ``curl``, and route through normal proxies, yet sending megabytes of images or tensors as JSON or base64-encoded pickle adds hundreds of milliseconds to every step.

RLinf keeps standard HTTP on the outside and speeds up transfers underneath. A service defines ordinary HTTP routes behind one ``http://host:port`` URL. External tools send regular JSON to those routes, while an RLinf client probes the server once on its first request and switches to the fastest transport the two sides share—shared memory, direct TCP, CUDA IPC, or CCL—without changing application code.

Why Use It
----------

- **One standard HTTP URL**: define familiar ``GET``, ``POST``, ``DELETE``, and WebSocket routes behind one address. Health checks, load balancers, ``curl``, and third-party clients talk plain JSON to the exact same routes.
- **Automatic speed for tensors**: pass Python dicts, NumPy arrays, or PyTorch tensors directly without managing sockets, shared memory, or NCCL groups by hand. Move the service to another GPU, container, or machine and only the URL changes.
- **Zero-pickle tensors, no type registration**: tensors, NumPy arrays, and standard Python containers travel as raw bytes over shared memory, GPU links, or binary frames without pickle. Custom dataclasses, ``msgspec.Struct`` values, and arbitrary Python objects also work automatically without registering types, while any tensors inside the same payload still take the fast path.

With the default ``transport="auto"``, the client picks the transport that fits where the two processes run:

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Setup
     - Transport Used
     - How Data Moves
   * - Same host, same GPU
     - ``connection`` (CUDA IPC)
     - GPU tensors share device memory directly via CUDA IPC; CPU fields travel over Unix sockets and shared memory.
   * - Different GPUs or nodes
     - ``connection`` (CCL)
     - GPU tensors transfer directly over NCCL, RCCL, HCCL, MCCL, KCCL, or BCCL.
   * - Same host, CPU tensors
     - ``connection`` (UDS + SHM)
     - Small messages go over Unix sockets; large tensors go through shared memory to avoid extra copies.
   * - Cross host, CPU tensors
     - ``connection`` (direct TCP)
     - Persistent TCP connections send raw tensor bytes directly without HTTP text encoding.
   * - No PyTorch or HTTP proxy
     - ``ws-stream`` or ``http-frame``
     - Traffic stays on the HTTP port using binary frames with optional LZ4 or Zstd compression.
   * - External MessagePack HTTP service
     - ``http-msgpack`` (explicit)
     - Standard ``application/msgpack`` requests and responses (auto-decoded on any HTTP response with a MessagePack content type).
   * - External HTTP server or ``curl``
     - ``http-json``
     - Plain ``application/json`` with no RLinf client required.

Server and Client Usage
-----------------------

The example below adds one route to ``HTTPServer`` and calls it with ``HTTPClient``. Application code passes a dict containing a PyTorch tensor and lets the client pick the fastest transport:

.. code-block:: python

   import asyncio
   import torch
   from rlinf.scheduler import HTTPClient, HTTPServer


   async def main() -> None:
       server = HTTPServer()

       @server.post("/echo")
       def echo(data):
           return {"step": data["step"], "obs": data["obs"] + 1.0}

       async with server:
           async with HTTPClient(server.url) as client:
               reply = await client.post(
                   "/echo", {"step": 1, "obs": torch.zeros((256, 256))}
               )
               print(client.transport, reply["obs"].shape)


   asyncio.run(main())

``get``, ``post``, ``delete``, and ``websocket`` work as decorators or regular methods, with sync or async handlers. Synchronous code can call ``client.sync()`` to use the same request methods.

External tools can send standard JSON directly to ``/echo`` and get JSON back. Inside a Ray cluster, a worker can publish a service with ``self.create_http_server(name, register=True)`` so other workers connect by name with ``self.connect_http_server(name)``, and the server cleans up automatically when the worker exits.

How Transport Selection Works
-----------------------------

On its first request in ``transport="auto"`` mode, the client sends a small discovery request to check whether both sides share a host, have GPUs, and can connect directly.

When both sides have PyTorch and can connect directly, the client opens a dedicated peer-to-peer connection built on the same transport layer RLinf workers use. If a single request mixes CPU data and GPU tensors, CPU tensors and NumPy arrays go over shared memory or TCP while GPU tensors go over CUDA IPC on the same GPU (falling back to shared memory on hardware without IPC) or CCL across GPUs and machines. CPU-only requests never initialize CUDA.

If either side runs without PyTorch, or traffic goes through a proxy that exposes only the HTTP port, the client stays on the HTTP port and uses binary WebSockets (``ws-stream``) or binary HTTP frames (``http-frame``, with optional LZ4 or Zstd compression). Against a non-RLinf server, auto mode falls back to standard JSON, explicit ``http-msgpack`` mode sends and receives standard MessagePack, and any HTTP mode decodes MessagePack responses automatically. If a client crashes, the server cleans up that client's sockets, shared memory, and CCL group without affecting other clients.

Performance
-----------

Skipping JSON, base64, and pickle for tensors cuts request latency by one to two orders of magnitude on the same HTTP route. On two NVIDIA A100-SXM4-80GB nodes sending 16 MB payloads (8 tensors per round trip), ``transport="auto"`` is 24x to 211x faster than pickle over HTTP and 300x to 3000x faster than HTTP JSON. The shared CPU transport is also faster than PyTorch Gloo (1.39x at 16 MB on one node and 1.56x at 1 KB across nodes).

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

Where to Go Next
----------------

- See how worker queues and peer connections work in :doc:`channel` and :doc:`collective`.
- See how environment servers and pure-Python sandboxes layer on this transport in :doc:`env_server`.
- See worker HTTP helper methods in :doc:`../reference/api/worker`.
