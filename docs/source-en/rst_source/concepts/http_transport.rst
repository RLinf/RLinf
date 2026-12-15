HTTP Transport
==============

Distributed RL and embodied AI runs often connect components across process, container, or machine boundaries—an environment simulator in its own Python environment, a reward or policy service on another node, or an external evaluation tool. Plain HTTP makes these services easy to wire up, inspect, and route through standard infrastructure, yet sending megabytes of images or tensors as JSON or base64-encoded pickle burns hundreds of milliseconds on every step.

RLinf resolves this tradeoff by separating the **HTTP control plane** from an **automatically optimized data plane**. Every service exposes ordinary HTTP routes behind a single ``http://host:port`` URL. External tools such as ``curl`` or third-party clients talk standard JSON to those routes, while RLinf clients use that same URL to perform a one-time topology handshake and upgrade data transfers to the fastest path the two peers share—shared memory, TCP streams, CUDA IPC, or CCL—with no changes to application code.

HTTP Control Plane and Auto-Upgraded Data Plane
-----------------------------------------------

Separating control from data keeps the developer interface uniform while matching hardware speed underneath:

- **One universal entry point**: services register standard ``GET``, ``POST``, ``DELETE``, and WebSocket routes behind one HTTP URL. Health checks, service discovery, and external non-RLinf callers hit the exact same endpoints using plain JSON.
- **Topology-aware speed without manual plumbing**: application code passes regular Python dictionaries, NumPy arrays, or PyTorch tensors. Moving a service from the same GPU to another GPU, another process, a container, or a remote host changes only the URL; the client detects the topology and picks the fastest transport automatically.
- **Isolated environments without pickle**: simulator virtual environments, lightweight services without PyTorch or Ray, and GPU training workers all exchange structured data over the same routes without pickle compatibility hazards or cross-environment dependency conflicts.

The table below shows how the client maps deployment topology to the active data path when ``transport="auto"`` (the default):

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Peer Topology
     - Active Data Path
     - How Payloads Move
   * - Same host, same GPU
     - ``connection`` (CUDA IPC)
     - GPU tensors pass by zero-copy CUDA IPC handle; CPU fields stay on Unix sockets and shared memory.
   * - Different GPUs or nodes
     - ``connection`` (CCL)
     - GPU tensors stream over a standalone 2-rank CCL group (NCCL, RCCL, MCCL, KCCL, or BCCL).
   * - Same host, CPU tensors
     - ``connection`` (UDS + SHM)
     - Small payloads travel inline over Unix domain sockets; large tensors offload to POSIX shared memory.
   * - Cross host, CPU tensors
     - ``connection`` (TCP stream)
     - Persistent ``TCP_NODELAY`` gather-write streams transfer raw tensor buffers directly.
   * - Torch-less peer or L7 proxy
     - ``ws-stream`` or ``http-frame``
     - Traffic stays on the HTTP port using zero-pickle binary frames with optional LZ4 or Zstd compression.
   * - External HTTP server or ``curl``
     - ``http-json``
     - Standard ``application/json`` with no RLinf-specific client required.

Server and Client Usage
-----------------------

The example below registers one route on ``HTTPServer`` and calls it from ``HTTPClient``. Application code passes a dictionary containing a PyTorch tensor and leaves transport selection to the client:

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

``get``, ``post``, ``delete``, and ``websocket`` accept both decorator syntax and direct calls, with either sync or async handlers. Synchronous callers can use ``client.sync()`` with the same request methods.

External tools can send standard JSON directly to ``/echo`` and receive JSON back without changing the server. Inside a Ray cluster, a worker can create and publish an endpoint with ``self.create_http_server(name, register=True)`` so peer workers connect by logical name via ``self.connect_http_server(name)``, with automatic cleanup on worker exit.

To exchange custom dataclasses without ``pickle``, register the type on both sides with ``server.register_type(MyClass)`` and ``client.register_type(MyClass)``.

Automatic Negotiation and Dual-Plane Routing
--------------------------------------------

When a client sends its first request in ``transport="auto"`` mode, it performs one HTTP handshake to exchange host identity, IPC namespace, and accelerator metadata with the server. That single exchange decides how all subsequent calls move data.

When both peers run PyTorch and can connect directly, they establish a dedicated 2-rank connection backed by the same dual-plane transport used between RLinf cluster workers. Each nested dictionary, list, or dataclass splits in a single pass: CPU tensors and NumPy arrays flow over the CPU plane (Unix sockets plus POSIX shared memory on the same host, or persistent TCP streams across hosts), while GPU tensors route by physical GPU UUID over CUDA IPC on the same GPU or a standalone CCL group across GPUs and nodes. Workloads that carry only CPU data never initialize CUDA or the accelerator plane.

If either side runs in a lightweight environment without PyTorch, or if an L7 proxy exposes only the HTTP port, negotiation transparently falls back to a persistent binary WebSocket (``ws-stream``) or binary HTTP frames (``http-frame``), and finally to plain JSON against non-RLinf servers. If a client crashes abruptly, the resident server closes that client's sockets, shared memory, and CCL communicator locally so other clients stay unaffected.

Performance
-----------

Because the data plane bypasses JSON serialization, base64 encoding, and pickle, the same HTTP route runs tens to hundreds of times faster than conventional HTTP RPCs. On two NVIDIA A100-SXM4-80GB nodes exchanging 16 MB payloads (8 tensors per round trip), ``transport="auto"`` cuts latency by 24x to 211x compared to pickle-over-HTTP and 300x to 3000x compared to HTTP JSON. The shared CPU plane also outperforms PyTorch Gloo (1.39x faster at 16 MB intra-node and 1.56x faster at 1 KB cross-node).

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

- See how worker queues and peer connections build on the shared scheduler data plane in :doc:`channel` and :doc:`collective`.
- See worker HTTP lifecycle methods in :doc:`../reference/api/worker`.
