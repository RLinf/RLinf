Environment Server and Sandboxes
================================

RLinf decouples environment execution from training through two layers: a client-server runtime built on :doc:`http_transport` and a pluggable sandbox layer. Together, they keep conflicting simulator dependencies out of the training environment, avoid rebuilding slow-starting simulators on every run, and isolate untrusted agent tasks. This page explains how environments are served and transported, how multiple instances share a GPU or span a cluster, what isolation levels the built-in sandboxes provide, and how leases coordinate rollouts with training updates.

Client-Server Runtime
---------------------

Every environment in RLinf—a batched GPU simulator, a single-instance Python task, or an isolated coding workspace—runs behind an HTTP environment server and is driven by a client (async or blocking).

The server builds directly on :doc:`http_transport`. When both client and server have PyTorch installed, the first call upgrades automatically to a direct transfer channel: shared memory for local CPU tensors, CUDA IPC on the same GPU, CCL across GPUs or nodes, and TCP streams for remote CPU payloads. When either side runs in a lightweight Python environment without PyTorch or Ray, the client falls back to binary WebSocket frames without pickle, while standard HTTP tools and OpenEnv clients continue speaking plain JSON to the same URL.

Standalone scripts can pass a Python environment class directly to start a local server, or launch an installed environment from an isolated installation directory. If the target environment uses a different Python interpreter, the server starts that interpreter directly and hands clients its address so the caller process never proxies traffic.

Multi-Instance Hosting and Method Forwarding
--------------------------------------------

Embodied pipelines often run several simulator stages on one GPU (``pipeline_stage_num > 1``) or distribute environment shards across nodes. Spawning a separate process per stage duplicates CUDA contexts and GPU memory.

A single server process therefore hosts multiple environment instances sharing one CUDA context (for example ``num_envs=[32, 32]`` for two 32-env pipeline stages, totaling 64 parallel environments), keeping video recording, action delay, and data collection beside the simulator. Across multiple nodes, a cluster server launches one shard per node behind a single head URL. Clients read the global environment map from the head once and address each hosted instance via ``client[i]``, exchanging tensors directly with the shard owning that instance so the head node never sits on the data path.

At startup, the server exposes all public methods of the hosted environment to clients. Callers invoke domain controls—such as changing reset states or updating sampling weights—as regular methods on the client, while the server rejects private methods starting with ``_``. Clients cache read-only metadata such as environment count and device on connect, so reading those attributes triggers no network call.

Sandbox Isolation Levels
------------------------

Agent tasks and isolated simulators run inside pluggable sandboxes. Before launching any environment instance, RLinf checks host prerequisites and fails fast if a required binary, namespace permission, or container runtime is missing.

.. list-table::
   :header-rows: 1
   :widths: 16 12 30 42

   * - Type
     - Level
     - Typical Workload
     - Isolation Mechanism
   * - ``venv``
     - L0
     - Embodied simulators, trusted Python envs
     - Isolated virtual environment and working directory
   * - ``process``
     - L0
     - Multi-process simulators; full GPU memory release
     - Subprocess worker group that saves state and restarts workers to free GPU memory
   * - ``nono``
     - L1
     - Code execution and shell tasks
     - OS capability sandbox (Linux Landlock, macOS Seatbelt)
   * - ``bwrap``
     - L1
     - Untrusted scripts and file tasks
     - Linux user, mount, and network namespaces via ``bubblewrap``
   * - ``container``
     - L2
     - SWE-bench and custom OCI images
     - Native ``docker`` or ``podman`` execution with bind-mounted workspace I/O

The container backend invokes ``docker`` or ``podman`` directly for command execution and pause/resume, while file transfers operate on the host-mounted workspace directory and reject paths outside the workspace root.

Leases and Training Lifecycle
-----------------------------

Each connected client holds a lease on its assigned environment instances. Allocation is atomic: if a request is rejected or the initial reset fails, every reserved instance is released before returning an error.

Clients send lightweight background heartbeats while active and release their lease immediately on close so resident servers stay ready for the next run. If a client crashes, the server reaps the lease once its timeout expires; for physical robot environments, the server puts the robot into a safe holding state before releasing the instance.

Four lifecycle operations coordinate environments with alternating rollout and parameter-update phases:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Operation
     - Effect
   * - Pause and resume
     - Offload GPU simulator state or pause containers during actor updates, then restore before the next rollout.
   * - Pre-warming
     - Start standby sandboxes ahead of the next rollout batch to hide startup latency.
   * - Branching
     - Clone environment state or copy-on-write fork the workspace into ``n`` independent handles for grouped rollouts.
   * - Group cancellation
     - Release every active lease belonging to one rollout group without interrupting other groups.

Where to Go Next
----------------

- Read :doc:`http_transport` for the underlying HTTP transport and automatic SHM/IPC/CCL upgrades.
- Follow :doc:`../guides/env_server` to install isolated environments, configure ``sandboxes:`` in YAML, and run resident servers.
- Follow :doc:`../extending/new_env` to add a custom Python task, simulator, or OpenEnv integration.
- Follow :doc:`../extending/new_sandbox` to implement a custom sandbox isolation backend.
