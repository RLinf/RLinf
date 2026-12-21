Environment Server and Sandboxes
================================

RLinf decouples environment execution from training with an HTTP environment server and three independent isolation layers: separate Python environments, subprocess hosting, and per-lease sandboxes. This keeps conflicting simulator packages out of training, avoids restarting slow simulators on every run, and contains untrusted agent workloads. This page explains how clients map to hosted instances and parallel environments, how the three layers compose, and how leases manage rollouts and training updates.

Client-Server Runtime
---------------------

Every environment in RLinf—a batched GPU simulator, a single-instance Python task, or an isolated coding workspace—runs behind an HTTP environment server that clients call over async or blocking APIs.

The server builds directly on :doc:`http_transport`. When both client and server have PyTorch installed, the first call upgrades automatically to a direct transfer channel: shared memory for local CPU tensors, CUDA IPC on the same GPU, CCL across GPUs or nodes, and TCP streams for remote CPU payloads. When either side runs in a lightweight Python environment without PyTorch or Ray, the client falls back to binary WebSocket frames, while standard HTTP tools and OpenEnv clients continue speaking plain JSON to the same URL.

Clients, Instances, and Parallel Envs
-------------------------------------

Each active client handle holds one lease, and that lease maps one-to-one to a single hosted environment instance on the server. A client can claim any free instance or address instance ``i`` directly with ``client[i]``. Each hosted instance runs either one environment (a single-instance task) or a batch of parallel environments (a vectorized simulator).

The server's total parallel environment count is always the sum across its hosted instances. Pass an integer ``num_envs`` to serve either that many single-instance environments or one batched simulator of ``num_envs`` parallel envs. Pass a list such as ``num_envs=[32, 32]`` to host multiple batched instances inside one server process so they share a single GPU context (for example, across rollout pipeline stages):

.. code-block:: text

   1) Single-instance task (num_envs=4)  ->  4 hosted instances, 4 total envs

      client handle 0  <-- 1 lease -->  instance 0  (1 env)
      client handle 1  <-- 1 lease -->  instance 1  (1 env)
      client handle 2  <-- 1 lease -->  instance 2  (1 env)
      client handle 3  <-- 1 lease -->  instance 3  (1 env)

   2) Batched simulator (num_envs=64)  ->  1 hosted instance, 64 total envs

      client handle 0  <-- 1 lease -->  instance 0  (64 parallel envs)

   3) Multiple batched instances (num_envs=[32, 32])  ->  2 hosted instances, 64 total envs

      client handle 0  <-- 1 lease -->  instance 0  (32 parallel envs)
      client handle 1  <-- 1 lease -->  instance 1  (32 parallel envs)
                                           ^
                                           |  shared server process & GPU context

The server exposes every public method of the hosted environment on the client—such as setting reset states or updating sampling weights—and caches read-only properties (environment count, device, and static schemas) on connect.

Across multiple nodes, a cluster server launches one shard per node behind a single head URL. Clients fetch the global instance list from the head once, then address each instance with ``client[i]`` and exchange tensors directly with the shard that owns it so the head node stays off the data path.

Three Isolation Layers
----------------------

Different workloads need different boundaries: a simulator may need its own Python packages, a physics engine may require a dedicated OS process main thread, and a coding agent may need a filesystem or container sandbox. Each layer acts at a different scope and can be enabled independently:

.. code-block:: text

   [ Server process ]  Layer 1: Python environment  - isolates Python packages (separate venv)
     +-- [ Instance ]  Layer 2: Subprocess hosting  - isolates each instance in its own child process
           +-- [ Lease ] Layer 3: Per-lease sandbox - isolates shell commands, files, or container image

**Python environment selection** launches the server directly inside the target interpreter when simulator dependencies conflict with the training environment. Clients connect straight to that child server address, so traffic never passes through the caller process.

**Subprocess hosting** runs each hosted instance on the main thread of a persistent child process over local IPC for thread-unsafe simulators such as MuJoCo OpenGL/EGL or single-threaded C++ engines. You can also set CPU thread limits, CPU affinity, RPC timeouts, and process-respawn GPU offload; when an environment already manages its own worker processes, RLinf passes those settings down instead of nesting another process layer. If a call hangs, RLinf terminates the child process without blocking server shutdown.

**Per-lease sandboxes** contain untrusted shell commands, file writes, or custom container images; leave sandboxing off for trusted Python tasks and GPU simulators. Before launch, RLinf checks host prerequisites and fails fast if a required binary, namespace permission, or container runtime is missing.

.. list-table::
   :header-rows: 1
   :widths: 16 18 28 38

   * - Type
     - Boundary
     - Typical Workload
     - Isolation Mechanism
   * - ``local``
     - Directory
     - Trusted shell and file tasks
     - Isolated temporary working directory per lease on the host
   * - ``nono``
     - OS capability
     - Code execution and shell tasks
     - OS capability sandbox (Linux Landlock, macOS Seatbelt)
   * - ``bwrap``
     - OS namespace
     - Untrusted scripts and file tasks
     - Linux user, mount, and network namespaces via ``bubblewrap``
   * - ``container``
     - Container
     - SWE-bench and custom OCI images
     - Native ``docker`` or ``podman`` execution with bind-mounted workspace I/O

The container backend also supports container pause and resume, and rejects host-mounted file paths outside the lease workspace root.

Leases and Lifecycle
--------------------

Leases keep shared and resident servers safe across concurrent runs and crashes. Allocation is atomic: if a request is rejected or the initial reset fails, the server releases every reserved instance before returning an error.

Clients send lightweight background heartbeats while active and release their lease immediately on close so resident servers stay ready for the next run. If a client crashes, the server reaps the lease once its timeout expires. Before returning a warm Python instance to the free pool, the server waits for any in-flight call on that instance to finish, puts physical robots into a safe holding state, and runs the environment's optional release cleanup hook.

Four lifecycle operations help coordinate rollouts and training updates:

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

- Read :doc:`http_transport` for the underlying HTTP transport and automatic shared-memory, IPC, and CCL upgrades.
- Follow :doc:`../guides/env_server` to install isolated environments, set ``python`` or ``sandboxes:`` in YAML, and run resident servers.
- Follow :doc:`../extending/new_env` to add a custom Python task, simulator, or OpenEnv integration.
- Follow :doc:`../extending/new_sandbox` to implement a custom sandbox isolation backend.
