Environment Server and Sandboxes
================================

RLinf separates environment execution from training behind an HTTP environment server, an optional Python virtual environment for package isolation, and a unified sandbox boundary shared by single-instance and batched environments. This separation keeps conflicting simulator dependencies out of the training stack, keeps slow-starting engines warm across runs, isolates thread-unsafe or offloaded simulators in child processes, and contains untrusted agent code in restricted workspaces or containers.

This page covers how client handles map to hosted instances and parallel environments, how the virtual environment and sandbox layers compose, and how instance allocation and lifecycle operations coordinate rollouts with training updates.

Unified Client-Server Runtime
-----------------------------

Every environment in RLinf implements one of two core interfaces: a single-instance environment (one object per episode) or a batched environment (one object stepping multiple parallel scenes). Both run behind the same HTTP environment server, alongside physical robots and external OpenEnv services. Callers drive the server through an async or blocking client API, either from an RLinf training worker or from a standalone Python script.

The server builds on :doc:`http_transport`. When both sides have PyTorch installed, the first call upgrades automatically to the fastest path: shared memory for local CPU tensors, CUDA IPC on the same GPU, CCL across GPUs or nodes, and TCP for remote CPU data. When either side runs without PyTorch, the client falls back to binary WebSocket frames, while standard HTTP tools use plain JSON at the same URL. External OpenEnv services connect through RLinf's OpenEnv adapter, which wraps a remote OpenEnv server as an RLinf environment.

Once connected, the client caches read-only metadata (parallel count, device, and static schemas) locally. It also forwards every public method on the hosted environment—such as loading reset states or updating sampling weights—directly to the server.

Clients, Hosted Instances, and Parallel Envs
--------------------------------------------

Every active client handle occupies one hosted instance on the server (exclusively by default for stateful environments, or concurrently for shared tool services). A client can claim any available instance or bind instance ``i`` directly by index. Inside that hosted instance, the environment runs either a single episode or a batch of parallel scenes, and the server's total parallel environment count is always the sum across its hosted instances.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_client_server.svg
   :align: center
   :width: 100%
   :alt: Client handles mapping one-to-one to hosted instances across single-instance tasks, multi-process CPU simulators, and native batched GPU simulators

   One-to-one mapping between client handles and hosted instances across the three parallelization patterns.

Three parallelization patterns fit this single model:

1. **Single-instance tasks.** Each hosted instance runs one episode (agent, shell, or coding tasks). Configuring four parallel environments creates four independent hosted instances that four client handles drive concurrently.
2. **Multi-process CPU simulators.** Single-scene CPU engines such as LIBERO, CALVIN, and RoboCasa cannot step a batch natively and often hit thread-unsafe rendering or Python GIL limits. RLinf provides a public multi-process batching utility that runs ``N`` single-scene worker processes behind one batched instance over local shared-memory IPC, supporting vectorized stepping, per-worker indexing, subset calls, and per-environment arguments.
3. **Native batched GPU simulators.** Engines such as ManiSkill and IsaacLab step dozens of parallel scenes in one GPU batch. Configuring 64 parallel environments hosts one 64-environment instance; passing a list such as ``[32, 32]`` hosts two 32-environment instances inside one server process so rollout pipeline stages share a single GPU context.

Across multiple nodes, a cluster server launches one shard per node behind a single head URL. Clients read the global instance table from the head once on connect, then address individual indices to exchange tensors directly with the shard that owns that instance, keeping the head node off the data path.

Dependency Isolation and Unified Sandbox
----------------------------------------

RLinf separates package dependencies from runtime isolation with two orthogonal controls on the server: an optional target Python virtual environment for the server process, and an optional sandbox applied to any hosted single-instance or batched environment.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_isolation_layers.svg
   :align: center
   :width: 100%
   :alt: Environment isolation model showing an optional target Python virtual environment around the server and three runtime modes: in-process, hosted child-process sandbox, or injected workspace and container sandboxes

   Optional dependency isolation via a target Python virtual environment, and the unified runtime sandbox boundary inside the server.

**Dependency isolation (target Python virtual environment).** When simulator packages conflict with the training environment, RLinf launches the server process directly inside the target virtual environment and hands its URL straight to the client, so traffic never proxies through the caller process.

**Runtime sandbox (hosted vs. injected).** Inside the server, any environment runs in one of three ways, determined by whether a sandbox is attached and whether the environment requests injected sandboxes or default hosted execution:

- **In-process (no sandbox):** Trusted Python tasks, GPU simulators without memory offload, and CPU simulators with their own worker pool run directly inside the server process.
- **Hosted inside a sandbox:** Plain ``Env`` and ``VectorEnv`` subclasses default to hosted mode; when a sandbox is attached, the server runs the entire environment inside a hosting sandbox (such as ``process``), providing child-process isolation, CPU/thread tuning, timeouts, and respawn offload without modifying environment code.
- **Injected into an environment:** Sandboxed and agent environments keep grading and episode logic on the trusted side while the server injects one or more named sandbox handles—``local`` for trusted host commands inside a per-session working directory, or ``nono``, ``bwrap``, or ``container`` for untrusted execution. Agent tasks can attach multiple sandboxes (such as an app container and a database container) allocated atomically, expose published ports as ``host:port`` endpoints, and serve tools over MCP Streamable HTTP on the same server URL.

Before launch, RLinf verifies host prerequisites and fails fast if a required binary, namespace permission, or container runtime is missing, or if an environment is paired with an incompatible sandbox type.

.. list-table::
   :header-rows: 1
   :widths: 14 14 16 24 32

   * - Type
     - Mode
     - Boundary
     - Typical Workload
     - Isolation Mechanism
   * - ``process``
     - Hosted
     - OS process
     - Thread-unsafe or GPU-offloaded sims
     - Dedicated child process over local IPC with CPU tuning and respawn offload
   * - ``local``
     - Injected
     - Directory
     - Trusted shell and file tasks
     - Isolated temporary working directory per session on the host
   * - ``nono``
     - Injected
     - OS capability
     - Code execution and shell tasks
     - OS capability sandbox (Linux Landlock, macOS Seatbelt)
   * - ``bwrap``
     - Injected
     - OS namespace
     - Untrusted scripts and file tasks
     - Linux user, mount, and network namespaces via ``bubblewrap``
   * - ``container``
     - Injected
     - Container
     - SWE-bench and custom OCI images
     - Native ``docker`` or ``podman`` execution with bind-mounted workspace I/O

All workspace and container sandboxes reject file paths outside the session workspace root; ``process`` and ``container`` also support pause and resume.

Instance Ownership and Lifecycle
--------------------------------

Explicit instance ownership keeps shared and resident servers consistent across concurrent runs and crashes. Stateful single-instance and batched environments grant exclusive ownership to one client per hosted instance (``max_clients = 1``), whereas shared agent tool services default to concurrent multi-client sharing (``max_clients = None``) while tracking each client's active calls independently. Allocation is explicit and separate from execution: a client reserves an instance before its first reset and keeps ownership across failed or interrupted resets until it releases or closes the client.

Active clients release their occupied instance immediately on close. By default, no inactivity timeout is enforced so long training updates never lose instances; if a shared or resident server sets an idle timeout, clients automatically send lightweight background heartbeats and crashed clients are reclaimed after the timeout elapses. Before returning an instance to the idle pool, the server cancels async calls, signals cooperative stop when supported (or terminates active sandbox commands), and waits for the in-flight call to exit. Physical robot environments run in-process and close directly on release, idle timeout, group cancellation, or explicit close so hardware always parks between clients.

Four lifecycle operations coordinate rollouts with training updates:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Operation
     - Effect
   * - Pause and resume
     - Offload GPU simulator state by restarting the hosted child process, or pause containers during actor updates, then restore before the next rollout.
   * - Pre-warming
     - Start standby workspace or container sandboxes ahead of the next rollout batch to hide startup latency.
   * - Branching
     - Clone environment state or copy-on-write fork the workspace into ``n`` independent handles for grouped rollouts.
   * - Group cancellation
     - Release every active instance belonging to one rollout group without interrupting other groups, terminating in-flight commands across all attached sandboxes.

Where to Go Next
----------------

- Read :doc:`http_transport` for transport negotiation and automatic shared-memory, IPC, and CCL upgrades.
- Follow :doc:`../guides/env_server` to install isolated environments, configure virtual environments and sandboxes in YAML, and run resident servers.
- Follow :doc:`../extending/new_env` to build an agent environment (tools, sandboxes, MCP) or a batched simulator.
- Follow :doc:`../extending/new_sandbox` to implement a custom sandbox isolation backend.
