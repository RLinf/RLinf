Environment Server and Sandboxes
================================

RLinf separates environment execution from training with an HTTP environment server and a two-level isolation model: an outer Python virtual environment isolates dependencies for the server process, and each hosted environment chooses an execution mode—in-process, subprocess hosting, or a session sandbox—based on the workload. This split keeps conflicting simulator packages out of the training stack, keeps slow-starting simulators warm across runs, scales single-scene CPU simulators across worker processes, and contains untrusted agent tasks. This page explains how client handles map to hosted instances and parallel environments, how the two isolation levels work together, and how instance ownership coordinates rollouts with training updates.

Unified Client-Server Runtime
-----------------------------

Every environment in RLinf runs behind the same HTTP environment server, whether it is a single-instance Python task, a multi-process CPU simulator, a native batched GPU simulator, a physical robot, or an external OpenEnv service. Callers drive the server through an async or blocking client API (EnvClient), either from an RLinf training worker or from a standalone Python script.

The server builds on :doc:`http_transport`. When both sides have PyTorch installed, the first call upgrades automatically to the fastest path: shared memory for local CPU tensors, CUDA IPC on the same GPU, CCL across GPUs or nodes, and TCP for remote CPU data. When either side runs without PyTorch, the client falls back to binary WebSocket frames, while standard HTTP tools and OpenEnv clients use plain JSON at the same URL.

Once connected, the client caches read-only metadata (parallel count, device, and static schemas) locally. It also forwards every public method on the hosted environment—such as loading reset states or updating sampling weights—directly to the server.

Clients, Hosted Instances, and Parallel Envs
--------------------------------------------

Every active client handle exclusively occupies one hosted instance on the server. A client can claim any idle instance or bind instance ``i`` directly with ``client[i]``. Inside that hosted instance, the environment runs either a single episode or a batch of parallel scenes, and the server's total parallel environment count is always the sum across its hosted instances.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_client_server.svg
   :align: center
   :width: 100%
   :alt: Client handles mapping one-to-one to hosted instances across single-instance tasks, multi-process BatchVectorEnv CPU simulators, and native batched GPU simulators

   One-to-one mapping between client handles and hosted instances across the three parallelization patterns.

Three execution patterns cover every environment family under this single model:

1. **Single-instance tasks.** Each hosted instance runs one episode (agent, coding, or web tasks). Setting ``num_envs=4`` creates four independent hosted instances that four client handles drive in parallel.
2. **Multi-process CPU simulators (BatchVectorEnv).** Single-scene CPU engines such as LIBERO, CALVIN, and RoboCasa cannot step a batch natively and often hit thread-unsafe rendering or Python GIL limits. BatchVectorEnv wraps ``N`` single-scene worker subprocesses behind one batched hosted instance over local shared-memory IPC, supporting vectorized stepping, per-worker indexing, subset calls, and per-environment arguments.
3. **Native batched GPU simulators.** Engines such as ManiSkill and IsaacLab step dozens of parallel scenes in one GPU batch. Setting ``num_envs=64`` hosts one 64-environment instance; passing a list such as ``num_envs=[32, 32]`` hosts two 32-environment instances inside one server process so rollout pipeline stages share a single GPU context.

Across multiple nodes, a cluster server launches one shard per node behind a single head URL. Clients read the global instance table from the head once on connect, then use ``client[i]`` to exchange tensors directly with the shard that owns that instance, keeping the head node off the data path.

Two-Level Isolation Model
-------------------------

Different workloads need different boundaries: conflicting Python packages sit at the server level, whereas runtime isolation inside the server depends on whether the workload is a trusted script, a physics simulator, or an untrusted agent. RLinf separates isolation into two levels: an outer Python virtual environment for the server process, and a per-environment execution mode chosen inside the server.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/env_isolation_layers.svg
   :align: center
   :width: 100%
   :alt: Two-level isolation model: outer Python virtual environment separating EnvServer from training, and inner execution mode selecting in-process, subprocess hosting, or a session sandbox

   Outer dependency isolation via Python virtual environment, and three per-environment execution modes inside the server.

**Level 1: Python virtual environment (server process).** When simulator packages conflict with the training environment, RLinf launches the server directly inside the target virtual environment and hands its URL straight to the client, so traffic never proxies through the caller process.

**Level 2: Execution mode (per hosted environment).** Inside that server process, each environment uses one of three execution modes:

- **In-process (default):** Trusted Python tasks and GPU simulators that do not need memory offload run directly inside the server process with minimal overhead.
- **Subprocess hosting (simulators):** Thread-unsafe simulators (such as MuJoCo OpenGL/EGL or single-threaded C++ engines) and GPU simulators that free memory by restarting run in a dedicated child process over local IPC, with CPU thread limits, core pinning, and RPC timeout termination. When a simulator already manages parallel worker processes (such as BatchVectorEnv), the server keeps the wrapper in-process and forwards those process settings straight to the workers so runtime stays at most one subprocess layer.
- **Session sandbox (agent tasks):** Untrusted shell commands, file writes, or custom OCI images run inside a per-session sandbox (not combined with single-instance subprocess hosting). Before launch, RLinf verifies host prerequisites and fails fast if a required binary, namespace permission, or container runtime is missing.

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
     - Isolated temporary working directory per session on the host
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

The ``container`` backend also supports pause and resume and rejects host-mounted file paths outside the session workspace root.

Instance Ownership and Lifecycle
--------------------------------

Exclusive instance ownership keeps shared and resident servers consistent across concurrent runs and crashes. Allocation is atomic: if capacity is full or the initial reset fails, the server releases every reserved instance before returning an error.

Active clients send lightweight background heartbeats and release their occupied instance immediately on close. If a client crashes, the server reclaims its instances once the inactivity timeout expires. Before returning an instance to the idle pool, the server waits for any in-flight call to finish, puts physical robots into a safe holding state, and runs the environment's optional cleanup hook.

Four lifecycle operations coordinate rollouts with training updates:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Operation
     - Effect
   * - Pause and resume
     - Offload GPU simulator state by restarting the simulator subprocess, or pause containers during actor updates, then restore before the next rollout.
   * - Pre-warming
     - Start standby sandboxes ahead of the next rollout batch to hide startup latency.
   * - Branching
     - Clone environment state or copy-on-write fork the workspace into ``n`` independent handles for grouped rollouts.
   * - Group cancellation
     - Release every active instance belonging to one rollout group without interrupting other groups.

Where to Go Next
----------------

- Read :doc:`http_transport` for transport negotiation and automatic shared-memory, IPC, and CCL upgrades.
- Follow :doc:`../guides/env_server` to install isolated environments, configure ``python``, ``process``, and ``sandboxes`` in YAML, and run resident servers.
- Follow :doc:`../extending/new_env` to build a single-instance task, a multi-process CPU simulator, a native batched simulator, or an OpenEnv integration.
- Follow :doc:`../extending/new_sandbox` to implement a custom sandbox isolation backend.
