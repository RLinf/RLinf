Serve and Isolate Environments
==============================

Use this guide to isolate simulators in separate Python virtual environments, host thread-unsafe or GPU-offloaded simulators in child-process sandboxes, contain untrusted agent tasks in workspace or container sandboxes, or keep slow-starting simulators behind a resident HTTP server across training runs. With a resident server, training jobs attach directly without cold starts while tensors still transfer over shared memory, CUDA IPC, TCP, or CCL.

Before you start, install ``rlinf-cli`` (see :doc:`../start/installation`). For how the server, parallelization patterns, and unified sandbox boundary work, see :doc:`../concepts/env_server`.

Install and Verify Environments
-------------------------------

``rlinf env`` stores isolated virtual environments and registry metadata under one ``--dir`` root (default ``./.rlinf``).

1. Install an environment by built-in name (such as ``shell``), or pass a directory containing ``manifest.yaml`` or ``openenv.yaml``:

   .. code-block:: bash

      rlinf env install shell --sandbox local --dir ./.rlinf

   Omit ``--sandbox`` to use the environment's default runtime. Add ``--dry-run`` to preview the plan without writing files, or ``--use-mirror`` to use mainland China PyPI mirrors.

2. Check host sandbox support and list available environments (built-in, registered, and installed):

   .. code-block:: bash

      rlinf env doctor shell --dir ./.rlinf
      rlinf env list --dir ./.rlinf

3. Remove an installed environment:

   .. code-block:: bash

      rlinf env remove shell --dir ./.rlinf

Configure Venvs and Sandboxes in YAML
-------------------------------------

Under the train or eval environment block, set ``python`` or ``dir`` to run the server in another Python virtual environment. That environment must have ``rlinf`` installed (environments created by ``rlinf env install`` add it automatically without pulling duplicate dependencies).

To attach a sandbox—either hosting an entire simulator in a child-process sandbox or injecting a workspace or container sandbox into an agent environment—define named sandboxes under top-level ``sandboxes`` and reference one with ``sandbox`` (for mixing multiple isolated environments in one run, see :doc:`hetero_envs`):

.. code-block:: yaml

   sandboxes:
     sim_proc:
       type: process
       num_threads: 4
       isolate_device: true
     dev_container:
       type: container
       image: "python:3.11-slim"
       memory_mb: 8192
       warm_size: 4  # pre-warmed standby containers

   env:
     train:
       env_type: maniskill
       total_num_envs: 64
       python: /opt/venv/maniskill/bin/python
       sandbox: sim_proc
     eval:
       env_type: shell
       total_num_envs: 8
       sandbox: dev_container

For multi-sandbox agent tasks, enable networking and expose ports under ``sandboxes``, map roles with ``env.train.sandbox``, and place the environment server on dedicated CPU nodes with ``cluster.component_placement.env``:

.. code-block:: yaml

   cluster:
     component_placement: {env: {node_group: sandbox_cpu, placement: all}}
   sandboxes:
     webapp:
       type: container
       image: "my-org/webapp:latest"
       network: true
       ports: {http: 8000}
     postgres:
       type: container
       image: "postgres:16-alpine"
       network: true
       keep_entrypoint: true
       ports: {pg: 5432}
   env:
     train:
       env_type: fullstack_task
       total_num_envs: 16
       sandbox: {app: webapp, db: postgres}

Published ports bind host loopback by default; set ``publish_host`` to a container-routable address when one container connects to another through its published port.

.. dropdown:: Service and VM-in-container options (readiness probes, devices, and background warm pools)

   For service daemons or VM-in-container workloads (such as OSWorld Docker-in-KVM), keep the image's default entrypoint, configure a ``tcp``, ``http``, or ``exec`` readiness probe, pass host devices or volumes, and enable background pre-warming so server startup does not block:

   .. code-block:: yaml

      sandboxes:
        osworld_vm:
          type: container
          image: "happysixd/osworld-docker:latest"
          network: true
          keep_entrypoint: true
          ports: {api: 5000, vnc: 8006}
          devices: ["/dev/kvm"]
          volumes:
            - "/data/Ubuntu.qcow2:/System.qcow2:ro"
          tmpfs: ["/storage:rw,size=8g"]
          cap_add: ["NET_ADMIN"]
          shm_size: "2g"
          readiness_probe:
            type: http
            port: api
            path: /screenshot
          start_timeout_s: 60
      env:
        train:
          env_type: osworld
          total_num_envs: 16
          warm_size: 8
          warm_background: true
          warm_concurrency: 8
          sandbox: osworld_vm

   On Docker-in-Docker or rootless clusters without delegated cgroup v2 controllers, set ``enforce_resource_limits: false`` on the container sandbox to omit ``--cpus``, ``--memory``, and ``--pids-limit``.

.. dropdown:: Advanced YAML options (multi-GPU, process tuning, wrappers, and compression)

   - **Multi-GPU child processes:** Set ``isolate_device: true`` on a ``process`` sandbox (or under the environment's ``process`` block) so each child process sees only its assigned GPU and EGL device.
   - **Simulators with their own worker pool:** Single-scene CPU engines such as LIBERO, CALVIN, and RoboCasa manage their own workers and need no outer ``process`` sandbox; set ``process`` options directly under the environment block to tune thread caps, core affinity, or RPC timeouts.
   - **Startup vs. child env vars:** Put interpreter-startup variables (such as ``PYTHONUTF8``) under ``env_vars`` in the manifest; put child-only variables under ``process.env_vars`` and ``process.cwd``.
   - **Server-side wrappers:** Add a ``wrappers`` list under the environment block to run stateful wrappers outside any ``process`` sandbox (standard video, data-collection, and delay-sampler blocks convert automatically, and active wrappers appear in the startup banner and ``client.wrappers``).
   - **Cross-cluster bandwidth:** Set ``env.train.transport_compression`` to ``lz4`` or ``zstd`` on low-bandwidth links; when only a single HTTP port is open across clusters, clients automatically fall back to single-port binary WebSocket streaming.
   - **Heterogeneous multi-environment runs:** List named environments under ``env.train.envs.<name>`` (mixing managed servers and external endpoints freely), place each one independently with ``cluster.component_placement.env_<name>`` (falling back to ``env``), and serve a single entry standalone with ``rlinf env serve --config my_config.yaml --env-name <name>``.

Use ``rlinf train`` for batched simulator splits such as ``maniskill``; serve single-instance agent splits such as ``shell`` with ``rlinf env serve --config my_config.yaml --split eval`` and connect with ``env.train.endpoint`` or the Python client.

Run a Resident Environment Server
---------------------------------

Launch a standalone server from any training or evaluation YAML on one machine, pass comma-separated ``--device`` entries to spread child-process instances across multiple GPUs, add ``--cluster`` for a Ray cluster, or pass ``--backends`` to aggregate standalone shards behind one head URL without Ray:

.. code-block:: bash

   # Single-node resident server
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000

   # Multi-GPU single-node server (multi-instance YAML with a process sandbox, e.g. sandbox: sim_proc)
   rlinf env serve --config my_config.yaml --split train --device cuda:0,cuda:1 --port 8000

   # Multi-node Ray cluster server (single head URL)
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000 --cluster

   # Ray-free head aggregating standalone shards behind one URL
   rlinf env serve --backends http://10.0.0.1:8000 http://10.0.0.2:8000 --port 8100

A head server handles discovery only: it reports per-shard health and free-instance counts so clients route directly to healthy shards with capacity and refresh their shard view automatically if a shard fails over.

Point training at that URL. A single-node server serves one env worker, so set ``cluster.component_placement.env=0``:

.. code-block:: bash

   rlinf train examples/embodiment/config/maniskill_ppo_openvla.yaml \
       cluster.component_placement.env=0 \
       +env.train.endpoint=http://127.0.0.1:8000

With ``--cluster`` on two nodes and ``pipeline_stage_num: 2``, traffic flows as follows:

.. list-table::
   :header-rows: 1
   :widths: 22 26 22 30

   * - Process
     - Role
     - Global Instances
     - Data Path
   * - Head (``:8000``)
     - Discovery and instance map
     - Advertises 0–3
     - Discovery only (no tensor proxying)
   * - Shard 0 (Node 0)
     - Hosts stages 0 and 1 in one GPU process
     - 0, 1
     - Direct CUDA IPC, shared memory, or CCL to env worker 0
   * - Shard 1 (Node 1)
     - Hosts stages 0 and 1 in one GPU process
     - 2, 3
     - Direct CUDA IPC, shared memory, or CCL to env worker 1

Drive Environments From Python
------------------------------

Standalone Python scripts can launch a managed local server or attach to an existing URL, even without PyTorch or Ray installed:

.. code-block:: python

   from rlinf.envs import EnvClient, LocalSandbox

   with EnvClient.launch(
       "shell",
       num_envs=4,
       dir="./.rlinf",
       sandbox=LocalSandbox(),
   ).sync() as env:
       env.reset()
       env.put_file("hello.py", b"print(6 * 7)\n")
       result = env.exec(["python3", "hello.py"])
       print(result.stdout.strip())  # 42

Exiting the ``with`` block releases the occupied instance and stops the managed server. The ``local`` sandbox runs trusted host commands in a per-session directory without OS isolation; use ``nono``, ``bwrap``, or ``container`` for untrusted code.

Pass ``python=...`` to isolate dependencies in a separate virtual environment, pass ``sandbox=ProcessSandbox(num_threads=2, isolate_device=True)`` with ``device=["cuda:0", "cuda:1"]`` to isolate per-instance GPUs in child processes, or call ``EnvClient("http://127.0.0.1:8000")`` to attach to a running resident server or head server. See :doc:`../reference/api/env` for aggregating shards and refreshing topology in Python, and :doc:`../extending/new_env` to build custom environments or parallelize a single-scene CPU simulator across worker processes.

Serve Robot-Use Manipulation Environments
-----------------------------------------

RLinf includes two built-in tool-driven manipulation environments: ``robot_use_libero`` and ``robot_use_robodojo``. Both share a common structured tool interface for motion commands (move to pose, relative move, gripper control) and zero-step read-only sensor queries (pixel-to-3D projection and zoomed crop inspection) over ``/rpc``:

- **LIBERO (``robot_use_libero``)**: Runs each episode inside a persistent child-process sandbox by default so MuJoCo OpenGL contexts stay isolated across workers. Exposes front and wrist cameras without group pinning.
- **RoboDojo (``robot_use_robodojo``)**: Runs in-process without an outer process sandbox and enables group pinning so all trajectories in a GRPO group route to the same shard. A shard-wide cohort pool manages persistent Isaac Sim subprocesses over standard-library Unix sockets, so the server process itself needs no Ray, PyTorch, or Isaac Sim packages. Exposes head, left-wrist, and right-wrist cameras.

.. code-block:: python

   from rlinf.envs import EnvClient, EnvServer

   # LIBERO Robot-Use server (auto-wrapped in ProcessSandbox)
   libero_server = EnvServer.from_name(
       "robot_use_libero",
       num_envs=8,
       env_cfg={
           "egl_device_ids": [0, 1],
           "camera_height": 512,
           "camera_width": 512,
           "enable_depth_tools": True,
           "enable_zoom_crop": True,
       },
   )
   libero_server.start_background()
   try:
       # Drive one episode from EnvClient
       with EnvClient(libero_server.url).sync() as client:
           obs, info = client.reset(
               options={"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0}
           )
           pt_3d = client.query(
               {
                   "tool": "pixel_to_3d",
                   "points": [{"camera": "agentview", "u": 500, "v": 500}],
               }
           )
           obs, reward, terminated, truncated, info = client.step(
               {"tool": "set_gripper", "state": "open"}
           )
   finally:
       libero_server.stop_background()

   # RoboDojo Robot-Use cohort server (group-pinned GRPO barrier over isolated venv;
   # pass group_id and optional options["group_token"] on each reset)
   robodojo_server = EnvServer.from_name(
       "robot_use_robodojo",
       num_envs=32,
       env_cfg={
           "tasks": ["put_bottles_into_dustbin"],
           "gpu_ids": [0, 1],
           "cohorts_per_gpu": 2,
           "cohort_size": 8,
           "cohort_python": "/opt/venv/robodojo/bin/python",
           "assets_path": "/data/robodojo",
           "open_barrier_timeout_s": 300.0,
       },
   )
   robodojo_server.start_background()
   try:
       with EnvClient(robodojo_server.url).sync() as client:
           obs, info = client.reset(
               group_id="g0",
               options={
                   "task_name": "put_bottles_into_dustbin",
                   "layout_id": 0,
                   "group_size": 1,
                   "group_token": "step0-attempt0",
               },
           )
   finally:
       robodojo_server.stop_background()

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Environment
     - Key
     - Purpose and Default
   * - ``robot_use_libero``
     - ``egl_device_ids``
     - Optional list (or comma-separated string) of EGL device IDs assigned round-robin across worker processes when ``MUJOCO_GL=egl`` and no explicit EGL device env var is set.
   * - ``robot_use_libero``
     - ``camera_height`` / ``camera_width``
     - RGB-D render resolution (default ``512`` x ``512``).
   * - ``robot_use_libero``
     - ``reset_gripper_open`` / ``num_steps_wait`` / ``seed``
     - Episode settling options (defaults ``True``, ``10``, and ``7``).
   * - ``robot_use_libero``
     - ``enable_depth_tools`` / ``enable_zoom_crop`` / ``overlay_coord_ruler``
     - Toggle ``pixel_to_3d`` depth rendering, ``zoom_crop`` queries, and coordinate-ruler overlays (all default ``True``).
   * - ``robot_use_libero``
     - ``reset(options=...)``
     - Requires ``task_suite_name``, ``task_id``, and ``trial_id`` (optional ``source_suite`` and ``instruction``).
   * - ``robot_use_robodojo``
     - ``tasks``
     - Required task name list (or comma-separated string), e.g. ``["put_bottles_into_dustbin"]``.
   * - ``robot_use_robodojo``
     - ``gpu_ids`` / ``cohorts_per_gpu`` / ``cohort_size``
     - Cohort layout across GPUs (defaults ``[0]``, ``4``, and ``8``; total cohorts must be at least ``len(tasks)``).
   * - ``robot_use_robodojo``
     - ``cohort_python``
     - Path or command name for the isolated RoboDojo/Isaac Sim Python interpreter (supports ``~`` expansion and ``PATH`` lookup; alias ``python_interpreter_path``). Defaults to the current Python interpreter.
   * - ``robot_use_robodojo``
     - ``assets_path`` / ``source_root``
     - RoboDojo asset root (parent directory of ``Assets/``, falls back to ``ROBODOJO_ASSETS_ROOT``) and optional source root (falls back to ``ROBODOJO_SOURCE_ROOT``).
   * - ``robot_use_robodojo``
     - ``task_cohort_counts`` / ``task_layouts`` / ``seeds_path``
     - Optional per-task cohort allocation map (must cover every configured task and sum to total cohorts) and valid layout seed lists for unstable-scene retries.
   * - ``robot_use_robodojo``
     - ``open_barrier_timeout_s`` / ``startup_timeout_s`` / ``request_timeout_s``
     - Timeouts in seconds for sibling group-open barrier waits (defaults to ``request_timeout_s``), cohort cold-start, and per-RPC execution (``300.0`` default).
   * - ``robot_use_robodojo``
     - ``curobo_cuda_graph`` / ``png_compress_level``
     - Optional cuRobo CUDA graph toggle (``None`` keeps default; ``False`` runs eager IK) and PNG compression level (default ``1``).
   * - ``robot_use_robodojo``
     - ``reset(options=...)``
     - Accepts ``task_name``, ``layout_id`` (or ``seed``), ``group_id``, ``group_size`` (between ``1`` and ``cohort_size``), optional per-attempt ``group_token`` for immediate fail-fast on aborted-group late siblings, and ``open_barrier_timeout_s``.

.. note::

   **Prerequisites:** LIBERO requires the ``libero`` package and its task datasets (see :doc:`../examples/embodied/libero`). RoboDojo requires NVIDIA CUDA GPUs, downloaded scene assets under ``ROBODOJO_ASSETS_ROOT``, and an isolated Isaac Sim virtual environment passed through ``cohort_python`` (see :doc:`../examples/embodied/robodojo`).

Caveats
-------

.. warning::

   Do not share one top-level ``env.endpoint`` when both training and evaluation are enabled in the same run. Set ``env.train.endpoint`` and ``env.eval.endpoint`` separately so training and evaluation clients never contend for the same hosted instances.

Training runs close env workers on both normal and failed exits and release resident instances immediately. By default, resident servers keep idle instances until released; to reclaim instances automatically after a crash or SIGKILL, set an idle timeout on the server via ``rlinf env serve --idle-timeout <seconds>``, ``EnvServer(..., idle_timeout_s=...)``, or ``env.<split>.idle_timeout_s`` in the server's YAML config.

See Also
--------

- :doc:`../concepts/env_server` for the client-instance model, parallelization patterns, and unified sandbox boundary.
- :doc:`../concepts/http_transport` for transport negotiation and cross-node benchmarks.
- :doc:`../extending/new_env` to build an agent environment (tools, sandboxes, MCP) or a batched simulator.
- :doc:`../extending/new_sandbox` to implement a custom sandbox backend.
