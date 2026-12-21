Serve and Isolate Environments
==============================

Use this guide to isolate simulators in separate Python virtual environments, run thread-unsafe tasks in child processes, contain agent tasks in sandboxes, or keep slow-starting simulators behind a resident HTTP server across training runs. With a resident server, training jobs attach directly without cold starts while tensors still transfer over shared memory, CUDA IPC, TCP, or CCL.

Before you start, install ``rlinf-cli`` (see :doc:`../start/installation`). For how the server, parallelization patterns, and two-level isolation work, see :doc:`../concepts/env_server`.

Install and Verify Environments
-------------------------------

``rlinf env`` stores isolated virtual environments and registry metadata under one ``--dir`` root (default ``./.rlinf``).

1. Install an environment by built-in name, or pass a directory containing ``manifest.yaml`` or ``openenv.yaml``:

   .. code-block:: bash

      rlinf env install python_sandbox --sandbox local --dir ./.rlinf

   Omit ``--sandbox`` for plain Python tasks or simulators that do not need a sandbox. Add ``--dry-run`` to preview the plan without writing files, or ``--use-mirror`` to use mainland China PyPI mirrors.

2. Check host sandbox support and list available environments (built-in, registered, and installed):

   .. code-block:: bash

      rlinf env doctor python_sandbox --dir ./.rlinf
      rlinf env list --dir ./.rlinf

3. Remove an installed environment:

   .. code-block:: bash

      rlinf env remove python_sandbox --dir ./.rlinf

Configure Runtime and Sandboxes in YAML
---------------------------------------

Under the train or eval environment block, set ``python`` or ``dir`` to run the server in another virtual environment. Set ``process`` to ``true`` for default subprocess isolation, or set nested keys under ``process`` to tune CPU threads, affinity, RPC timeouts, and offload mode; simulators that already run multiple worker processes inherit these settings directly without nesting another process layer.

To give each active session a workspace or container sandbox, define it under ``sandboxes`` and reference its name with ``sandbox`` (for mixing multiple isolated simulators in one run, see :doc:`hetero_envs`):

.. code-block:: yaml

   sandboxes:
     dev:
       type: container
       image: "python:3.11-slim"
       cpu: 4
       memory_mb: 8192
       warm_size: 4  # pre-warmed standby containers

   env:
     train:
       env_type: maniskill
       total_num_envs: 64
       python: /opt/venv/maniskill/bin/python
       process:
         num_threads: 4
         cpu_affinity: [0, 1, 2, 3]
     eval:
       env_type: swe_bench
       total_num_envs: 8
       sandbox: dev

To attach to an existing resident server, set ``env.train.endpoint`` (or ``env.eval.endpoint``) to its HTTP URL. On low-bandwidth cross-node links, set ``env.train.transport_compression`` to ``lz4`` or ``zstd``.

Run a Resident Environment Server
---------------------------------

Launch a standalone server from any training or evaluation YAML on one machine, or add ``--cluster`` to launch shards across an active Ray cluster behind a single head URL:

.. code-block:: bash

   # Single-node resident server
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000

   # Multi-node Ray cluster server (single head URL)
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000 --cluster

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
       "python_sandbox",
       num_envs=4,
       dir="./.rlinf",
       sandbox=LocalSandbox(),
   ).sync() as env:
       env.reset()
       env.put_file("hello.py", b"print(6 * 7)\n")
       result = env.exec(["python3", "hello.py"])
       print(result.stdout.strip())  # 42

Exiting the ``with`` block releases the occupied instance and stops the managed server. Pass ``python=...`` for a separate virtual environment, or pass ``process=True`` or a dict of process options for subprocess isolation; call ``EnvClient("http://127.0.0.1:8000")`` to attach to a running resident server. To parallelize a single-scene Python environment across local worker processes, see :doc:`../extending/new_env`.

Caveats
-------

.. warning::

   Do not share one top-level ``env.endpoint`` when both training and evaluation are enabled in the same run. Set ``env.train.endpoint`` and ``env.eval.endpoint`` separately so training and evaluation clients never contend for the same hosted instances.

Training runs close env workers on both normal and failed exits and release resident instances immediately. After a ``SIGKILL``, the server reclaims inactive instances once the inactivity timeout expires (120 seconds by default).

See Also
--------

- :doc:`../concepts/env_server` for the client-instance model, parallelization patterns, and two-level isolation.
- :doc:`../concepts/http_transport` for transport negotiation and cross-node benchmarks.
- :doc:`../extending/new_env` to add a custom Python task, multi-process CPU simulator, batched GPU simulator, or OpenEnv integration.
- :doc:`../extending/new_sandbox` to implement a custom sandbox backend.
