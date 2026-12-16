Serve and Isolate Environments
==============================

Use this guide when you want to keep simulator dependencies in their own virtual environments, run agentic tasks inside OS or container sandboxes, or keep heavy simulators warm across training runs behind a single HTTP URL. Once configured, training runs attach to the resident server with no cold simulator startup, and every tensor still travels over shared memory, CUDA IPC, TCP, or CCL.

Before you start, install ``rlinf-cli`` (see :doc:`../start/installation`) and review :doc:`../concepts/env_server` if you want the full architecture behind environment serving and sandboxes.

Install and Verify Environments
-------------------------------

Every isolated environment, virtual environment, and registry entry lives under one explicit ``--dir`` root (default ``./.rlinf``).

1. Install an environment into ``--dir`` using either a built-in name or a directory containing ``manifest.yaml`` or ``openenv.yaml``:

   .. code-block:: bash

      rlinf env install python_sandbox --sandbox venv --dir ./.rlinf

   Add ``--dry-run`` to preview the plan without writing files, or ``--use-mirror`` to use mainland China PyPI mirrors. Before writing ``registry.json``, the installer starts the sandbox and verifies that it runs.

2. Check host sandbox support and list discoverable environments (built-in, registered, and installed):

   .. code-block:: bash

      rlinf env doctor python_sandbox --dir ./.rlinf
      rlinf env list --dir ./.rlinf

3. Remove an installed slot when it is no longer needed:

   .. code-block:: bash

      rlinf env remove python_sandbox --dir ./.rlinf

Configure Sandboxes in YAML
---------------------------

Declare named sandboxes under top-level ``sandboxes:`` and reference them by name from ``env.train.sandbox`` or ``env.eval.sandbox``. RLinf validates all names and resource settings during config validation.

.. code-block:: yaml

   sandboxes:
     sim:
       type: venv
     dev:
       type: container
       image: "python:3.11-slim"
       cpu: 4
       memory_mb: 8192
       warm_size: 4

   env:
     train:
       env_type: maniskill
       total_num_envs: 64
       sandbox: sim
       dir: ./.rlinf

To connect to an already-running server instead of auto-launching one inside each worker, set ``env.train.endpoint`` (or ``env.eval.endpoint``) to the server's HTTP URL. To compress binary frames across low-bandwidth links, set ``env.train.transport_compression`` to ``lz4`` or ``zstd``.

Run a Resident Environment Server
---------------------------------

Start a standalone server from any training or evaluation YAML on one machine, or add ``--cluster`` to launch shards across an active Ray cluster behind one head URL:

.. code-block:: bash

   # Single-node resident server (hosts pipeline_stage_num slots for 1 env rank)
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000

   # Multi-node Ray cluster server (single head URL, direct shard data plane)
   rlinf env serve --config examples/embodiment/config/maniskill_ppo_openvla.yaml --split train --port 8000 --cluster

Then launch training pointing at that single URL (match the env worker count to the server's hosted ranks; use ``cluster.component_placement.env=0`` for a single-node server):

.. code-block:: bash

   rlinf train examples/embodiment/config/maniskill_ppo_openvla.yaml \
       cluster.component_placement.env=0 \
       +env.train.endpoint=http://127.0.0.1:8000

The table below shows how slots map across two nodes with ``pipeline_stage_num: 2``:

.. list-table::
   :header-rows: 1
   :widths: 22 26 22 30

   * - Process
     - Role
     - Global Slots
     - Data Plane Path
   * - Head (``:8000``)
     - Discovery ``GET /health``
     - Advertises 0..3
     - Control discovery only (no tensor proxying)
   * - Shard 0 (Node 0)
     - Hosts stages 0 and 1 in 1 GPU process
     - 0, 1
     - Direct CUDA IPC / SHM / CCL to env worker rank 0
   * - Shard 1 (Node 1)
     - Hosts stages 0 and 1 in 1 GPU process
     - 2, 3
     - Direct CUDA IPC / SHM / CCL to env worker rank 1

Drive Environments Directly From Python
---------------------------------------

You can launch a local server (in-process on the current interpreter, or in an isolated child process when ``--dir`` provides a separate virtual environment) or connect to a resident URL from standalone Python scripts—including environments without PyTorch or Ray:

.. code-block:: python

   from rlinf.envs import EnvClient, VenvSandbox

   with EnvClient.launch(
       "python_sandbox",
       num_envs=4,
       dir="./.rlinf",
       sandbox=VenvSandbox(),
   ).sync() as env:
       env.reset()
       env.put_file("hello.py", b"print(6 * 7)\n")
       result = env.exec(["python3", "hello.py"])
       print(result.stdout.strip())  # 42

When the client exits the ``with`` block, it releases its lease and shuts down the managed server automatically.

Caveats
-------

.. warning::

   Do not share one top-level ``env.endpoint`` when both training and evaluation are enabled in the same run. Set ``env.train.endpoint`` and ``env.eval.endpoint`` separately so training and evaluation leases never contend for the same slots.

- Embodied runners shut down environment workers on both normal and failed exits so resident servers free their slots immediately. If a client process is killed abruptly with ``SIGKILL``, the server reclaims its lease automatically after the lease TTL expires (120 seconds by default).
- On single-node runs, ``rlinf env serve`` switches in place into ``<dir>/envs/<name>/bin/python`` when an isolated interpreter exists for that environment, leaving no parent proxy process behind.

See Also
--------

- :doc:`../concepts/env_server` for architecture, lease semantics, and lifecycle primitives.
- :doc:`../concepts/http_transport` for transport negotiation and cross-node performance.
- :doc:`../extending/env_server` to implement a custom environment or sandbox backend.
