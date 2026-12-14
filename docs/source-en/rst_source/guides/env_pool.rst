Serve and Isolate Envs
======================

Pre-warm simulators in a resident server so training runs skip simulator startup, and install environment dependencies into isolated directories without polluting your training Python environment.

When You Need This
------------------

Every time a training script launches, initializing a GPU-parallel physics simulator such as ManiSkill takes over ten seconds before the first step runs. During hyperparameter sweeps or debugging, you pay that startup cost on every run.

Separating environment serving from training fixes both startup latency and dependency conflicts. You install each environment into its own slot under one root directory, start a resident environment server from the same training YAML you already use, and point one or more training runs at its HTTP URL.

Prerequisites
-------------

Install the RLinf CLI (``pip install rlinf-cli`` or an editable checkout) and set up a training virtual environment. For standard simulator setup, see :doc:`../start/installation`.

Install and Inspect Environments
--------------------------------

Each environment installs into an isolated slot under a root directory controlled by ``--dir`` (default ``.rlinf``). Use the same ``--dir`` value across install, inspection, and serving commands.

1. List built-in and registered environments:

   .. code-block:: bash

      rlinf env list --dir .rlinf

2. Install an environment into its isolated slot with an explicit sandbox backend:

   .. code-block:: bash

      rlinf env install python_sandbox --sandbox venv --dir .rlinf

   Use ``--sandbox`` to pick a sandbox backend explicitly (venv, nono, bwrap, or container), and add ``--dry-run`` to preview the selected sandbox and target path before modifying files.

3. Check host capabilities (container engine, sandbox backends, and installed slots):

   .. code-block:: bash

      rlinf env doctor --dir .rlinf

   The output reports which sandbox backends are ready on this host and lists any installed environment slots under ``.rlinf``.

Pre-Warm and Serve an Environment Pool
--------------------------------------

Start a standalone environment server directly from an existing training YAML. The server reads only the environment section, initializes the pool once, and exposes a standard HTTP endpoint.

1. Launch the resident environment server on the host or GPU that owns the simulator:

   .. code-block:: bash

      rlinf env serve \
        --config examples/embodiment/config/maniskill_ppo_mlp.yaml \
        --host 127.0.0.1 \
        --port 19190

   When the pool is ready, the server prints its listening URL:

   .. code-block:: text

      Serving env=maniskill (num_envs=1024, warm=0) at http://127.0.0.1:19190

2. Attach a training run to the resident server by overriding ``env.train.endpoint``:

   .. code-block:: bash

      rlinf train maniskill_ppo_mlp \
        +env.train.endpoint=http://127.0.0.1:19190

   To set the endpoint or select a typed sandbox in a YAML config, declare named sandboxes under top-level ``sandboxes:`` and reference one from ``env.train.sandbox``:

   .. code-block:: yaml

      sandboxes:
        sim:
          type: venv

      env:
        train:
          endpoint: "http://127.0.0.1:19190"
          sandbox: sim

   On the same host, transport upgrades automatically to shared memory or direct GPU channels. Across hosts, pass ``--host 0.0.0.0`` on the server and point ``env.train.endpoint`` at the server IP.

3. Optional: enable payload compression across slow cross-node links by setting ``--compression lz4`` (or ``zstd``) on the server and matching ``+env.train.transport_compression=lz4`` on the trainer.

Effect on Startup and Epoch Time
--------------------------------

Measured on ``maniskill_ppo_mlp`` (1024 parallel ``PickCube-v1`` environments, 20 epochs, 1 NVIDIA A100-SXM4-80GB):

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Setup
     - Startup + Teardown
     - Steady Epoch Time
     - 20-Epoch Wall Clock
   * - Embedded (no pre-warm)
     - 38.10 s
     - 4.449 s
     - 128.65 s
   * - Pre-warmed server (same host)
     - 30.28 s
     - 4.526 s
     - 122.21 s

One-time server warm-up took 13.58 s. Every subsequent training launch skips simulator creation and saves about 8 s per run, while per-epoch transport overhead stays under 80 ms across 50 rollout steps.

Multi-Stage and Multi-Worker Endpoints
--------------------------------------

With multiple environment workers or pipeline stages (``world_size * pipeline_stage_num > 1``), launch one server per shard with ``--shard-index`` (and optionally ``--num-shards``) so each server computes the matching per-stage ``num_envs`` and seed offset, then list their URLs in ``env.train.endpoint``:

.. code-block:: bash

   rlinf env serve \
     --config examples/embodiment/config/maniskill_ppo_mlp.yaml \
     --shard-index 0 --num-shards 2 --port 19190 \
     rollout.pipeline_stage_num=2

   rlinf env serve \
     --config examples/embodiment/config/maniskill_ppo_mlp.yaml \
     --shard-index 1 --num-shards 2 --port 19191 \
     rollout.pipeline_stage_num=2

.. warning::

   Passing a single string ``env.train.endpoint`` with more than one environment stage fails at startup so two workers never collide on one simulator state.

Where to Go Next
----------------

- Understand how the unified pool, typed sandboxes, and pre-warmed server work in :doc:`../concepts/env_pool`.
- See how HTTP transport negotiates shared memory, TCP, and GPU channels in :doc:`../concepts/http_transport`.
- Register a custom out-of-tree environment or custom sandbox in :doc:`../extending/env_pool`.
