OSWorld
=======

Train Qwen3.5-4B with asynchronous GRPO on OSWorld Ubuntu desktop tasks. RLinf runs the upstream OSWorld agent through the multimodal Session Server and manages Ubuntu KVM containers with the environment server.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      Qwen3.5-4B

   .. grid-item-card:: Algorithm
      :text-align: center

      GRPO (async)

   .. grid-item-card:: Task
      :text-align: center

      OSWorld (Ubuntu desktop GUI)

   .. grid-item-card:: Hardware
      :text-align: center

      8×A100-80GB (1 node) · 16×A100 + KVM hosts (2 nodes)

| **What you'll do:** install RLinf and an isolated OSWorld virtualenv → download ``Qwen3.5-4B`` and ``Ubuntu.qcow2`` → launch single-node or two-node async GRPO → track rewards and training metrics in TensorBoard.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · Linux host (or dedicated KVM host) with ``/dev/kvm`` and Docker.

Choose **Single Node** to run actor training, rollout, and local Ubuntu KVM containers on one 8-GPU host, or **Two Nodes** to split rollout (node 0) and training (node 1) across 16 GPUs while hosting Ubuntu KVM containers on dedicated KVM machines.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__; common config keys live in :doc:`Training configuration </rst_source/reference/configuration>`.

.. tab-set::

   .. tab-item:: Single Node (8×A100)

      **1. Install**

      Install RLinf with the agentic stack:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate

      From the repository root, clone `OSWorld <https://github.com/xlang-ai/OSWorld>`__ (verified with the upstream ``mm_agents/qwen`` agent on ``main``), create an isolated Python 3.10 virtualenv with RLinf and OSWorld's dependencies, and pull the Ubuntu KVM container image:

      .. code-block:: bash

         git clone https://github.com/xlang-ai/OSWorld.git ./OSWorld
         uv venv ./osworld-venv --python 3.10
         uv pip install --python ./osworld-venv/bin/python -e . --no-deps
         uv pip install --python ./osworld-venv/bin/python -r ./OSWorld/requirements.txt aiohttp msgpack pyyaml
         docker pull happysixd/osworld-docker:latest

      **2. Download**

      Download the Qwen3.5-4B weights and create ``./osworld_vm``, then download ``Ubuntu.qcow2`` from the `OSWorld repository <https://github.com/xlang-ai/OSWorld>`__ into ``./osworld_vm/Ubuntu.qcow2``:

      .. code-block:: bash

         hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B
         mkdir -p ./osworld_vm

      **3. Launch**

      Launch single-node 8×A100 async GRPO with ``examples/agent/osworld/config/train_qwen3_5_4b_osworld_async.yaml`` (actor CP=2 on GPUs 0–1, six SGLang rollout servers on GPUs 2–7):

      .. code-block:: bash

         rlinf train osworld/train_qwen3_5_4b_osworld_async \
           rollout.model.model_path=./Qwen3.5-4B \
           env.train.python=./osworld-venv/bin/python \
           'sandboxes.osworld_vm.volumes=["./osworld_vm/Ubuntu.qcow2:/System.qcow2:ro"]' \
           runner.output_dir=./results

      Once startup succeeds, the logs show all six SGLang workers passing initial weight validation, followed by per-episode turn counts, rewards, and training step progress.

   .. tab-item:: Two Nodes (External KVM Hosts)

      The two-node configuration sets ``cluster.num_nodes: 2`` (rollout and Session Server on node 0, actor DP=2 and CP=4 on node 1) and runs Ubuntu KVM containers on one or more dedicated KVM hosts. GPU nodes need neither Docker nor ``/dev/kvm``.

      **1. Install and Start the Environment Server (KVM Host)**

      On each KVM host, clone RLinf and `OSWorld <https://github.com/xlang-ai/OSWorld>`__, create the isolated OSWorld virtualenv, pull the Ubuntu KVM image, and place ``Ubuntu.qcow2`` at ``./osworld_vm/Ubuntu.qcow2``:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         git clone https://github.com/xlang-ai/OSWorld.git ./OSWorld
         uv venv ./osworld-venv --python 3.10
         uv pip install --python ./osworld-venv/bin/python -e . --no-deps
         uv pip install --python ./osworld-venv/bin/python -r ./OSWorld/requirements.txt aiohttp msgpack pyyaml
         docker pull happysixd/osworld-docker:latest
         mkdir -p ./osworld_vm

      Start the standalone environment server using ``examples/agent/osworld/config/osworld_env_server.yaml``:

      .. code-block:: bash

         ./osworld-venv/bin/rlinf env serve \
           --venv ./osworld-venv \
           --config examples/agent/osworld/config/osworld_env_server.yaml \
           --split train --host 0.0.0.0 --port 18080

      The server prints its listening URL on port ``18080`` once ready, while warming standby KVM containers in the background.

      **2. Install and Download (GPU Nodes)**

      On both GPU nodes, install RLinf's agentic stack and clone ``./OSWorld`` for task manifests and the upstream Qwen agent:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate
         git clone https://github.com/xlang-ai/OSWorld.git ./OSWorld

      Download the Qwen3.5-4B weights from the repository root:

      .. code-block:: bash

         hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B

      **3. Launch**

      Start the two-node Ray cluster with ``RLINF_NODE_RANK=0`` on node 0 and ``RLINF_NODE_RANK=1`` on node 1, keeping the model weights, ``./OSWorld``, and shared offload directory at the same paths on both GPU nodes. Then launch training pointing ``env.train.endpoint`` to your KVM host URLs:

      .. code-block:: bash

         rlinf train osworld/train_qwen3_5_4b_osworld_2node_async \
           rollout.model.model_path=./Qwen3.5-4B \
           'env.train.endpoint=["http://10.0.0.10:18080"]' \
           session_server.disk_offload.dir=/mnt/shared/rlinf_osworld_offload \
           runner.output_dir=./results

.. dropdown:: Advanced configuration and troubleshooting

   Common cluster tuning keys in ``train_qwen3_5_4b_osworld_async.yaml`` and ``osworld_env_server.yaml``:

   .. code-block:: yaml

      sandboxes:
        osworld_vm:
          enforce_resource_limits: false  # set false on DinD / rootless containers without delegated cgroup v2

      env:
        train:
          total_num_envs: 24
          warm_size: 8
          warm_concurrency: 8
          shared_url_cache_dir: ./osworld_url_cache  # optional local cache for task downloads

      agentloop:
        max_turns: 50       # maximum interaction turns per episode
        image_max: 20       # active screenshots kept before folding
        fold_size: 10       # oldest screenshots folded when image_max is reached
        enable_thinking: false

   - **Docker-in-Docker (DinD) cgroup errors** (``openat2 .../pids.max: no such file or directory``): set ``sandboxes.osworld_vm.enforce_resource_limits: false`` so QEMU enforces CPU and memory limits inside the VM instead of Docker cgroups.
   - **Proxy task failures or slow task downloads:** keep ``data.osworld.exclude_proxy: true`` for offline desktop tasks, set ``env.train.shared_url_cache_dir`` to a shared cache directory, and set ``NO_PROXY=127.0.0.1,localhost,::1`` when using an outbound proxy.
   - **VM slot saturation:** raise ``env.train.total_num_envs`` or ``agentloop.env_allocate_timeout_s`` so concurrent rollout groups match your KVM capacity.

Visualization and Results
-------------------------

Track rollout rewards, prefix continuity, and Megatron training metrics in TensorBoard (``tensorboard --logdir ./results``), or see :doc:`Training metrics </rst_source/reference/metrics>` for W&B/SwanLab setup and metric definitions. For background on the underlying runtime, see :doc:`Environment Server </rst_source/guides/env_server>`, :doc:`Session Server </rst_source/guides/session_server>`, and :doc:`Asynchronous Agentic RL </rst_source/guides/async_agentic>`.

The table below summarizes a 2-step quick check of ``Qwen3.5-4B`` on single-node 8×A100-80GB (12 Ubuntu KVM containers, ``max_turns=8``, ``rollout_batch_size=2``, ``group_size=4``).

.. list-table:: **Single-node 8×A100-80GB quick check (Qwen3.5-4B)**
   :header-rows: 1
   :widths: 36 22 22 20

   * - Metric
     - Step 0
     - Step 1
     - Notes
   * - ``train/actor/ratio`` / ``ratio_abs``
     - 0.9994 / 0.0081
     - 1.0002 / 0.0069
     - <1% logprob gap at 18K tokens
   * - ``train/actor/approx_kl``
     - 0.001394
     - 0.000297
     - Stable policy update
   * - ``rollout/reward_scores_traj``
     - 0.375
     - 0.500
     - Live Ubuntu KVM evaluator rewards
   * - ``rollout/max_total_length``
     - 18,532
     - 18,413
     - 1920×1080 PNG desktop turns
   * - ``rollout/session_server/prefix_rewritten``
     - 0
     - 0
     - No prefix rewrites or parse errors across 19 trajectories
   * - ``time/sync_weights``
     - 1.01 s
     - 0.88 s
     - Megatron to 6 SGLang workers
   * - ``time/training``
     - 494.1 s
     - 216.1 s
     - 8 trajectories per step (CP=2; step 0 includes compile)
