RPent R1 Embodied Agent RL
==========================

Train multi-turn vision-language robot manipulation agents with RLinf's
collocated async GRPO pipeline and `RPent <https://github.com/RLinf/RPent>`__'s
R1 episode runtime. RPent handles task prompts, context compaction, tool
validation, and single-instance simulator serving, while RLinf handles OpenAI
session token/logprob assembly, active-episode scheduling, and policy updates.

.. note::

   This recipe connects to externally launched ``rpent-r1 serve`` HTTP
   simulator endpoints. Unified cluster hosting and simulator GPU management
   via :doc:`environment servers </rst_source/concepts/env_server>` will plug
   into the same runtime in a follow-up update.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      Qwen3.5-4B · Qwen3.8-27B

   .. grid-item-card:: Algorithm
      :text-align: center

      Collocated Async GRPO · TIS / IcePop

   .. grid-item-card:: Environment
      :text-align: center

      RPent R1 simulators (LIBERO, RoboTwin, etc.)

   .. grid-item-card:: Hardware
      :text-align: center

      4 GPUs (single-env) · 64–128 GPUs (multi-env)

| **What you'll do:** install RLinf and RPent → start simulator endpoints → prepare JSONL task manifests and model weights → launch training → inspect metrics in TensorBoard.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · :doc:`Async Agentic RL </rst_source/guides/async_agentic>` · :doc:`Session Server </rst_source/guides/session_server>`.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and export
``HF_ENDPOINT=https://hf-mirror.com`` before downloading checkpoints. Common
config fields live in :doc:`Training configuration
</rst_source/reference/configuration>`.

.. tab-set::

   .. tab-item:: Single-Environment (4 GPUs)

      **1. Install**

      Install RLinf's agentic dependencies and HTTP/OpenAI client packages in
      your training environment, and install the ``rpent`` package (plus your
      target simulator, such as LIBERO) following the `RPent repository
      <https://github.com/RLinf/RPent>`__:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic --model megatron && source .venv/bin/activate
         uv pip install httpx openai

      **2. Start simulator endpoints**

      Launch one or more ``rpent-r1 serve`` processes in the simulator
      environment and confirm that ``/health`` returns a healthy status and
      positive capacity:

      .. code-block:: bash

         rpent-r1 serve --robot libero --host 0.0.0.0 --port 28561
         curl http://127.0.0.1:28561/health

      Each process handles one active episode at a time. To scale concurrency
      before cluster-managed hosting lands, launch additional processes on
      distinct ports and pass them as a list or comma-separated string in
      ``env.rpent.libero.endpoints``.

      **3. Prepare data and weights**

      Each line of the training JSONL file holds a prompt string and a
      JSON-encoded task manifest specifying the environment name and task
      arguments (suite, task index, and seed). Export your local paths:

      .. code-block:: bash

         export RPENT_MODEL_PATH=./models/Qwen3.5-4B-SFT
         export RPENT_DATA_ROOT=./rpent_data
         export LIBERO_POOL_URL=http://127.0.0.1:28561

      **4. Launch training**

      Launch 4-GPU LIBERO training with
      ``examples/agent/rpent/config/train_qwen3.5_4b_rpent_libero.yaml`` (for a
      single-slot quick check, lower the batch size and episode quotas in the
      YAML):

      .. code-block:: bash

         rlinf train rpent/train_qwen3.5_4b_rpent_libero \
           runner.output_dir=./results

      Supply at least ``sampling_episodes`` healthy simulator slots across
      ``env.rpent.libero.endpoints``. Startup probes every configured
      ``/health`` endpoint and fails fast if healthy capacity is below demand.

   .. tab-item:: Multi-Environment (64–128 GPUs)

      **1. Install**

      Install the same RLinf agentic stack on training nodes and deploy RPent
      simulator pools for each target environment on dedicated simulator hosts:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic --model megatron && source .venv/bin/activate
         uv pip install httpx openai

      **2. Configure simulator pools and paths**

      Point the training nodes to your checkpoint, dataset root, and per-pool
      simulator URLs:

      .. code-block:: bash

         export RPENT_MODEL_PATH=./models/Qwen3.8-27B
         export RPENT_DATA_ROOT=./rpent_data
         export RPENT_ENV_HOST=127.0.0.1

      **3. Launch Stage 1 or Stage 2 training**

      Stage 1 requires **8 nodes (64 RL GPUs, ``cluster.num_nodes=8``)** plus
      external simulator hosts; Stage 2 requires **16 nodes (128 RL GPUs,
      ``cluster.num_nodes=16``)** (see :doc:`Multi-Node Training
      </rst_source/guides/multi_node>`). Launch Stage 1 with inference-only MTP
      enabled:

      .. code-block:: bash

         rlinf train rpent/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu \
           runner.output_dir=./results

.. dropdown:: Reference configs and key knobs

   Four reference configs live under ``examples/agent/rpent/config/``:

   .. list-table::
      :header-rows: 1
      :widths: 38 18 44

      * - Config
        - Scale
        - Purpose
      * - ``train_qwen3.5_4b_rpent_libero.yaml``
        - 4 GPUs (1 env)
        - Minimal single-environment collocated async GRPO + TIS/IcePop
      * - ``train_qwen3.5_4b_rpent_libero_robotwin.yaml``
        - 4 GPUs (2 envs)
        - Two-environment mixture verifying per-task floors, caps, and routing
      * - ``train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu.yaml``
        - 64 RL GPUs (5 envs)
        - Stage 1 5-environment mixture with inference-only MTP
      * - ``train_qwen3.8_27b_rpent_async_grpo_stage2_7env_128gpu.yaml``
        - 128 RL GPUs (7 envs)
        - Stage 2 7-environment mixture with adaptive difficulty sampling

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - Config group
        - Purpose
      * - ``env.rpent.<name>``
        - Simulator endpoint list, JSONL dataset paths, episode quotas, and optional per-environment step or image overrides.
      * - ``agentloop.history_compaction``
        - Context window, token cap, and retained turn/image counts passed to RPent compaction. Pair with ``session_server.strict_chat_prefix: true``.
      * - ``agentloop.*_penalty``
        - Reward shaping for truncated responses, protocol violations, long turns, and process-reward environments.
      * - ``rpent_algo=bypass``
        - Hydra override group disabling logprob recomputation and TIS for lightweight debugging (default is ``rpent_algo=tis``).

Visualization and Results
-------------------------

Track training logs and TensorBoard curves, or see :doc:`Training metrics
</rst_source/reference/metrics>` for W&B/SwanLab setup:

.. code-block:: bash

   tensorboard --logdir ./results

Verify end-to-end training health across three metric groups:

- **Task quality:** overall and per-environment success rate, mean shaped
  reward, and unpenalized task reward under the ``rpent/`` prefix.
- **Episode health:** average turns per episode, response truncation rate,
  protocol error rate, and invalid-tool episode rate under ``rpent/``.
- **Scheduling and prefix reuse:** active episode counts and admission waits
  under ``rollout/buffer/``, plus prefix reuse and history-change counters
  under ``session_server/``.
