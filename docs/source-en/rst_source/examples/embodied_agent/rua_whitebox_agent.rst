RUA White-Box Agent (Qwen3.8-27B)
=================================

This recipe trains ``Qwen3.8-27B`` as a **RUA (Robot-Use Agent) white-box agent** across LIBERO and dual-arm RoboDojo using RLinf's :doc:`embodied agent <index>` architecture. Unlike opaque end-to-end action heads, the white-box agent reads multi-view camera frames with coordinate rulers, rounded base-frame arm state, and structured execution feedback, reasons explicitly inside ``<think>``, and invokes transparent JSON perception and closed-loop motion tools through the environment server.

Overview
--------

Train a reasoning VLM end-to-end on multi-turn tabletop manipulation tasks with sparse 0/1 outcome rewards, length-regularized GRPO, and closed-loop multi-environment batch quotas.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Environments
      :text-align: center

      LIBERO (``libero_gso``, ``libero_all``) · RoboDojo (ARX X5)

   .. grid-item-card:: Algorithms
      :text-align: center

      GRPO (``grpo_dynamic`` + ``reinforce``) · DAPO filtering · Score centering

   .. grid-item-card:: Tasks
      :text-align: center

      Multi-turn single-arm & dual-arm manipulation

   .. grid-item-card:: Hardware
      :text-align: center

      1 node (8 × B300) · 2 nodes (16 × 80 GB+ GPU)

| **You'll do:** install → download ``Qwen3.8-27B`` → start Ray (multi-node) → launch → watch ``rollout/episode_success``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · :doc:`Multi-node Ray cluster </rst_source/guides/multi_node>` (for multi-node configs) · shared storage visible from every node.

In each episode, the agent observes camera frames overlaid with normalized 0–1000 border coordinate rulers, rounded base-frame arm coordinates, and structured execution feedback. It writes a chain of thought inside ``<think>`` and emits one JSON tool call per turn—either a zero-step 3D depth query or a closed-loop motion command. The environment server runs closed-loop control until the target is reached, the arm stalls, the task succeeds, or the native step budget runs out, then appends the new observation (masked out from the policy loss) until completion.

For the disaggregated rollout and training data plane behind this recipe, see :doc:`../../concepts/session_server_architecture` and :doc:`index`.

Tasks
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 16 24 32 28

   * - Environment
     - Task / Suite
     - Config
     - Focus
   * - LIBERO
     - ``libero_gso`` (Goal, Spatial, Object; 30 tasks)
     - ``libero_gso_grpo_qwen3_8_sglang.yaml``
     - Stage 1 2-node default (16 GPUs: 8 actor + 8 TP8 rollout, 16 groups/step, 80k budget, top-K score centering)
   * - LIBERO
     - ``libero_gso`` (Goal, Spatial, Object; 30 tasks)
     - ``libero_gso_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - Stage 1 single-node 8 × B300 setup (4 actor + 4 rollout GPUs / 2 TP2 replicas with 3-step NEXTN MTP, 16 groups/step)
   * - LIBERO
     - ``libero_all`` (Goal, Spatial, Object, Long; 40 tasks)
     - ``libero_all_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - Stage 2 single-node 8 × B300 curriculum initialized from Stage 1 HF weights (``lr: 5e-7``, ``clip_grad: 0.5``, ``max_turns: 100``)
   * - LIBERO + RoboDojo
     - ``libero_all`` (40 tasks) + ``general_pickup``, ``align_blocks``
     - ``libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - Stage 3 single-node 8 × B300 multi-embodiment RL (4 actor + 2 SGLang TP1 + 2 RoboDojo Isaac Sim GPUs, closed-loop 1:1 ``task_quotas``)

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Description
   * - Observation
     - Multi-view 512x512 RGB frames (LIBERO: 180-degree rotated ``[agentview]`` and ``[wrist]``; RoboDojo ARX X5: ``[head]``, ``[left_wrist]``, ``[right_wrist]``) with optional ``0..1000`` coordinate rulers, plus rounded base-frame arm pose (cm and rad), gripper width, and structured execution feedback (``outcome``, ``actual_delta_cm``, ``gripper_status``, ``budget_left_pct``).
   * - Tools and actions
     - One fenced ``json`` block containing a single tool call: zero-step depth query ``pixel_to_3d`` (1–4 normalized image points projected via calibrated RGB-D depth into robot base cm), optional ``zoom_crop``, or closed-loop motion commands ``move_to``, ``move_delta``, and ``set_gripper`` (``open`` / ``close``, with per-arm ``left`` / ``right`` / ``both`` support on dual-arm RoboDojo). Invalid format replies receive an error message up to ``max_format_errors_per_episode`` before ending with reward ``0.0``.
   * - Reward
     - Failed episodes stay strictly ``0.0`` (preserving DAPO equal-reward group filtering; optional ``dense_reward_weight`` supports staged milestone shaping bounded below full success). Successful episodes receive ``1.0`` minus a bounded linear length penalty above ``length_target_tokens`` (``length_penalty_alpha: 0.15``), combined with ``grpo_std_floor: 0.25`` and ``seq-mean-token-mean`` loss aggregation.
   * - Prompt
     - Embodiment-specific system prompt defining the coordinate frame, camera orientation, ruler convention, and tool schema, followed by incremental per-turn observation JSON and tagged camera frames (or text-only query replies). Left and right directions in LIBERO instructions are mirrored to match the rotated cameras.

Setup and Run
-------------

.. include:: ../embodied/_setup_common.rst

For the 2-node default config, start a multi-node Ray cluster first and export a unique ``RLINF_NODE_RANK`` on each node (``0`` on the head node, ``1`` on the worker node) before ``ray start``. Single-node 8 × B300 configs start a local Ray instance automatically.

.. tab-set::

   .. tab-item:: Stage 1 (LIBERO-GSO)
      :sync: stage1

      **1. Install**

      Install the embodied Qwen3.8 environment with LIBERO and SGLang ``0.5.22`` (CUDA 13 wheels), and activate it on every node:

      .. code-block:: bash

         pip install rlinf-cli
         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         rlinf install embodied --model qwen3_8 --env libero && source .venv/bin/activate

      **2. Download**

      Download ``Qwen/Qwen3.8-27B`` into shared storage visible from every node (the launch script runs with ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1``):

      .. code-block:: bash

         hf download Qwen/Qwen3.8-27B --local-dir ./Qwen3.8-27B

      **3. Launch**

      .. list-table::
         :header-rows: 1
         :widths: 28 40 32

         * - Setting
           - Config (``examples/embodiment/config/``)
           - Notes
         * - 2-node default (16 GPUs)
           - ``libero_gso_grpo_qwen3_8_sglang.yaml``
           - ``cluster.num_nodes: 2``, 8 actor + 8 TP8 rollout GPUs, 16 groups/step, 80k budget
         * - 1-node 8 × B300 (275 GB)
           - ``libero_gso_grpo_qwen3_8_sglang_b300_8gpu.yaml``
           - ``cluster.num_nodes: 1``, 4 actor + 4 rollout GPUs (2 TP2 replicas + NEXTN MTP), 16 groups/step

      Launch the 1-node 8 × B300 Stage 1 run with your local model path:

      .. code-block:: bash

         MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
           rlinf train libero_gso_grpo_qwen3_8_sglang_b300_8gpu \
           actor.model.model_path=$PWD/Qwen3.8-27B \
           rollout.model.model_path=$PWD/Qwen3.8-27B \
           actor.tokenizer.tokenizer_model=$PWD/Qwen3.8-27B

      Or launch the 2-node (16-GPU) default config from the head node:

      .. code-block:: bash

         rlinf train libero_gso_grpo_qwen3_8_sglang \
           actor.model.model_path=$PWD/Qwen3.8-27B \
           rollout.model.model_path=$PWD/Qwen3.8-27B \
           actor.tokenizer.tokenizer_model=$PWD/Qwen3.8-27B

      .. dropdown:: Advanced configuration (optional)

         Edit these YAML keys when adapting placement, concurrency, tools, or memory headroom to your cluster:

         .. list-table::
            :header-rows: 1
            :widths: 24 38 38

            * - Area
              - Config Keys
              - Guidance
            * - Placement and length
              - ``cluster.num_nodes``, ``cluster.component_placement``, ``runner.max_steps``, ``runner.seq_length``
              - Keep ``actor`` and ``rollout`` on disjoint GPU ranks; assign ``reward`` to the same ranks as ``rollout``.
            * - Tools and feedback
              - ``tools.embodied_env.enable_depth_tools``, ``tools.embodied_env.overlay_coord_ruler``, ``agentloop.max_query_turns_per_episode``
              - Keep ``enable_depth_tools`` and ``overlay_coord_ruler`` enabled for RGB-D 3D grounding; adjust query caps for longer suites.
            * - Length control and GRPO
              - ``agentloop.length_penalty_alpha``, ``agentloop.length_target_tokens``, ``algorithm.grpo_std_floor``, ``algorithm.loss_agg_func``
              - Use ``seq-mean-token-mean`` with ``grpo_std_floor: 0.25`` so all-success groups do not amplify tiny length differences.
            * - Multi-env quotas
              - ``rollout_buffer.task_bucket_key``, ``rollout_buffer.task_quotas``
              - Set per-environment ``batch_groups``, ``max_inflight_groups``, ``max_ready_groups``, and optional ``min_batch_groups`` floors to prevent fast environments from starving slower simulators and to interleave batches evenly across actor DP ranks.
            * - Buffer and staleness
              - ``rollout_buffer.max_inflight_groups``, ``rollout_buffer.max_buffered_groups``, ``agentloop.max_actor_accept_staleness``
              - Keep engines saturated while bounding policy lag.
            * - Multimodal media cache & offload
              - ``session_server.use_media_urls``, ``rollout.sglang.mm_preprocess_cache_size_mb``, ``session_server.disk_offload``
              - Serve turn frames as content-addressed ``/media/<sha256>`` URLs with SGLang's multimodal preprocess cache, and configure ``session_server.disk_offload`` to spill oversized buffered blobs automatically.
            * - Filtering and score centering
              - ``algorithm.down_sampling.down_sampling_config.reject_equal_reward``, ``algorithm.score_centering``, ``session_server.topk_log_probs``
              - Drop zero-variance groups under DAPO; keep ``score_centering: True`` and ``topk_log_probs: 32`` enabled.

   .. tab-item:: Stage 2 (LIBERO-All)
      :sync: stage2

      **1. Export Stage 1 Weights**

      Export the best Stage 1 FSDP actor checkpoint to HuggingFace safetensors (for example ``./stage1_hf_ckpt``) so Stage 2 starts with fresh optimizer state and a lower learning rate.

      **2. Launch**

      .. list-table::
         :header-rows: 1
         :widths: 28 40 32

         * - Setting
           - Config (``examples/embodiment/config/``)
           - Notes
         * - 1-node 8 × B300 (LIBERO-All)
           - ``libero_all_grpo_qwen3_8_sglang_b300_8gpu.yaml``
           - 40 tasks (Goal + Spatial + Object + Long), ``lr: 5e-7``, ``clip_grad: 0.5``, ``max_turns: 100``, ``length_target_tokens: 16000``

      Launch Stage 2 on ``libero_all`` from the exported Stage 1 HF checkpoint:

      .. code-block:: bash

         MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
           rlinf train libero_all_grpo_qwen3_8_sglang_b300_8gpu \
           actor.model.model_path=$PWD/stage1_hf_ckpt \
           rollout.model.model_path=$PWD/stage1_hf_ckpt \
           actor.tokenizer.tokenizer_model=$PWD/stage1_hf_ckpt

   .. tab-item:: Stage 3 (LIBERO + RoboDojo)
      :sync: stage3

      **1. Export Stage 2 Weights & Prepare RoboDojo Environment**

      Export the Stage 2 FSDP actor checkpoint to HuggingFace safetensors (for example ``./stage2_hf_ckpt``) and install the isolated RoboDojo Isaac Sim environment (for example ``.venv-robodojo``).

      **2. Launch**

      Launch Stage 3 mixing ``libero_all`` and dual-arm ARX X5 RoboDojo tasks (``general_pickup``, ``align_blocks``) with closed-loop 1:1 ``task_quotas``:

      .. code-block:: bash

         MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
           ROBODOJO_ASSETS_ROOT=$PWD/robodojo_assets \
           ROBODOJO_SOURCE_ROOT=$PWD/RoboDojo \
           rlinf train libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu \
           envs.robodojo.cohort_python=$PWD/.venv-robodojo/bin/python \
           actor.model.model_path=$PWD/stage2_hf_ckpt \
           rollout.model.model_path=$PWD/stage2_hf_ckpt \
           actor.tokenizer.tokenizer_model=$PWD/stage2_hf_ckpt

Visualization and Results
-------------------------

Launch TensorBoard (``tensorboard --logdir logs/``; see :doc:`Training metrics <../../reference/metrics>`) to monitor training health:

- **Rollout quality:** ``rollout/episode_success``, ``rollout/libero/episode_success``, ``rollout/robodojo/episode_success``, and ``rollout/gen_tokens``.
- **Buffer and data plane:** ``rollout/buffer/dropped_equal_reward``, ``rollout/buffer/task/<env>/buffered``, and ``rollout/session_server/payload_queued_groups`` (a steady queued-group count near the buffer size confirms discarded multimodal groups free rollout-node memory promptly).
- **Optimization stability:** ``train/actor/grad_norm`` and ``train/actor/sc_train_head_mass``.

.. list-table::
   :header-rows: 1
   :widths: 34 24 42

   * - Config
     - Hardware
     - Verified Runtime Reference
   * - ``libero_gso_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 1 node (8 × 275 GB B300)
     - Stage 1 (Step 64, 50 trials/task): **53.93%** LIBERO-GSO ID (Goal 58.8%, Spatial 50.4%, Object 52.6%; 1,500 episodes) and **17.60%** zero-shot LIBERO-10 OOD (500 episodes), 44.85% LIBERO-All (base: 7.65%), 0.018 format errors/episode.
   * - ``libero_all_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 1 node (8 × 275 GB B300)
     - Stage 2 (Step 200, 2,000 episodes): **65.35%** LIBERO-All (Goal 74.0%, Spatial 87.0%, Object 73.6%, LIBERO-10 26.8%), **48.66%** LIBERO-Pro (4 perturbations, 3,200 episodes), **49.86%** LIBERO-Plus (7 perturbations, 2,800 episodes).
   * - ``libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 1 node (8 × 275 GB B300)
     - Stage 3 (Step 136): **84.8%** RoboDojo held-out ``layout_set=0`` macro avg (``general_pickup`` 84.6%, ``align_blocks`` 85.0%; base: 7.7%), **63.05%** LIBERO-All (37/40 solved tasks), **50.89%** LIBERO-Plus (+1.03 pp over Stage 2), and **18.0%** zero-shot RoboDojo unseen tasks (base: 4.7%).

Troubleshooting
---------------

**``InvalidAuthToken`` when a worker node joins Ray**
   On Ray 2.60+ without a shared cluster token, export ``RAY_AUTH_MODE=disabled`` on every node before running ``ray start``.

**Out of memory on actor GPUs**
   Keep ``actor.fsdp_config.enable_gradient_accumulation: False`` and ``actor.fsdp_config.gradient_checkpointing_use_reentrant: False`` so FSDP2 reduce-scatters gradients per layer instead of retaining full unsharded 27B gradients; lower ``actor.fsdp_config.activation_cpu_offload_gpu_limit_gb`` when training longer ``libero_all`` or 3-camera RoboDojo sequences.

**Rollout stalls before filling a batch**
   Increase ``rollout.sglang.max_mamba_cache_size`` if you raise ``rollout.max_running_requests`` or ``rollout_buffer.max_inflight_groups``, because active multi-turn trajectories hold recurrent-state slots across turns.

Next Steps
----------

- :doc:`../../concepts/session_server_architecture`: review the Session Server control-plane / data-plane architecture and multi-turn group lifecycle.
- :doc:`index`: browse embodied agent recipes and guidelines.
- :doc:`../../guides/async_agentic`: tune admission caps, staleness bounds, and weight-sync pause modes.
- :doc:`../../guides/session_server`: configure session servers, payload shards, disk offload, media URL caching, and router policies.
- :doc:`../../guides/multi_node`: set up multi-node Ray clusters and ``RLINF_NODE_RANK``.
- :doc:`../../reference/metrics`: inspect rollout, staleness, and actor training metrics.
