Quickstart
==========

Pick either the **Embodied AI** or **Agent & LLM** single-GPU track to install RLinf, run your first training job, and inspect the output metrics.

Setup and Run
-------------

.. tab-set::

   .. tab-item:: Embodied AI (ManiSkill3)
      :sync: embodied

      Runs PPO training on `ManiSkill3 <https://github.com/haosulab/ManiSkill>`__'s built-in ``PickCube-v1`` task (~4 GB VRAM on 1 GPU, no extra checkpoint or dataset downloads).

      1. Clone RLinf, install the ``rlinf`` CLI, and set up the ManiSkill3 virtual environment:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --env maniskill_libero

      2. Launch training (``rlinf`` automatically detects ``.venv`` and loads its environment):

      .. code-block:: bash

         rlinf train maniskill_ppo_mlp

   .. tab-item:: Agent & LLM (GRPO)
      :sync: agentic

      Runs single-GPU GRPO math reasoning training on ``DeepSeek-R1-Distill-Qwen-1.5B`` with SGLang and Megatron (config ``examples/reasoning/config/math/qwen2.5-1.5b-single-gpu.yaml``).

      1. Clone RLinf, install the ``rlinf`` CLI, and set up the Agent & LLM virtual environment:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic --engine sglang

      2. Download the model and dataset, then launch training:

      .. code-block:: bash

         source .venv/bin/activate   # activate .venv so hf is on PATH
         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir ./DeepSeek-R1-Distill-Qwen-1.5B
         hf download --repo-type dataset inclusionAI/AReaL-boba-Data --local-dir ./AReaL-boba-Data
         rlinf train qwen2.5-1.5b-single-gpu \
           rollout.model.model_path=./DeepSeek-R1-Distill-Qwen-1.5B \
           actor.tokenizer.tokenizer_model=./DeepSeek-R1-Distill-Qwen-1.5B \
           data.train_data_paths='["./AReaL-boba-Data/AReaL-boba-106k.jsonl"]' \
           data.val_data_paths='["./AReaL-boba-Data/AReaL-boba-106k.jsonl"]'

Need prebuilt Docker images, mainland China mirrors (``--use-mirror`` / ``HF_ENDPOINT``), other model or simulator stacks, or multi-GPU hardware specs? See :doc:`Installation & Hardware <installation>`. Run ``rlinf list`` to discover recipes, ``rlinf show <recipe>`` to inspect a config, and see :doc:`../reference/cli` and :doc:`../reference/configuration` for full CLI and YAML references.

.. dropdown:: Common Overrides and Operations (Optional)

   .. code-block:: bash

      # Check Python, GPUs, rendering libraries, Ray, and Hugging Face
      rlinf doctor

      # Validate a recipe and Hydra overrides without starting Ray
      rlinf train maniskill_ppo_mlp --check

      # Resume from a saved checkpoint directory
      rlinf train maniskill_ppo_mlp \
        runner.resume_dir=./logs/<run>/checkpoints/global_step_50

      # Pin a run to GPU 0
      rlinf train maniskill_ppo_mlp --placement 0

      # Clear a stale local Ray session (activate .venv first; check `ray status` on shared hosts)
      source .venv/bin/activate && ray stop

Results and Troubleshooting
---------------------------

Logs, TensorBoard events, and checkpoints are written to the configured output directory (``logs/<timestamp>-<config>/`` for embodied, ``../results/grpo-1.5b/`` for reasoning).

Activate the virtual environment (``rlinf use .venv`` or ``source .venv/bin/activate``) and start ``tensorboard --host 0.0.0.0 --logdir ./logs`` to inspect curves: watch ``rollout/env_info/return`` and ``rollout/env_info/success_once`` for embodied runs, or ``rollout/rewards`` and response length for Agent & LLM runs.

The embodied run prints a metric table at each step, and ``success_once`` climbs above ``0.90`` within a few hundred epochs:

.. code-block:: text

   ╭───────────────────────────────── Metric Table ─────────────────────────────────╮
   │ Global Step: 10/1000     │ Progress: ████░░░░░░░░░░░░ │ 1.0%                   │
   │ Elapsed: 00:51           │ ETA: 01:24:09              │ Step Time: 5.122s      │
   ├───────────────────────────────── Environment ──────────────────────────────────┤
   │ episode_len=50.0         │ num_trajectories=1024      │ return=7.187           │
   ├──────────────────────────────── Training/Actor ────────────────────────────────┤
   │ actor/policy_loss=-0.013 │ actor/clip_fraction=0.179  │ critic/value_loss=0.04 │
   ╰────────────────────────────────────────────────────────────────────────────────╯

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - Fix
   * - Out of GPU memory (OOM)
     - Lower ``actor.micro_batch_size`` and ``env.train.total_num_envs``; see :ref:`Out of Memory <faq-oom>`.
   * - EGL or Vulkan rendering error
     - Check graphics driver and EGL config in :ref:`Rendering Issues <faq-rendering>`.
   * - Stale Ray / NCCL error on rerun
     - Run ``ray stop`` before relaunching (:ref:`CUDA and Memory Issues <faq-cuda>`).

.. grid:: 1 3 3 3
   :gutter: 2

   .. grid-item-card:: Tour of RLinf
      :link: walkthrough
      :link-type: doc

      Visual tour of how RLinf runs, scales across GPUs, and organizes configs and tools.

   .. grid-item-card:: Embodied AI
      :link: ../examples/index
      :link-type: doc

      Explore OpenVLA, OpenPI, LIBERO, RoboTwin, SFT, and world models.

   .. grid-item-card:: Agent & LLM
      :link: ../examples/agentic/index
      :link-type: doc

      Explore Search-R1, WideSeek-R1, rStar2, AgentLightning, and math reasoning.
