Cosmos3 SGLang Evaluation
=========================

Overview
--------

Evaluate exported Cosmos3-Edge or Cosmos3-Nano ``model_diffusers`` directories on LIBERO-Spatial with the SGLang rollout backend (``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` and ``evaluations/libero/libero_spatial_cosmos3_nano_eval_sglang.yaml``), or evaluate Cosmos3-Nano with the Hugging Face rollout backend (``evaluations/libero/libero_spatial_cosmos3_nano_eval_hf.yaml``). With the SGLang backend, RLinf launches one SGLang server per GPU group across rollout GPUs and batches parallel environments sharing a task prompt; the Hugging Face backend runs in-process on rollout workers, and both return 7-D LIBERO action chunks.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Benchmark
      :text-align: center

      LIBERO-Spatial (``libero``)

   .. grid-item-card:: Models
      :text-align: center

      Cosmos3-Edge · Cosmos3-Nano

   .. grid-item-card:: Config Dir
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: Related Training
      :text-align: center

      :doc:`Cosmos3 SFT <../../examples/embodied/sft_cosmos3>` · :ref:`Diffusion-NFT <diffusion-nft-cosmos3>` · :ref:`DiffusionART <diffusion-art-cosmos3>`

Setup and Run
-------------

Evaluation uses 4–8× NVIDIA A800 / A100 80 GB GPUs and an exported ``model_diffusers`` directory (:ref:`Export Checkpoint <cosmos3-checkpoint-conversion>`); the Hugging Face tab also loads a local ``Wan2.2_VAE.pth`` file. Once local assets are prepared, evaluation runs offline because checkpoint export bundles the tokenizer and processor inside that directory. See :doc:`Installation </rst_source/start/installation>` for CLI setup, regional mirrors (``--use-mirror`` and ``HF_ENDPOINT``), and Docker Hub images.

.. tab-set::

   .. tab-item:: Cosmos3-Edge (SGLang)

      **1. Install**

      Create an evaluation-only ``.venv-sglang`` and clone ``cosmos-framework`` for the action statistics file (if you already built ``.venv-sglang`` in :ref:`Cosmos3-Edge Diffusion-NFT <cosmos3-sglang-install>`, activate it directly):

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate
         # Optional: uncomment to skip downloading Git LFS demo media (assets/, *.mp4, *.png) and keep LFS pointer files locally for a faster clone; evaluation only reads the JSON action stats
         # export GIT_LFS_SKIP_SMUDGE=1
         git clone https://github.com/NVIDIA/cosmos-framework.git ./.venv-sglang/cosmos-framework

      **2. Launch Evaluation**

      Run evaluation from the repository root, passing your local paths via Hydra CLI overrides (logs write under ``logs/<timestamp>-libero_spatial_cosmos3_edge_eval_sglang/``):

      .. code-block:: bash

         rlinf eval libero_spatial_cosmos3_edge_eval_sglang --venv .venv-sglang \
           rollout.model.model_path=./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers \
           rollout.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

   .. tab-item:: Cosmos3-Nano (SGLang)

      **1. Install**

      Create ``.venv-sglang`` and clone ``cosmos-framework`` for the action statistics file (if you already built ``.venv-sglang``, activate it directly with ``source .venv-sglang/bin/activate``):

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate
         # Optional: uncomment to skip downloading Git LFS demo media (assets/, *.mp4, *.png) and keep LFS pointer files locally for a faster clone; evaluation only reads the JSON action stats
         # export GIT_LFS_SKIP_SMUDGE=1
         git clone https://github.com/NVIDIA/cosmos-framework.git ./.venv-sglang/cosmos-framework

      **2. Launch Evaluation**

      Run evaluation from the repository root, passing your local paths via Hydra CLI overrides (logs and videos write under ``logs/<timestamp>-libero_spatial_cosmos3_nano_eval_sglang/``):

      .. code-block:: bash

         rlinf eval libero_spatial_cosmos3_nano_eval_sglang --venv .venv-sglang \
           rollout.model.model_path=./assets/cosmos3-nano-policy-liberoall-5k/model_diffusers \
           rollout.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

   .. tab-item:: Cosmos3-Nano (Hugging Face)

      **1. Install**

      Install the native Hugging Face Cosmos3 environment (if you already created ``.venv`` in :doc:`Cosmos3 SFT <../../examples/embodied/sft_cosmos3>`, skip installation and run ``source .venv/bin/activate``):

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model cosmos3 --env libero && source .venv/bin/activate

      **2. Download Wan 2.2 VAE**

      Download the Wan 2.2 VAE checkpoint:

      .. code-block:: bash

         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      **3. Launch Evaluation**

      Run evaluation from the repository root, passing your local paths via Hydra CLI overrides (logs and videos write under ``logs/<timestamp>-libero_spatial_cosmos3_nano_eval_hf/``):

      .. code-block:: bash

         rlinf eval libero_spatial_cosmos3_nano_eval_hf \
           rollout.model.model_path=./assets/cosmos3-nano-policy-liberoall-5k/model_diffusers \
           rollout.model.wan_vae_path=./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
           rollout.model.action_stats_path=./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

.. dropdown:: Key Configuration

   Common fields across the Cosmos3 LIBERO evaluation configs:

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - Field
        - Meaning
      * - ``rollout.model.model_path``
        - Exported ``model_diffusers`` directory containing ``model_index.json``.
      * - ``rollout.model.action_stats_path``
        - Action statistics file (``libero_native_frame_wise_relative_rot6d.json``), matching training.
      * - ``rollout.model.action_normalization``
        - Normalization mode (``quantile_rot``), matching training.
      * - ``rollout.model.num_action_chunks``
        - Actions returned per request (``16``); ``env.eval.max_steps_per_rollout_epoch`` must be divisible by this value.
      * - ``rollout.model.num_inference_steps`` / ``num_frames`` / ``size``
        - Diffusion denoising steps and video geometry; must match training.
      * - ``rollout.sglang.server.dp_size`` / ``tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
        - Per-server parallelism (SGLang tabs); RLinf automatically derives GPUs per server from their product and allocates servers across rollout GPUs.
      * - ``rollout.sglang.server.attention_backend``
        - Attention kernel (SGLang tabs; ``FA`` by default, switch to ``TORCH_SDPA`` if FlashAttention is unavailable).
      * - ``rollout.sglang.server.batching_max_size``
        - Maximum parallel environments sharing a task prompt batched into one request (SGLang tabs; ``8`` by default).
      * - ``rollout.pipeline_stage_num``
        - Pipeline stages overlapping environment stepping with rollout inference (``1`` in Edge SGLang and Nano Hugging Face eval, ``2`` in Nano SGLang eval).
      * - ``session_server.generate_timeout_s``
        - Per-request HTTP timeout in seconds (SGLang tabs; ``600``).
      * - ``env.eval.total_num_envs``
        - Total parallel environments across workers (default ``128``).

Results
-------

Held-out LIBERO-Spatial accuracy (500 ordered trajectories, ``eval/success_once``) using ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml``:

.. list-table::
   :header-rows: 1
   :widths: 34 34 16 16

   * - Checkpoint
     - Config
     - Trajectories
     - ``eval/success_once``
   * - Cosmos3-Edge (10k LIBERO-all SFT)
     - ``libero_spatial_cosmos3_edge_eval_sglang``
     - 500
     - 83.4%
   * - Cosmos3-Edge (50-step Diffusion-NFT EMA)
     - ``libero_spatial_cosmos3_edge_eval_sglang``
     - 500
     - **98.0%**

SGLang batching and pipeline throughput speedup for **Cosmos3-Nano** (``libero_spatial_cosmos3_nano_eval_sglang``) on 500 LIBERO-Spatial trajectories (128 parallel environments across 8× NVIDIA A800 80 GB GPUs):

.. list-table::
   :header-rows: 1
   :widths: 34 34 32

   * - ``batching_max_size``
     - ``pipeline_stage_num``
     - Relative Throughput
   * - 1
     - 16
     - 1.00×
   * - 2
     - 8
     - 1.73×
   * - 4
     - 4
     - 2.65×
   * - 8
     - 2
     - **3.33×**

Grouping parallel environments with identical prompts and overlapping CPU simulation stepping with GPU denoising preserves evaluation accuracy (with 32 parallel environments over 128 trajectories, ``batching_max_size: 8`` and ``pipeline_stage_num: 2`` reach **1.80×** relative throughput).

Set ``env.eval.video_cfg.save_video: true`` to save evaluation videos under ``<log_path>/video/eval``. See :ref:`LIBERO evaluation configuration <libero-eval-config>` for trajectory counting rules and :doc:`../reference/results` for metric definitions.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Symptom
     - Fix
   * - SGLang cannot find model components (SGLang tabs)
     - Confirm ``rollout.model.model_path`` points to the ``model_diffusers`` directory containing ``model_index.json``.
   * - Actions look wrong or success rate is near zero
     - Verify ``action_normalization`` (``quantile_rot``), ``action_stats_path``, ``num_inference_steps``, ``num_frames``, and ``size`` match training (and ``wan_vae_path`` for the Hugging Face tab).
   * - First batch hits an HTTP timeout (SGLang tabs)
     - Increase ``session_server.generate_timeout_s`` and ``session_server.http_max_retries``.
   * - Local requests are intercepted by a proxy (SGLang tabs)
     - Export ``NO_PROXY=127.0.0.1,localhost`` before launching.
   * - LIBERO rendering fails
     - ``rlinf eval`` uses EGL by default; on hosts without EGL, export ``MUJOCO_GL=osmesa`` and ``PYOPENGL_PLATFORM=osmesa``.
   * - GPUs remain occupied after an aborted run
     - Check ``nvidia-smi`` for leftover processes; on a dedicated host run ``ray stop`` (check ``ray status`` first on shared hosts because ``ray stop`` is machine-wide).

Related Docs
------------

- :doc:`Cosmos3 SFT </rst_source/examples/embodied/sft_cosmos3>` — train Cosmos3-Edge or Cosmos3-Nano SFT checkpoints and export a ``model_diffusers`` directory.
- :ref:`Cosmos3-Edge Diffusion-NFT <diffusion-nft-cosmos3>` — train Cosmos3-Edge with Diffusion-NFT and the SGLang rollout backend.
- :ref:`Cosmos3-Edge DiffusionART <diffusion-art-cosmos3>` — train Cosmos3-Edge with DiffusionART and the SGLang rollout backend.
- :doc:`LIBERO Evaluation </rst_source/evaluations/guides/libero>` — LIBERO suite coverage rules, LIBERO-PRO, and LIBERO-PLUS.
- :doc:`Evaluation Configuration </rst_source/evaluations/reference/configuration>` — reference for ``env.eval`` fields.
- :doc:`Evaluation Results </rst_source/evaluations/reference/results>` — evaluation metrics and video output layout.
