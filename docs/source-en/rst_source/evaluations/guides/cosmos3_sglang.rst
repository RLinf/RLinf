Cosmos3 SGLang Evaluation
=========================

Evaluate Cosmos3-Nano or Cosmos3-Edge on LIBERO with SGLang Diffusion as the inference backend. RLinf launches SGLang Diffusion server instances across your rollout GPUs according to your configured parallelism (DP, TP, SP, and CFG) and collects task-level LIBERO success rates.

**Workflow Outline**

1. **Install Environment** — set up ``.venv-sglang`` with LIBERO and the SGLang Diffusion runtime.
2. **Prepare and Convert Weights** — export an RLinf SFT or Diffusion-NFT checkpoint to ``model_diffusers``.
3. **Run Evaluation** — launch LIBERO-Spatial evaluation for Cosmos3-Edge or Cosmos3-Nano (LIBERO runs directly in the simulator and needs no training dataset).
4. **Evaluation Output and Results** — verify log milestones and inspect summary metrics.
5. **Configuration Parameters** — review model, SGLang parallelism, and LIBERO evaluation settings.
6. **Troubleshooting and Notes** — fix common runtime issues and find related docs.

Install Environment
-------------------

Install LIBERO, the SGLang 0.5.19 Diffusion runtime (with the pinned ``FxxxxU/sglang@cf565fa`` Cosmos3 extension), and ``cosmos-framework`` into ``.venv-sglang``:

.. code-block:: bash

   unset PYTHONPATH
   # Add --use-mirror in mainland China.
   bash requirements/install.sh embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang
   source .venv-sglang/bin/activate

This single environment supports both SGLang evaluation and Cosmos3-Edge Diffusion-NFT RL training, and includes the LIBERO action normalization file at ``.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json``.

.. note::

   **Lightweight eval-only option:** if you only run SGLang evaluation and do not need Cosmos3 actor training dependencies, omit ``--model cosmos3`` and run ``bash requirements/install.sh embodied --env libero --engine sglang --venv .venv-sglang``. Because this mode skips installing ``cosmos-framework``, supply ``libero_native_frame_wise_relative_rot6d.json`` separately—either point ``action_stats_path`` at an existing ``.venv/cosmos-framework/...`` from SFT, or clone ``cosmos-framework`` manually:

   .. code-block:: bash

      # Mainland China mirror: https://gh-proxy.com/github.com/NVIDIA/cosmos-framework.git
      git clone https://github.com/NVIDIA/cosmos-framework.git ./cosmos-framework

Prepare and Convert Weights
---------------------------

SGLang evaluation loads a Diffusers component directory (``model_diffusers``). If you do not already have the matching Diffusers base model on disk, download it first as the export template:

.. code-block:: bash

   # In mainland China: export HF_ENDPOINT=https://hf-mirror.com
   # Cosmos3-Edge template:
   hf download nvidia/Cosmos3-Edge \
     --revision 344d602b128d1bbdacb43b08d0a3626f46343e29 \
     --local-dir ./assets/Cosmos3-Edge
   # Or Cosmos3-Nano template:
   # hf download nvidia/Cosmos3-Nano --local-dir ./assets/Cosmos3-Nano

Export an RLinf SFT or Diffusion-NFT checkpoint into ``model_diffusers``:

.. code-block:: bash

   python -m toolkits.cosmos3.convert_checkpoint \
     --src ./logs/<timestamp>-libero_sft_cosmos3_edge/libero_sft_cosmos3_edge/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt \
     --base-model-path ./assets/Cosmos3-Edge \
     --out ./assets/cosmos3-edge-policy-liberoall-10k

Choose ``--src`` by training stage:

- **SFT checkpoint:** ``.../checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt``. Default exports online weights; pass ``--use-ema-weights`` to export SFT EMA weights instead.
- **Diffusion-NFT checkpoint:** ``.../checkpoints/global_step_<N>/actor/nft_rollout_state.pt`` (lagged NFT EMA weights used for rollout) or ``.../actor/model_state_dict/full_weights.pt`` (actor online weights). Omit ``--use-ema-weights`` for both files.

The target ``<out>/model_diffusers`` directory must not already exist and must lie outside ``--base-model-path``. Once exported, evaluation runs offline because the tokenizer and processor files live inside ``model_diffusers``.

Run Evaluation
--------------

Cosmos3-Edge (LIBERO-Spatial)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Activate ``.venv-sglang`` and set ``rollout.model.model_path`` and ``rollout.model.action_stats_path`` in ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml``:

.. code-block:: yaml

   rollout:
     model:
       model_path: ./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers
       action_stats_path: ./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

Launch evaluation from the repository root (you can also pass those two paths as CLI overrides):

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_cosmos3_edge_eval_sglang

Cosmos3-Nano (LIBERO-Spatial)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``rollout.model.model_path`` and ``rollout.model.action_stats_path`` in ``evaluations/libero/libero_spatial_cosmos3_eval_sglang.yaml``, then launch:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_cosmos3_eval_sglang

.. note::

   To evaluate Cosmos3-Nano with native Hugging Face rollout instead of SGLang, activate ``.venv``, set ``model_path``, ``wan_vae_path``, and ``action_stats_path`` in ``evaluations/libero/libero_spatial_cosmos3_eval_hf.yaml``, and run ``bash evaluations/run_eval.sh libero libero_spatial_cosmos3_eval_hf``.

Evaluation Output and Results
-----------------------------

Inspect ``logs/<timestamp>-<config>/eval_embodiment.log`` to confirm the run progresses through four milestones in order:

1. Server launch: ``Launching sglang server (version=..., server_type=embodied): ...``
2. Server readiness: ``sglang server ready at http://...``
3. Per-episode outcomes: ``[libero eval] task_id=.., trial_id=.., success=..``
4. Final summary table: ``eval/success_once``, ``eval/success_at_end``, and ``eval/num_trajectories`` (500 trajectories for a full LIBERO-Spatial pass)

To record evaluation videos, set ``env.eval.video_cfg.save_video: true`` in the YAML; RLinf writes them under ``<log_path>/video/eval``. See :ref:`libero-eval-config` for LIBERO trajectory counting rules and :doc:`../reference/results` for log formats.

Configuration Parameters
------------------------

Common model, SGLang parallelism, and LIBERO evaluation fields:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Parameter
     - Meaning
   * - ``rollout.model.model_path``
     - Exported ``model_diffusers`` directory containing ``model_index.json``.
   * - ``rollout.model.action_stats_path``
     - Quantile normalization JSON matching training (``*_rot6d.json``).
   * - ``rollout.model.action_normalization``
     - Normalization mode (``quantile_rot``); must match training.
   * - ``rollout.model.num_action_chunks``
     - Action steps returned per inference call (16); ``env.eval.max_steps_per_rollout_epoch`` must be divisible by this value.
   * - ``rollout.model.num_inference_steps`` / ``num_frames`` / ``size``
     - Diffusion denoising steps and video geometry; must match training.
   * - ``rollout.sglang.server.dp_size`` / ``tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
     - Per-server parallelism (DP, TP, SP, CFG). Omit ``rollout.sglang.server.num_gpus``; RLinf derives GPUs per server from ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` and allocates server instances automatically across rollout GPUs.
   * - ``rollout.sglang.server.attention_backend``
     - Server attention kernel (``FA`` in the example configs; set ``TORCH_SDPA`` if FlashAttention is unavailable).
   * - ``rollout.sglang.server.batching_max_size``
     - Maximum number of parallel envs sharing the same task instruction batched into one server inference request (8 in the example configs).
   * - ``rollout.sglang.http_timeout_s``
     - Per-request HTTP timeout in seconds (recommended ``600``).
   * - ``env.eval.total_num_envs``
     - Total parallel LIBERO envs across workers.

Troubleshooting and Notes
-------------------------

Common issues during Cosmos3 SGLang evaluation:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Symptom
     - Fix
   * - SGLang cannot find model components
     - Confirm ``rollout.model.model_path`` points to the ``model_diffusers`` directory containing ``model_index.json``.
   * - Actions look wrong or success rate is near zero
     - Verify ``action_normalization``, ``action_stats_path``, ``num_inference_steps``, ``num_frames``, and ``size`` match training.
   * - First batch hits an HTTP timeout
     - Increase ``rollout.sglang.http_timeout_s`` and ``rollout.sglang.http_max_retries``.
   * - Local requests are intercepted by a proxy
     - Export ``NO_PROXY=127.0.0.1,localhost`` before launching.
   * - LIBERO rendering fails
     - ``run_eval.sh`` uses EGL by default; on hosts without EGL, export ``MUJOCO_GL=osmesa`` and ``PYOPENGL_PLATFORM=osmesa``.
   * - GPUs remain occupied after an aborted run
     - Run ``ray stop --force`` and verify ``nvidia-smi`` shows no leftover rollout worker or server processes.

Related Docs
~~~~~~~~~~~~

- :doc:`Cosmos3 SFT and NFT Training </rst_source/examples/embodied/sft_cosmos3>` — run Cosmos3 SFT and Diffusion-NFT RL training before evaluation.
- :doc:`LIBERO Evaluation </rst_source/evaluations/guides/libero>` — full LIBERO test-set coverage rules, LIBERO-PRO, and LIBERO-PLUS.
- :doc:`Evaluation Configuration </rst_source/evaluations/reference/configuration>` — reference for ``env.eval`` and rollout evaluation fields.
- :doc:`Evaluation Results </rst_source/evaluations/reference/results>` — log layout, metrics summary, and video output.
- :doc:`Worker Placement Strategy </rst_source/concepts/placement>` — configure GPU allocation across env and rollout workers.
