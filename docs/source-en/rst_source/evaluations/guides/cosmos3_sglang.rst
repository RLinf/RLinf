Cosmos3 SGLang Evaluation
=========================

Evaluate Cosmos3-Nano or Cosmos3-Edge on LIBERO with SGLang Diffusion as the inference backend. RLinf launches SGLang Diffusion server instances across your rollout GPUs according to your configured parallelism (DP, TP, SP, and CFG) and collects task-level LIBERO success rates.

Prerequisites and Setup
-----------------------

- **Hardware:** 1–8× 80 GB GPUs (1 GPU suffices for a quick check; the full LIBERO-Spatial example uses all available rollout GPUs).
- **Environment:** Follow :ref:`SGLang RL and Evaluation Environment <cosmos3-sglang-install>` in :doc:`Cosmos3 SFT and NFT Training </rst_source/examples/embodied/sft_cosmos3>` to create ``.venv-sglang`` with LIBERO, the Cosmos3 SGLang Diffusion runtime, and ``cosmos-framework`` (including ``libero_native_frame_wise_relative_rot6d.json``).
- **Checkpoint:** Export an RLinf SFT or Diffusion-NFT checkpoint to ``model_diffusers`` following :ref:`Export RLinf Checkpoints to Diffusers Format <cosmos3-checkpoint-conversion>`. Once exported, evaluation runs offline because the tokenizer and processor files live inside ``model_diffusers``.

In mainland China, append ``--use-mirror`` to ``install.sh`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``.

.. note::

   **Lightweight eval-only option:** if you only run SGLang evaluation without Cosmos3 actor training dependencies, omit ``--model cosmos3`` and run ``bash requirements/install.sh embodied --env libero --engine sglang --venv .venv-sglang`` (add ``--use-mirror`` in mainland China). This skips ``cosmos-framework``, so point ``action_stats_path`` at an existing ``.venv/cosmos-framework/...`` from SFT, or clone the repo manually:

   .. tab-set::

      .. tab-item:: Global

         .. code-block:: bash

            git clone https://github.com/NVIDIA/cosmos-framework.git ./cosmos-framework

      .. tab-item:: China Mirror

         .. code-block:: bash

            git clone https://gh-proxy.com/github.com/NVIDIA/cosmos-framework.git ./cosmos-framework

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

Launch evaluation from the repository root:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_cosmos3_edge_eval_sglang

Or pass the two paths directly as CLI overrides without editing the YAML:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_cosmos3_edge_eval_sglang \
     rollout.model.model_path=./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers \
     rollout.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

Cosmos3-Nano (LIBERO-Spatial)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``rollout.model.model_path`` and ``rollout.model.action_stats_path`` in ``evaluations/libero/libero_spatial_cosmos3_eval_sglang.yaml``, then launch:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_cosmos3_eval_sglang \
     rollout.model.model_path=./model_diffusers \
     rollout.model.action_stats_path=./libero_native_frame_wise_relative_rot6d.json \
     env.eval.total_num_envs=128

The default config is ``evaluations/libero/libero_spatial_cosmos3_eval_sglang.yaml`` (one SGLang server per GPU). Scale ``env.eval.total_num_envs`` with your GPU count and memory (for example, ``128`` on 8 GPUs). Evaluation runs offline because checkpoint conversion copies the tokenizer into ``model_diffusers/text_tokenizer/``.

.. note::

   To evaluate Cosmos3-Nano with native Hugging Face rollout instead of SGLang, activate ``.venv``, set the local model, VAE, and stats paths in ``evaluations/libero/libero_spatial_cosmos3_eval_hf.yaml``, and run ``bash evaluations/run_eval.sh libero libero_spatial_cosmos3_eval_hf``.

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
   * - ``session_server.generate_timeout_s``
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
     - Increase ``session_server.generate_timeout_s`` and ``session_server.http_max_retries``.
   * - Local requests are intercepted by a proxy
     - Export ``NO_PROXY=127.0.0.1,localhost`` before launching.
   * - LIBERO rendering fails
     - ``run_eval.sh`` uses EGL by default; on hosts without EGL, export ``MUJOCO_GL=osmesa`` and ``PYOPENGL_PLATFORM=osmesa``.
   * - GPUs remain occupied after an aborted run
     - Check ``nvidia-smi`` for leftover rollout worker or SGLang server processes; on a dedicated host, stop your Ray session with ``ray stop`` (check ``ray status`` first on shared machines because ``ray stop`` is machine-wide).

Related Docs
~~~~~~~~~~~~

- :doc:`Cosmos3 SFT and NFT Training </rst_source/examples/embodied/sft_cosmos3>` — run Cosmos3 SFT and Diffusion-NFT RL training before evaluation.
- :doc:`LIBERO Evaluation </rst_source/evaluations/guides/libero>` — full LIBERO test-set coverage rules, LIBERO-PRO, and LIBERO-PLUS.
- :doc:`Evaluation Configuration </rst_source/evaluations/reference/configuration>` — reference for ``env.eval`` and rollout evaluation fields.
- :doc:`Evaluation Results </rst_source/evaluations/reference/results>` — log layout, metrics summary, and video output.
- :doc:`Worker Placement Strategy </rst_source/concepts/placement>` — configure GPU allocation across env and rollout workers.
