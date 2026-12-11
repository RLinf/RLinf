DreamZero SGLang Evaluation
===========================

Overview
--------

Evaluate a Diffusers-format DreamZero checkpoint on LIBERO-Spatial with the SGLang rollout backend (``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``). RLinf launches one SGLang server per GPU group across your rollout GPUs, transforms observations on CPU, and returns denormalized 16-step action chunks to LIBERO.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Benchmark
      :text-align: center

      LIBERO-Spatial (``libero``)

   .. grid-item-card:: Models
      :text-align: center

      DreamZero WAN2.2-5B (SGLang rollout)

   .. grid-item-card:: Config Dir
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: Related Training
      :text-align: center

      :doc:`DreamZero SFT <../../examples/embodied/sft_dreamzero>`

Setup and Run
-------------

DreamZero SGLang evaluation requires CUDA 13.0 or later and 1–8× NVIDIA 80 GB GPUs. See :doc:`Installation </rst_source/start/installation>` for ``rlinf-cli`` setup, regional mirror flags (``--use-mirror`` and ``HF_ENDPOINT``), and Docker Hub images.

.. tab-set::

   .. tab-item:: DreamZero WAN2.2-5B

      **1. Install**

      Install LIBERO and DreamZero dependencies (this also installs ``dreamzero0/dreamzero`` into ``.venv-dreamzero``):

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --env libero --model dreamzero --venv .venv-dreamzero && source .venv-dreamzero/bin/activate

      Install the SGLang branch tracking DreamZero serving (`sgl-project/sglang#30679 <https://github.com/sgl-project/sglang/pull/30679>`_) with the ``diffusion`` extra:

      .. code-block:: bash

         git clone https://github.com/sgl-project/sglang.git ../sglang-dreamzero
         git -C ../sglang-dreamzero fetch origin pull/30679/head:pr-30679
         git -C ../sglang-dreamzero checkout pr-30679
         uv pip install -e "../sglang-dreamzero/python[diffusion]"

      **2. Download Checkpoint**

      Download `RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers <https://huggingface.co/RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers>`_:

      .. code-block:: bash

         hf download RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers \
           --local-dir ./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

      **3. Launch Evaluation**

      Run evaluation from the repository root, passing your local checkpoint directory via Hydra CLI override (logs and videos write under ``logs/<timestamp>-libero_spatial_dreamzero_eval_sglang/``):

      .. code-block:: bash

         rlinf eval libero_spatial_dreamzero_eval_sglang --venv .venv-dreamzero \
           rollout.model.model_path=./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

.. dropdown:: Generate Custom ``metadata.json``

   The published checkpoint includes ``experiment_cfg/metadata.json``. If your checkpoint omits it, generate one from the LIBERO dataset and set ``rollout.model.metadata_json_path: ./assets/metadata.json`` in ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml`` (or pass ``rollout.model.metadata_json_path=./assets/metadata.json`` to ``rlinf eval``):

   .. code-block:: bash

      python toolkits/lerobot/generate_dreamzero_metadata.py \
        --preset libero_sim \
        --dataset-root ./data/libero \
        --output-metadata ./assets/metadata.json

.. dropdown:: Key Configuration and Parallel Settings

   Common fields in ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``:

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - Field
        - Meaning
      * - ``rollout.rollout_backend`` / ``rollout.sglang.serving_mode``
        - Keep ``sglang`` and ``embodied`` to run the SGLang rollout backend.
      * - ``rollout.sglang.server.pipeline_config.default_num_inference_steps``
        - DreamZero denoising steps on the SGLang server (default ``16``).
      * - ``rollout.sglang.server.pipeline_config.cfg_scale``
        - Classifier-free guidance scale (default ``5.0``).
      * - ``rollout.sglang.server.tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
        - Per-server tensor, sequence, and CFG parallelism; RLinf automatically derives GPUs per server from ``dp_size * tp_size * sp_degree * cfg_parallel_degree``.
      * - ``rollout.model.model_path``
        - DreamZero Diffusers checkpoint directory loaded by SGLang.
      * - ``rollout.model.metadata_json_path``
        - Normalization statistics JSON used before and after action inference.
      * - ``rollout.model.num_action_chunks``
        - Actions returned per request (``16``); ``env.eval.max_steps_per_rollout_epoch`` must be divisible by this value.
      * - ``session_server.generate_timeout_s`` / ``http_max_retries``
        - Per-request HTTP timeout in seconds (``600``) and evaluation retry count (``5``).

   For example, to run 2-GPU sequence parallelism per SGLang server (with TP and CFG at ``1``), pass the Hydra CLI override:

   .. code-block:: bash

      rlinf eval libero_spatial_dreamzero_eval_sglang --venv .venv-dreamzero \
        rollout.sglang.server.sp_degree=2 \
        rollout.model.model_path=./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

Results
-------

Reference LIBERO-Spatial result for `RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers <https://huggingface.co/RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers>`_ (converted from the 18,000-step SFT checkpoint; full step 3,000–21,000 progression in :doc:`DreamZero SFT <../../examples/embodied/sft_dreamzero>`):

.. list-table::
   :header-rows: 1
   :widths: 32 32 18 18

   * - Checkpoint
     - Config
     - Trajectories
     - ``eval/success_once``
   * - DreamZero WAN2.2-5B (18k LIBERO SFT)
     - ``libero_spatial_dreamzero_eval_sglang``
     - 512 (``total_num_envs: 128``)
     - **96.68%**

To accelerate evaluation across 128 parallel environments, each SGLang server compiles DiT components (``dreamzero_compile_components: true``), reuses per-environment KV caches across steps within an episode (``dreamzero_max_sessions: 128``), and supports multi-GPU scaling through ``tp_size``, ``sp_degree``, or ``cfg_parallel_degree``.

The config uses ``auto_reset: True`` and ordered reset states (``max_steps_per_rollout_epoch: 1920``) to cover the full 500-state suite in one epoch. See :ref:`LIBERO evaluation configuration <libero-eval-config>` for trajectory counting rules and :doc:`../reference/results` for metric definitions.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Symptom
     - Fix
   * - SGLang cannot find model components
     - Confirm ``rollout.model.model_path`` points to the downloaded Diffusers checkpoint directory.
   * - Metadata loading fails
     - Set ``rollout.model.metadata_json_path`` to a ``metadata.json`` generated with ``--preset libero_sim``.
   * - Local HTTP requests hit a proxy
     - Export ``NO_PROXY=127.0.0.1,localhost`` before launching evaluation.

Related Docs
------------

- :doc:`DreamZero SFT </rst_source/examples/embodied/sft_dreamzero>` — train DreamZero on LIBERO and inspect checkpoint progression across training steps.
- :doc:`LIBERO Evaluation </rst_source/evaluations/guides/libero>` — LIBERO suite coverage rules and native evaluation configs.
- :doc:`Evaluation Results </rst_source/evaluations/reference/results>` — evaluation metrics and video output layout.
