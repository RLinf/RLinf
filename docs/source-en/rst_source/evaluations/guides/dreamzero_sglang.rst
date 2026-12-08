DreamZero SGLang Evaluation
===========================

Overview
--------

Evaluate DreamZero on LIBERO through the RLinf SGLang embodied backend using an SGLang-native DreamZero Diffusers checkpoint.

Compared with the native evaluation path in :doc:`../../examples/embodied/sft_dreamzero`, this backend runs the DreamZero network in separate SGLang Diffusion server processes. RLinf launches one server per rollout GPU group (derived automatically from ``dp_size * tp_size * sp_degree * cfg_parallel_degree``), runs DreamZero observation transforms on CPU, sends requests over ``/v1/actions/generations``, and denormalizes the returned action chunks before stepping LIBERO.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Benchmark
      :text-align: center

      LIBERO-Spatial (``libero``)

   .. grid-item-card:: Models
      :text-align: center

      DreamZero WAN2.2-5B (SGLang backend)

   .. grid-item-card:: Config Dir
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: Related Training
      :text-align: center

      :doc:`DreamZero SFT <../../examples/embodied/sft_dreamzero>`

Setup and Run
-------------

DreamZero SGLang evaluation requires CUDA 13.0 or later and 1–8× 80 GB NVIDIA GPUs (scale GPUs per server with TP, SP, or CFG parallelism). See :doc:`Installation </rst_source/start/installation>` for regional mirror flags (``--use-mirror`` and ``HF_ENDPOINT``) and GitHub mirrors.

.. tab-set::

   .. tab-item:: DreamZero WAN2.2-5B

      **1. Install**

      Clone RLinf, install the LIBERO and DreamZero dependencies, and export ``DREAMZERO_PATH`` if ``RLinf/dreamzero`` is not already in the environment:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git ./RLinf-dreamzero && cd ./RLinf-dreamzero
         bash requirements/install.sh embodied --env libero --model dreamzero --venv .venv-dreamzero
         source .venv-dreamzero/bin/activate
         git clone https://github.com/RLinf/dreamzero.git ../dreamzero
         export DREAMZERO_PATH="$PWD/../dreamzero"

      DreamZero serving support is tracked in `sgl-project/sglang#30679 <https://github.com/sgl-project/sglang/pull/30679>`_. Install that branch with the ``diffusion`` extra:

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

      .. dropdown:: Generate custom ``metadata.json``

         The checkpoint includes ``experiment_cfg/metadata.json``. If you evaluate a checkpoint without metadata, generate it from the LIBERO dataset and pass ``rollout.model.metadata_json_path=./assets/metadata.json`` when launching:

         .. code-block:: bash

            python toolkits/lerobot/generate_dreamzero_metadata.py \
              --preset libero_sim \
              --dataset-root ./data/libero \
              --output-metadata ./assets/metadata.json

      **3. Evaluate**

      Launch evaluation from the repository root:

      .. code-block:: bash

         bash evaluations/run_eval.sh libero libero_spatial_dreamzero_eval_sglang \
           rollout.model.model_path=./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

Configuration Parameters
------------------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Field
     - Purpose
   * - ``rollout.rollout_backend: sglang``
     - Selects the SGLang rollout backend.
   * - ``rollout.sglang.serving_mode: embodied``
     - Selects embodied SGLang rollout.
   * - ``rollout.sglang.server.pipeline_config.default_num_inference_steps``
     - Number of DreamZero denoising steps executed on the server.
   * - ``rollout.sglang.server.pipeline_config.cfg_scale``
     - Classifier-free guidance scale for action inference.
   * - ``rollout.sglang.server.cfg_parallel_degree``
     - Splits positive and negative CFG branches across ranks when set to ``2``.
   * - ``rollout.sglang.server.tp_size``
     - Tensor-parallel size for the DreamZero DiT.
   * - ``rollout.sglang.server.sp_degree``
     - Sequence-parallel size for the DreamZero DiT attention sequence.
   * - ``rollout.model.model_path``
     - DreamZero Diffusers checkpoint directory loaded by SGLang.
   * - ``rollout.model.metadata_json_path``
     - Normalization statistics used before and after action inference.
   * - ``rollout.model.num_action_chunks``
     - Actions returned per request; ``env.eval.max_steps_per_rollout_epoch`` must be divisible by this value.
   * - ``session_server.generate_timeout_s``
     - Per-request HTTP timeout in seconds (default ``600`` in the example config).
   * - ``session_server.http_max_retries``
     - Retry count for failed evaluation HTTP requests (default ``5`` in the example config).

Parallel Overrides
------------------

CFG parallelism is optional; keep ``cfg_parallel_degree: 1`` to leave it disabled. RLinf derives GPUs per server instance automatically from ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` and splits your rollout GPUs across matching server instances. Omit ``rollout.sglang.server.num_gpus``, which is not a field in ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``.

For example, use two GPUs per server for SP with TP and CFG parallelism set to ``1``:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_dreamzero_eval_sglang \
     rollout.sglang.server.sp_degree=2 \
     rollout.model.model_path=./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

Results and Troubleshooting
---------------------------

Logs go to ``logs/<timestamp>-<config>/eval_embodiment.log``, reporting server startup, endpoint readiness, per-episode outcomes, and ``eval/success_once`` (see :doc:`../reference/results`). The config uses ``auto_reset: True`` and ordered reset states to cover the full suite with fewer parallel environments; see :ref:`LIBERO evaluation configuration <libero-eval-config>` for trajectory counting.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Symptom
     - Fix
   * - SGLang cannot find model components
     - Confirm ``rollout.model.model_path`` points to the downloaded Diffusers checkpoint directory.
   * - Metadata loading fails
     - Set ``rollout.model.metadata_json_path`` to a ``metadata.json`` generated for ``libero_sim``.
   * - Local HTTP requests hit a proxy
     - Export ``NO_PROXY=127.0.0.1,localhost`` before launching evaluation.
