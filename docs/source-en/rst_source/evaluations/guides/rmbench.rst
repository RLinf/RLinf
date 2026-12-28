RMBench Evaluation
==================

Overview
--------

Evaluate a fine-tuned π₀.₅ Short Memory checkpoint on bimanual Aloha manipulation tasks in `RMBench <https://rmbench.github.io/>`__, reporting task-level metrics such as ``eval/success_once`` (see :doc:`Short Memory <../../examples/embodied/pi0/short_memory>` for the history window design).

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Benchmark
      :text-align: center

      RMBench (bimanual Aloha)

   .. grid-item-card:: Models
      :text-align: center

      OpenPI π₀.₅ (Short Memory)

   .. grid-item-card:: Config Dir
      :text-align: center

      ``evaluations/rmbench/``

   .. grid-item-card:: Related Training
      :text-align: center

      :doc:`RMBench Training <../../examples/embodied/rmbench>`

**Prerequisites:** :doc:`Installation </rst_source/start/installation>` · 1 NVIDIA GPU (≥ 24 GB GPU memory) with CUDA toolkit installed to build CuRobo, plus ``rlinf-cli``, the ``.venv`` environment, RMBench checkout, SFT checkpoint, and ``norm_stats.json`` from :doc:`RMBench Training <../../examples/embodied/rmbench>`.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before downloading assets.

.. tab-set::

   .. tab-item:: NVIDIA CUDA
      :sync: cuda

      RLinf uses two virtual environments here: ``.venv`` runs OpenPI inference, while ``.rmbench-venv`` isolates the SAPIEN/CuRobo simulator worker launched through ``env.eval.init_params.sim_python`` and downloads the simulator assets.

      **1. Install the Simulator**

      From the RLinf root, install the RMBench simulator environment into ``.rmbench-venv``:

      .. code-block:: bash

         rlinf install embodied --env rmbench --venv .rmbench-venv

      **2. Download the Assets**

      Download the RMBench assets using ``.rmbench-venv`` in a subshell (keeping your current shell unchanged):

      .. code-block:: bash

         (export PATH="$PWD/.rmbench-venv/bin:$PATH" && cd RMBench && bash scripts/_download_assets.sh)

      **3. Run Evaluation**

      Launch ``rmbench_openpi_pi05_eval`` in ``.venv`` with your local paths via Hydra CLI overrides (defaults to ``observe_and_pickup`` on the ``seen`` instruction split across 100 expert-screened episodes).

      Replace ``<timestamp>`` and ``<N>`` with the SFT run directory and checkpoint step (for example, ``global_step_11642``), or append ``env.eval.rollout_epoch=1`` to run one episode first:

      .. code-block:: bash

         rlinf eval --venv .venv rmbench_openpi_pi05_eval \
           env.eval.init_params.rmbench_path="$PWD/RMBench" \
           env.eval.init_params.sim_python="$PWD/.rmbench-venv/bin/python" \
           rollout.model.model_path="$PWD/logs/<timestamp>-rmbench_sft_openpi_pi05/rmbench_pi05_short_memory_sft/checkpoints/global_step_<N>" \
           rollout.model.openpi_data.norm_stats_path="$PWD/rmbench_lerobot/norm_stats.json"

.. dropdown:: Task Step Limits (10 ``demo_clean`` Tasks)

   When switching tasks with ``env.eval.init_params.task_name=<task>``, set ``env.eval.max_episode_steps`` to the task limit in ``RMBench/env_cfg/task_config/_eval_step_limit.yml`` and round ``env.eval.max_steps_per_rollout_epoch`` up to a multiple of 32 (the OpenPI action chunk length):

   .. list-table::
      :header-rows: 1
      :widths: 36 32 32

      * - Task (``task_name``)
        - ``max_episode_steps``
        - ``max_steps_per_rollout_epoch``
      * - ``observe_and_pickup`` (default)
        - ``250``
        - ``256``
      * - ``put_back_block``
        - ``500``
        - ``512``
      * - ``swap_T``
        - ``600``
        - ``608``
      * - ``rearrange_blocks``
        - ``700``
        - ``704``
      * - ``battery_try``
        - ``1000``
        - ``1024``
      * - ``swap_blocks``
        - ``1000``
        - ``1024``
      * - ``cover_blocks``
        - ``1500``
        - ``1504``
      * - ``place_block_mat``
        - ``1500``
        - ``1504``
      * - ``press_button``
        - ``1500``
        - ``1504``
      * - ``blocks_ranking_try``
        - ``3500``
        - ``3520``

.. dropdown:: Optional Short Memory, Seed, and Video Overrides

   - **Current-frame checkpoint:** Append ``rollout.model.openpi.short_memory=false env.eval.short_memory=null``.
   - **Action sampling seed and history window:** OpenPI fixes action sampling with ``rollout.model.openpi.eval_seed`` (default ``100000``). With Short Memory enabled, the simulator records every control step (including steps inside a 32-step action chunk) and feeds eight frames spaced 53 steps apart at 15 Hz.
   - **Record videos:** Append ``env.eval.video_cfg.save_video=true`` to save MP4s under ``logs/<timestamp>-rmbench_openpi_pi05_eval/video/``.

Results and Troubleshooting
---------------------------

The terminal prints ``eval/success_once``; logs and videos go to ``logs/<timestamp>-rmbench_openpi_pi05_eval/`` (see :doc:`../reference/results` or view them with ``tensorboard --logdir ./logs``).

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - Fix
   * - CuRobo CUDA build fails during ``rlinf install``
     - Verify an NVIDIA GPU and matching CUDA toolkit (``nvcc``) are available before building ``.rmbench-venv``.
   * - Missing assets or wrong Python interpreter
     - Pass ``env.eval.init_params.rmbench_path="$PWD/RMBench"`` and ``env.eval.init_params.sim_python="$PWD/.rmbench-venv/bin/python"`` after running ``_download_assets.sh``.
   * - Startup error on ``max_steps_per_rollout_epoch`` or longer tasks stopping at 250 steps
     - Set ``env.eval.max_episode_steps`` to the task's limit in the table above (instead of the default ``250``) and set ``env.eval.max_steps_per_rollout_epoch`` to the rounded multiple of 32.
   * - Validation error on parallel envs or reset flags
     - Keep ``env.eval.total_num_envs=1``, ``env.eval.auto_reset=false``, and ``env.eval.ignore_terminations=false`` so seed screening stays deterministic.
