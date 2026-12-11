Bench2Dex
=========

Run π₀.₅ policies with RLinf on `Bench2Dex <https://github.com/Bench2Dex/Bench2Dex>`__, an Isaac Sim benchmark for dexterous manipulation. Bench2Dex evaluates policies across four generalization channels (``none``, ``cov``, ``inv``, ``inv_cov``). This page walks through Task22 and Task64 as reference setups; other Bench2Dex scenes and robots use the same configuration keys.

Overview
--------

The policy consumes stereo and wrist RGB images together with proprioceptive joint positions to predict absolute joint targets.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      π₀.₅

   .. grid-item-card:: Algorithms
      :text-align: center

      PPO · Async PPO · GRPO

   .. grid-item-card:: Tasks
      :text-align: center

      Task22 · Task64

   .. grid-item-card:: Hardware
      :text-align: center

      NVIDIA GPUs

| **You'll do:** install deps → download assets, anchors & convert π₀.₅ weights → run PPO (Task22 warms up the critic first) → evaluate on four channels → monitor ``env/success_once`` and ``eval/success_once``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · NVIDIA GPUs (8 × 80 GB for Task22, 4 × 80 GB for Task64) · ~60 GB free disk space for Isaac Sim, Bench2Dex assets, and checkpoints.

Tasks, Observation, and Action
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reference recipes cover two bimanual dexterous tasks:

.. list-table::
   :header-rows: 1
   :widths: 34 38 28

   * - Scene
     - Robot
     - Action Dimension
   * - ``22_tool_box_loading``
     - ``multi_panda_with_orca``
     - 40
   * - ``64_sports_ball_cup_sort``
     - ``multi_panda_with_allegro``
     - 32

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Field
     - Specification
   * - Observation
     - Stereo and wrist RGB images plus active joint positions.
   * - Action
     - Absolute joint position targets matching the robot's active joints.
   * - Reward
     - Sparse 0/1 success reward.
   * - Prompt
     - Task instruction from the Bench2Dex scene definition.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: Task22 (Critic Warmup + PPO)
      :sync: bench2dex-task22

      Warms up the critic from the converted π₀.₅ weights, then runs synchronous PPO. Training and validation both replay one Task22 anchor in the fixed white-background scene on the ``none`` channel without scene randomization.

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env bench2dex
         source .venv/bin/activate

      Activating ``.venv`` automatically exports ``BENCH2DEX_PATH`` (the cloned Bench2Dex checkout) and the Isaac Sim EULA flags.

      **2. Download Assets, Anchors & Convert Weights**

      Download `Bench2Dex/Assets <https://huggingface.co/datasets/Bench2Dex/Assets>`__, Task22 anchors (HDF5 initial scene states) from `Bench2Dex/teleopdata <https://huggingface.co/datasets/Bench2Dex/teleopdata>`__, and the official π₀.₅ checkpoint from `Bench2Dex/policy_ckpt <https://huggingface.co/Bench2Dex/policy_ckpt>`__:

      .. code-block:: bash

         hf download Bench2Dex/Assets --repo-type dataset \
           --local-dir ./data/bench2dex/assets/dex2bench_dataset
         hf download Bench2Dex/teleopdata --repo-type dataset \
           --include "dataset/22_tool_box_loading/origin-generalization/**" \
           --local-dir ./data/bench2dex/teleopdata
         hf download Bench2Dex/policy_ckpt \
           --include "22/multi_panda_with_orca/pi05/pi05_base_dex2bench_full/22_pi05_256/2000/**" \
           --local-dir ./data/bench2dex/jax

      Export the local paths below and convert the checkpoint to PyTorch format. All Task22 configs read ``BENCH2DEX_ASSETS_PATH`` (the parent directory of ``dex2bench_dataset/``), ``BENCH2DEX_ANCHOR_DIR``, and ``BENCH2DEX_PI05_PATH``:

      .. code-block:: bash

         export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
         export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/22_tool_box_loading/origin-generalization"
         export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task22"
         CKPT_SRC=./data/bench2dex/jax/22/multi_panda_with_orca/pi05/pi05_base_dex2bench_full/22_pi05_256/2000
         JAX_PLATFORMS=cpu python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
           --input-model "$CKPT_SRC" --input-norm-stats "$CKPT_SRC/assets/dex2bench/norm_stats.json" \
           --output-model "$BENCH2DEX_PI05_PATH" \
           --output-norm-stats "$BENCH2DEX_PI05_PATH/assets/dex2bench/norm_stats.json" \
           --action-dim 40 --action-horizon 20 --max-token-len 280

      Conversion writes ``model.safetensors`` and ``assets/dex2bench/norm_stats.json`` under ``$BENCH2DEX_PI05_PATH``.

      **3. Launch Critic Warmup & PPO**

      Warm up the critic for 10 epochs (1,400 optimizer updates):

      .. code-block:: bash

         export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
         export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/22_tool_box_loading/origin-generalization"
         export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task22"
         bash examples/embodiment/run_embodiment.sh bench2dex_task22_critic_warmup_openpi_pi05 \
           runner.logger.log_path="$PWD/results/task22-warmup"

      Warmup writes TensorBoard logs and the step-10 checkpoint under ``./results/task22-warmup/``. After warmup completes, start PPO from the saved local ``full_weights.pt`` with a fresh optimizer:

      .. code-block:: bash

         export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
         export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/22_tool_box_loading/origin-generalization"
         export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task22"
         bash examples/embodiment/run_embodiment.sh bench2dex_task22_ppo_openpi_pi05 \
           runner.ckpt_path="$PWD/results/task22-warmup/bench2dex_task22_critic_warmup_openpi_pi05/checkpoints/global_step_10/actor/model_state_dict/full_weights.pt"

      PPO runs for 190 epochs, validating and saving a checkpoint every 10 epochs. Logs and checkpoints go to ``./logs/``; confirm ``env/success_once`` and ``eval/success_once`` update in TensorBoard.

      **4. Evaluate on Four Channels**

      Evaluate Task22 across all four generalization channels (8 GPUs, 32 episodes per channel):

      .. code-block:: bash

         export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
         export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/22_tool_box_loading/origin-generalization"
         export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task22"
         python -m evaluations.bench2dex.run_all_channels \
           bench2dex_task22_openpi_pi05_eval --output-root ./results/task22-eval \
           --gpu-id 0,1,2,3,4,5,6,7 --num-envs 32 --num-episodes 32

   .. tab-item:: Task64 (PPO)
      :sync: bench2dex-task64

      Trains π₀.₅ directly with synchronous PPO from the converted weights across 16 parallel environments, or evaluates a checkpoint across all four generalization channels.

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env bench2dex
         source .venv/bin/activate

      Activating ``.venv`` automatically exports ``BENCH2DEX_PATH`` (the cloned Bench2Dex checkout) and the Isaac Sim EULA flags.

      **2. Download Assets, Anchors & Convert Weights**

      Download `Bench2Dex/Assets <https://huggingface.co/datasets/Bench2Dex/Assets>`__, Task64 anchors (HDF5 initial scene states) from `Bench2Dex/teleopdata <https://huggingface.co/datasets/Bench2Dex/teleopdata>`__, and the Task64 π₀.₅ checkpoint from `Bench2Dex/policy_ckpt <https://huggingface.co/Bench2Dex/policy_ckpt>`__:

      .. code-block:: bash

         hf download Bench2Dex/Assets --repo-type dataset \
           --local-dir ./data/bench2dex/assets/dex2bench_dataset
         hf download Bench2Dex/teleopdata --repo-type dataset \
           --include "dataset/64_sports_ball_cup_sort/origin-generalization/**" \
           --local-dir ./data/bench2dex/teleopdata
         hf download Bench2Dex/policy_ckpt \
           --include "64/multi_panda_with_allegro/pi05/pi05_base_dex2bench_full/64_pi05_256/2000/**" \
           --local-dir ./data/bench2dex/jax

      Export the local paths below and convert the checkpoint to PyTorch format. All Task64 configs read ``BENCH2DEX_ASSETS_PATH`` (the parent directory of ``dex2bench_dataset/``) and ``BENCH2DEX_PI05_PATH``; in-training validation (``env.eval``) and four-channel evaluation also read ``BENCH2DEX_ANCHOR_DIR``:

      .. code-block:: bash

         export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
         export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/64_sports_ball_cup_sort/origin-generalization"
         export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task64"
         CKPT_SRC=./data/bench2dex/jax/64/multi_panda_with_allegro/pi05/pi05_base_dex2bench_full/64_pi05_256/2000
         JAX_PLATFORMS=cpu python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
           --input-model "$CKPT_SRC" --input-norm-stats "$CKPT_SRC/assets/dex2bench/norm_stats.json" \
           --output-model "$BENCH2DEX_PI05_PATH" \
           --output-norm-stats "$BENCH2DEX_PI05_PATH/assets/dex2bench/norm_stats.json" \
           --action-dim 32 --action-horizon 20 --max-token-len 280

      Conversion writes ``model.safetensors`` and ``assets/dex2bench/norm_stats.json`` under ``$BENCH2DEX_PI05_PATH``.

      **3. Launch PPO**

      .. code-block:: bash

         export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
         export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/64_sports_ball_cup_sort/origin-generalization"
         export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task64"
         bash examples/embodiment/run_embodiment.sh bench2dex_task64_ppo_openpi_pi05 \
           runner.logger.log_path="$PWD/results/task64-ppo"

      PPO writes TensorBoard logs and checkpoints under ``./results/task64-ppo/`` (model weights at ``./results/task64-ppo/bench2dex_task64_ppo_openpi_pi05/checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt``); confirm rollouts start and ``env/success_once`` updates in TensorBoard.

      **4. Evaluate on Four Channels**

      Evaluate Task64 across all four channels on 4 GPUs with 16 parallel environments and 50 episodes per channel:

      .. code-block:: bash

         export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
         export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/64_sports_ball_cup_sort/origin-generalization"
         export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task64"
         python -m evaluations.bench2dex.run_all_channels \
           bench2dex_task64_openpi_pi05_eval --output-root ./results/task64-eval \
           --gpu-id 0,1,2,3 --num-envs 16 --num-episodes 50

Evaluating the converted base checkpoint needs no model overrides. Because an RL training checkpoint (``full_weights.pt``) does not bundle normalization statistics, pass both the checkpoint path and the base ``norm_stats.json`` as shown below, either to ``run_all_channels`` or to ``evaluations/run_eval.sh`` for a single channel:

.. code-block:: bash

   export BENCH2DEX_ASSETS_PATH="$PWD/data/bench2dex/assets"
   export BENCH2DEX_ANCHOR_DIR="$PWD/data/bench2dex/teleopdata/dataset/64_sports_ball_cup_sort/origin-generalization"
   export BENCH2DEX_PI05_PATH="$PWD/data/bench2dex/pi05_task64"
   bash evaluations/run_eval.sh bench2dex bench2dex_task64_openpi_pi05_eval \
     rollout.model.model_path="$PWD/results/task64-ppo/bench2dex_task64_ppo_openpi_pi05/checkpoints/global_step_40/actor/model_state_dict/full_weights.pt" \
     +rollout.model.openpi_data.norm_stats_path="$BENCH2DEX_PI05_PATH/assets/dex2bench/norm_stats.json"

The four-channel evaluation runner sweeps the following generalization channels:

.. list-table:: Evaluation Channels
   :header-rows: 1
   :widths: 20 80

   * - Channel
     - Scene Variation
   * - ``none``
     - Original anchor scene.
   * - ``cov``
     - Object poses and table height.
   * - ``inv``
     - Appearance, clutter, and camera settings.
   * - ``inv_cov``
     - Combined variations with unseen assets.

.. dropdown:: Other training configs (Async PPO & GRPO)

   Replace the config name in the launch command to run asynchronous PPO (via ``examples/embodiment/run_async.sh``) or GRPO (via ``examples/embodiment/run_embodiment.sh``). These configs reuse the exported environment variables from their task tab and start directly from ``$BENCH2DEX_PI05_PATH`` without a critic warmup checkpoint:

   .. list-table::
      :header-rows: 1

      * - Task
        - Algorithm
        - Config Name
      * - Task22
        - Asynchronous PPO
        - ``bench2dex_task22_async_ppo_openpi_pi05``
      * - Task64
        - Asynchronous PPO
        - ``bench2dex_task64_async_ppo_openpi_pi05``
      * - Task64
        - GRPO
        - ``bench2dex_task64_grpo_openpi_pi05``

.. dropdown:: Adapting to other Bench2Dex tasks & recording video (optional)

   To run any other Bench2Dex task and robot embodiment, override the task-specific Hydra keys and supply matching anchors and converted weights:

   .. list-table::
      :header-rows: 1
      :widths: 44 56

      * - Hydra Key
        - Purpose
      * - ``env.train.init_params.task`` / ``env.train.init_params.embodiment``
        - Select the Bench2Dex scene name and robot embodiment (mirror on ``env.eval`` when validating).
      * - ``env.train.init_params.anchor_dir``
        - Path to the task's HDF5 scene anchors for replay channels (``none``, ``cov``, ``inv``; not used by ``inv_cov``). When adapting a Task22 config that defines ``episode_manifest``, also pass ``env.train.init_params.episode_manifest=null`` (mirror on ``env.eval`` when validating).
      * - ``actor.model.action_dim`` / ``actor.model.openpi.model_action_dim``
        - Number of active robot joints controlled by the policy.
      * - ``env.train.max_episode_steps`` / ``env.train.max_steps_per_rollout_epoch``
        - Episode control-step limit from the Bench2Dex task definition, and per-epoch rollout step budget rounded up to a multiple of ``actor.model.num_action_chunks``.
      * - ``env.train.skip_intermediate_renders`` / ``env.eval.skip_intermediate_renders``
        - Set to ``false`` when enabling ``video_cfg.save_video=true`` on that split.

   See :doc:`Placement </rst_source/concepts/placement>` to adjust GPU placement and :doc:`Checkpoint Resume </rst_source/guides/resume>` to resume from a saved run.

.. dropdown:: Troubleshooting

   - **Missing dex2bench_dataset/textures at startup**: Set ``BENCH2DEX_ASSETS_PATH`` to the parent directory containing ``dex2bench_dataset/``, not ``dex2bench_dataset/`` itself.
   - **Offload rollout-budget error**: When ``env.train.enable_offload=true`` (or ``env.eval.enable_offload=true``), that split's ``max_steps_per_rollout_epoch`` must cover the full episode (``max_episode_steps``) with ``auto_reset=false``. Keep the full rollout budget for quick checks, or disable that split's offload.
   - **Video recording validation error**: Startup validation rejects ``save_video=true`` unless ``skip_intermediate_renders=false`` on the same split (see the Hydra table above).

Visualization and Results
-------------------------

Track ``env/success_once`` and ``eval/success_once`` with ``tensorboard --logdir ./logs --port 6006`` (pass ``--logdir ./results/task22-warmup`` or ``--logdir ./results/task64-ppo`` for the custom-log-path runs above); see :doc:`Training Metrics </rst_source/reference/metrics>` for metric definitions.

Multi-channel evaluation writes summary success rates to ``success_rates.tsv`` and per-episode records to each channel's ``per_episode.jsonl`` under ``--output-root``. For general single-config evaluation CLI usage, see :doc:`Evaluation CLI </rst_source/evaluations/reference/cli>`.

.. note::

   The results below cover the verified Task22 fixed-scene synchronous PPO run and Task64 four-channel evaluation/throughput benchmarks. Full training curves for Task64 PPO, Async PPO, GRPO, and Task22 four-channel evaluation are not yet recorded.

Task22 Fixed White-Background PPO
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Synchronous PPO (``bench2dex_task22_ppo_openpi_pi05`` starting from ``bench2dex_task22_critic_warmup_openpi_pi05``) resets the optimizer, collects 128 training episodes per epoch, and runs a 32-episode independent evaluation after epochs 10 and 20. The verification run stopped after epoch 22 once independent evaluation reached 100%:

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/bench2dex_task22_ppo.png
   :width: 85%
   :align: center

   Task22 fixed white-background training and independent evaluation success rates (``bench2dex_task22_ppo_openpi_pi05``).

.. list-table::
   :header-rows: 1
   :widths: 36 28 14 22

   * - Split
     - Config
     - Epoch
     - Success Rate
   * - Training rollout
     - ``bench2dex_task22_ppo_openpi_pi05``
     - 1
     - 86.72% (111/128)
   * - Training rollout
     - ``bench2dex_task22_ppo_openpi_pi05``
     - 22
     - 96.88% (124/128)
   * - Independent evaluation
     - ``bench2dex_task22_ppo_openpi_pi05``
     - 10
     - 96.88% (31/32)
   * - Independent evaluation
     - ``bench2dex_task22_ppo_openpi_pi05``
     - 20
     - 100.00% (32/32)

Task64 Evaluation and Throughput
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We evaluate the official ``2000``-step π₀.₅ checkpoint on ``64_sports_ball_cup_sort`` using ``bench2dex_task64_openpi_pi05_eval`` on NVIDIA A800 80 GB GPUs. Success rates average 3 runs of 50 episodes per channel on 4 GPUs with 16 environments; the overall mean matches the official result within 0.2 points, while individual channels vary. Throughput counts executed physics steps per second of end-to-end wall time and compares RLinf (64 episodes per channel) with the official single-GPU implementation (50 episodes per channel):

.. list-table::
   :header-rows: 1
   :widths: 12 15 18 19 20 16

   * - Channel
     - Official π₀.₅
     - RLinf π₀.₅ (3-run mean)
     - Official Throughput (1 GPU / 1 env)
     - RLinf Throughput (4 GPUs / 16 envs)
     - Speedup vs. 1-GPU Official
   * - ``none``
     - 42.00%
     - 34.00%
     - 11.94 steps/s
     - 65.30 steps/s
     - 5.47×
   * - ``cov``
     - 18.00%
     - 16.67%
     - 11.41 steps/s
     - 65.89 steps/s
     - 5.78×
   * - ``inv``
     - 4.00%
     - 16.00%
     - 11.88 steps/s
     - 54.52 steps/s
     - 4.59×
   * - ``inv_cov``
     - 22.00%
     - 18.67%
     - 11.83 steps/s
     - 65.80 steps/s
     - 5.56×
   * - **Overall**
     - **21.50%**
     - **21.33%**
     - —
     - —
     - —
