FlexRLT
========

Train a policy on frozen π₀.₅ features in ManiSkill. STEAM decides when the learned policy takes over. EXPO selects among proposed actions and their edits.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Algorithm
      :text-align: center

      TD3 · AC · EXPO

   .. grid-item-card:: Models
      :text-align: center

      Frozen π₀.₅ + MLP

   .. grid-item-card:: Environments / Data
      :text-align: center

      ManiSkill Peg Insertion

   .. grid-item-card:: Training
      :text-align: center

      STEAM (4 GPUs) · EXPO (2 GPUs)

| **STEAM workflow:** install OpenPI + ManiSkill → download checkpoints & backbones → launch ``maniskill_prefix_stage2_td3_mlp_steam`` → watch ``env/success_once``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · 4 NVIDIA GPUs for STEAM (80 GB recommended), 2 for EXPO.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/flexrlt_flow.png
   :alt: FlexRLT rollout, optional STEAM routing, replay, and actor-critic updates
   :width: 100%

   The VLA stays frozen while the actor and critic learn from replay. This preset uses STEAM to decide when the actor takes control; other presets can use the environment gate.

Comparison with RL Token
~~~~~~~~~~~~~~~~~~~~~~~~

The preset ``maniskill_prefix_stage2_td3_mlp_steam`` runs ``PegInsertionSideWideClearance-v1`` in ManiSkill with main/wrist RGB images, language instruction, and joint state, outputting 10-step × 8-dim joint-delta chunks under sparse insertion reward.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Choice
     - :doc:`RL Token <rlt>`
     - FlexRLT
   * - Representation
     - RL tokens learned in Stage 1
     - Pooled VLA features, or the same learned RL tokens
   * - Before online RL
     - Train the token transformer with the VLA
     - Pooling can start from a base or SFT VLA checkpoint
   * - Components
     - The RLT recipe's actor-critic combination
     - Choose the feature model, actor, critic, and algorithm separately

This recipe uses pooled image-prefix features and TD3. To swap the feature model, policy heads, or update rule, see :doc:`../../extending/flexrlt`.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: ManiSkill (TD3 + STEAM)
      :sync: flexrlt-maniskill

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. Download Checkpoints & Backbones**

      Download the feature VLA, expert VLA, STEAM value model, calibrated phase head, and SigLIP/Gemma backbones into ``./data/steam_peg``, then point the STEAM value model's ``config.json`` at the local backbones:

      .. code-block:: bash

         CKPT_ROOT="$(pwd)/data/steam_peg"
         hf download ChikaYokoyama/maniskill_rlt_1000_new \
           --local-dir "$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints" \
           --exclude '*/dcp_checkpoint/*'
         hf download ChikaYokoyama/maniskill_rlt_3000_new \
           --local-dir "$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints" \
           --exclude '*/dcp_checkpoint/*'
         hf download ChikaYokoyama/rlt_steam_value_model_sft_step_5000 \
           --local-dir "$CKPT_ROOT/rlt_steam_value_model_sft/checkpoints/global_step_5000/actor" \
           --exclude 'dcp_checkpoint/*'
         hf download ChikaYokoyama/rlt_steam_phase_head --local-dir "$CKPT_ROOT"
         hf download google/siglip-so400m-patch14-384 --local-dir "$CKPT_ROOT/siglip-so400m-patch14-384"
         hf download google/gemma-3-270m --local-dir "$CKPT_ROOT/gemma-3-270m"

         python -c "import json, pathlib; r = pathlib.Path('$CKPT_ROOT'); p = r / 'rlt_steam_value_model_sft/checkpoints/global_step_5000/actor/config.json'; d = json.loads(p.read_text()); d['vision_repo_id'], d['language_repo_id'] = str(r / 'siglip-so400m-patch14-384'), str(r / 'gemma-3-270m'); p.write_text(json.dumps(d, indent=2))"

      **3. Launch**

      .. code-block:: bash

         CKPT_ROOT="$(pwd)/data/steam_peg"
         bash examples/embodiment/run_embodiment.sh maniskill_prefix_stage2_td3_mlp_steam \
           rollout.prefix_feature_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_1000/actor" \
           rollout.expert_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_3000/actor" \
           rollout.routing_gate.model.model_path="$CKPT_ROOT/rlt_steam_value_model_sft/checkpoints/global_step_5000/actor" \
           rollout.routing_gate.actor_switch.phase_head_path="$CKPT_ROOT/steam_phase_head.pt"

      Logs and TensorBoard events are written under ``logs/<timestamp>-maniskill_prefix_stage2_td3_mlp_steam/``. After warmup updates, STEAM activates actor control in critical phases while the expert gate logs takeover recommendations in ``shadow`` mode.

      .. dropdown:: Calibrate STEAM for another task (optional)

         Whenever the task, cameras, or controlling policy changes, collect 20 steps of phase features and fit the phase head offline:

         .. code-block:: bash

            bash examples/embodiment/run_embodiment.sh maniskill_prefix_stage2_td3_mlp_steam_calibration
            TRACE_DIR=$(ls -d "$(pwd)"/logs/*-maniskill_prefix_stage2_td3_mlp_steam_calibration/maniskill_prefix_stage2_td3_mlp_steam_calibration/gate_calibration | tail -n 1)
            python toolkits/rlt/calibrate_steam_gates.py "$TRACE_DIR" \
              --phase-head-output "$(pwd)/data/steam_peg/steam_phase_head.pt" \
              --yaml-output "$(pwd)/data/steam_peg/steam_gate_recommendation.yaml" --device cpu

         Pass the new ``steam_phase_head.pt`` to ``phase_head_path`` and keep gate thresholds ``null`` to load the calibrated recommendations.

.. _maniskill-eef-preinsert:

EXPO on ManiSkill
-----------------

EXPO selects a chunk from frozen π₀.₅ proposals and small edits of those proposals. Install OpenPI and ManiSkill as above. Both presets use 2 NVIDIA GPUs. Choose one task below, then run the shared training command. See :doc:`the EXPO objective <../../reference/algorithms/expo>`.

.. tab-set::

   .. tab-item:: EEF Actions for a Held Peg

      The gripper starts with the peg tip 50 mm from the hole. The clearance is 1 mm per side. The collector saves a demonstration only if replay succeeds with a maximum state error of 0.002. The ManiSkill install includes the wrist-camera Panda assets. From the repository root, collect the data and compute its 10-dimensional normalization statistics.

      .. code-block:: bash

         DATASET="$PWD/data/preinsert/dataset"
         python -m toolkits.lerobot.collect_maniskill_peg_preinsert \
           --output ./data/preinsert --num-episodes 400 --max-attempts 2000
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_maniskill_eef_rot6d --repo-id "$DATASET"

      Prepare π₀.₅ base weights in ``./pi05_base_openpi`` using the conversion command in :doc:`OpenPI SFT <sft_openpi>` with ``--action-horizon 10`` and the new stats file. Pass the same dataset to both the sampler and the OpenPI transforms.

      .. code-block:: bash

         SFT=maniskill_peg_preinsert_eef_sft_openpi_pi05
         bash examples/sft/run_vla_sft.sh "$SFT" \
           "data.train_data_paths=[{dataset_path:$DATASET,weight:1.0}]" \
           actor.model.model_path="$PWD/pi05_base_openpi" \
           actor.model.openpi_data.repo_id="$DATASET" \
           actor.model.openpi_data.norm_stats_path="$DATASET/norm_stats.json" \
           runner.logger.log_path="$PWD/logs/preinsert-sft"

      Measure the SFT baseline on the same 50 evaluation episodes. With 1 frozen proposal and 0 edits, the only available action is the SFT policy’s own prediction.

      .. code-block:: bash

         CONFIG=maniskill_prefix_expo_openpi_pi05_eef_preinsert_async
         FEATURE="$PWD/logs/preinsert-sft/$SFT/checkpoints/global_step_2000/actor"
         STATS="$DATASET/norm_stats.json"
         bash evaluations/run_eval.sh maniskill "$CONFIG" \
           algorithm.num_candidates=1 algorithm.num_edits=0 \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS"

   .. tab-item:: Joint Actions for Pick and Insert

      The Panda starts with an empty gripper. Download the joint-action SFT checkpoint and its normalization statistics.

      .. code-block:: bash

         hf download ChikaYokoyama/maniskill_rlt_1000_new --local-dir ./data/joint \
           --exclude '*/dcp_checkpoint/*'
         CONFIG=maniskill_prefix_expo_openpi_pi05_async
         FEATURE="$PWD/data/joint/global_step_1000/actor"
         STATS="$FEATURE/maniskill_peginsertionside_joint/norm_stats.json"

Train and Evaluate EXPO
~~~~~~~~~~~~~~~~~~~~~~~

Run with the config, checkpoint, and stats file from your chosen task. Track ``prefix/update_step`` and ``eval/success_once`` in TensorBoard.

.. code-block:: bash

   bash examples/embodiment/run_async.sh "$CONFIG" \
     rollout.prefix_feature_model.model_path="$FEATURE" \
     rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
     runner.logger.log_path="$PWD/logs/expo"

.. dropdown:: Evaluate a Saved EXPO Checkpoint

   For standalone evaluation, take the editor and target critics from the same checkpoint. The first scheduled save is at runner epoch 50.

   .. code-block:: bash

      ACTOR="$PWD/logs/expo/$CONFIG/checkpoints/global_step_50/actor"
      python - "$ACTOR" <<'PYTHON'
      import sys
      from pathlib import Path

      import torch
      from rlinf.algorithms.prefix_off_policy.base import rollout_actor_target_critic

      actor = Path(sys.argv[1])
      online = torch.load(actor / "model_state_dict/full_weights.pt", map_location="cpu", weights_only=True)
      target = torch.load(actor / "sac_components/target_model/checkpoint_rank_0.pt", map_location="cpu", weights_only=True)
      torch.save(rollout_actor_target_critic(online, target), actor / "expo_eval.pt")
      PYTHON
      bash evaluations/run_eval.sh maniskill "$CONFIG" \
        rollout.prefix_feature_model.model_path="$FEATURE" \
        rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
        runner.ckpt_path="$ACTOR/expo_eval.pt"

Visualization and Results
-------------------------

Track ``env/success_once`` and ``eval/success_once`` with ``tensorboard --logdir ./logs``; see :doc:`Training Metrics </rst_source/reference/metrics>` for metric definitions and logging backends.

The curves below compare RL Token (TD3, 8 GPUs) with FlexRLT (4 GPUs, frozen π₀.₅ + STEAM) on ManiSkill peg insertion using 64 training environments and 256 evaluation environments.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/flexrlt_maniskill_sr.png
   :alt: RL Token and FlexRLT training and evaluation success rates on ManiSkill peg insertion
   :width: 100%

   Train shows raw SR and a trailing 20-step mean; eval shows the recorded checkpoints.

.. list-table:: ManiSkill Peg Insertion Success Rate
   :header-rows: 1

   * - Method
     - GPUs
     - Train mean, steps 235–254
     - Eval, step 250
     - Best eval through 250
   * - RL Token (TD3)
     - 8
     - 57.19%
     - 57.03%
     - 59.38%
   * - FlexRLT, min-Q (run 1)
     - 4
     - 56.09%
     - 61.72%
     - 61.72%
   * - FlexRLT, min-Q (run 2)
     - 4
     - 57.34%
     - 62.89%
     - 62.89%
   * - FlexRLT, TD3 (Q1)
     - 4
     - 59.61%
     - 56.25%
     - 60.16%

ManiSkill EEF preinsert (1 mm)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An independent evaluation used the same five environment seeds for both policies, with 10 episodes per seed. After 800,000 critic updates, EXPO succeeded in 36/50 episodes (72%), up 32 percentage points from 20/50 (40%) for the frozen π₀.₅ SFT policy.

.. figure:: https://raw.githubusercontent.com/lancel-nv/RLinf/dc33b850142b197f8aa064fbdcac87fd53a203e6/pic/expo_preinsert_eval_50k.png
   :alt: EXPO evaluation success every 50,000 critic updates, with five-seed results for SFT at zero and EXPO at 800,000 updates
   :width: 100%

   Diamonds mark the independent five-seed evaluations. The line shows one 50-episode evaluation with environment seed 2026 every 50,000 critic updates, from 74% at 50,000 to 80% at 800,000. In the full log, recorded every 10,000 updates, success peaked at 84% at 690,000 and 740,000.
