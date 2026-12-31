FlexRLT
========

Train a policy on frozen π₀.₅ features in ManiSkill. STEAM decides when the learned policy takes over. EXPO-FT selects among proposed actions and their edits.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Algorithm
      :text-align: center

      TD3 · AC · EXPO-FT

   .. grid-item-card:: Models
      :text-align: center

      Frozen π₀.₅ + MLP

   .. grid-item-card:: Environments / Data
      :text-align: center

      ManiSkill Peg Insertion

   .. grid-item-card:: Training
      :text-align: center

      STEAM (4 GPUs) · EXPO-FT (2 GPUs)

| **STEAM workflow:** install OpenPI + ManiSkill → download checkpoints & backbones → launch ``maniskill_prefix_stage2_td3_mlp_steam`` → watch ``env/success_once``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · 4 NVIDIA GPUs for STEAM (80 GB recommended), 2 for EXPO-FT. Install ``gsutil`` to download the EEF base weights.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/flexrlt_flow.png
   :alt: FlexRLT rollout, optional STEAM routing, replay, and actor-critic updates
   :width: 100%

   The VLA stays frozen while the actor and critic learn from replay. In the STEAM example, the gate decides when the actor takes control.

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

The STEAM example uses pooled image-prefix features and TD3. To swap the feature model, policy heads, or update rule, see :doc:`../../extending/flexrlt`.

Setup and Run
-------------

.. dropdown:: Install OpenPI and ManiSkill

   See :doc:`/rst_source/start/installation` for regional mirrors and Docker images.

   .. code-block:: bash

      git clone https://github.com/RLinf/RLinf.git && cd RLinf
      pip install rlinf-cli
      rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

For the EXPO-FT update rule, see :doc:`the algorithm reference <../../reference/algorithms/expo_ft>`.

.. tab-set::

   .. tab-item:: ManiSkill (TD3 + STEAM)
      :sync: flexrlt-maniskill

      **1. Download Checkpoints & Backbones**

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

      **2. Launch**

      .. code-block:: bash

         CKPT_ROOT="$(pwd)/data/steam_peg"
         rlinf train maniskill_prefix_stage2_td3_mlp_steam \
           rollout.prefix_feature_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_1000/actor" \
           rollout.expert_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_3000/actor" \
           rollout.routing_gate.model.model_path="$CKPT_ROOT/rlt_steam_value_model_sft/checkpoints/global_step_5000/actor" \
           rollout.routing_gate.actor_switch.phase_head_path="$CKPT_ROOT/steam_phase_head.pt"

      Logs and TensorBoard events are written under ``logs/<timestamp>-maniskill_prefix_stage2_td3_mlp_steam/``. After warmup updates, STEAM activates actor control in critical phases while the expert gate logs takeover recommendations in ``shadow`` mode.

      .. dropdown:: Calibrate STEAM for another task (optional)

         Whenever the task, cameras, or controlling policy changes, collect 20 steps of phase features and fit the phase head offline:

         .. code-block:: bash

            rlinf train maniskill_prefix_stage2_td3_mlp_steam_calibration
            TRACE_DIR=$(ls -d "$(pwd)"/logs/*-maniskill_prefix_stage2_td3_mlp_steam_calibration/maniskill_prefix_stage2_td3_mlp_steam_calibration/gate_calibration | tail -n 1)
            python toolkits/rlt/calibrate_steam_gates.py "$TRACE_DIR" \
              --phase-head-output "$(pwd)/data/steam_peg/steam_phase_head.pt" \
              --yaml-output "$(pwd)/data/steam_peg/steam_gate_recommendation.yaml" --device cpu

         Pass the new ``steam_phase_head.pt`` to ``phase_head_path`` and keep gate thresholds ``null`` to load the calibrated recommendations.

   .. tab-item:: EXPO-FT (EEF preinsert)
      :name: maniskill-eef-preinsert

      The gripper starts with the peg tip 50 mm from the hole, with 1 mm clearance per side. Collect demonstrations and compute the 10-dimensional normalization statistics. The collector keeps successful replays with a maximum state error of 0.002.

      .. code-block:: bash

         DATASET="$PWD/data/preinsert/dataset"
         python -m toolkits.lerobot.collect_maniskill_peg_preinsert \
           --output ./data/preinsert --num-episodes 400 --max-attempts 2000
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_maniskill_eef_rot6d --repo-id "$DATASET"

      Convert the π₀.₅ base weights using the EEF statistics and a 10-step action horizon. Then train the SFT policy.

      .. code-block:: bash

         mkdir -p ./checkpoints/jax
         gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base ./checkpoints/jax/
         python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
           --input-model ./checkpoints/jax/pi05_base \
           --input-norm-stats "$DATASET/norm_stats.json" \
           --output-model ./pi05_base_openpi \
           --output-norm-stats ./pi05_base_openpi/physical-intelligence/maniskill/norm_stats.json \
           --action-dim 32 --action-horizon 10 --max-token-len 200

         SFT=maniskill_peg_preinsert_eef_sft_openpi_pi05
         rlinf train "$SFT" \
           "data.train_data_paths=[{dataset_path:$DATASET,weight:1.0}]" \
           actor.model.model_path="$PWD/pi05_base_openpi" \
           actor.model.openpi_data.repo_id="$DATASET" \
           actor.model.openpi_data.norm_stats_path="$DATASET/norm_stats.json" \
           runner.logger.log_path="$PWD/logs/preinsert-sft"

      Set the paths for EXPO-FT after SFT finishes.

      .. code-block:: bash

         CONFIG=maniskill_prefix_expo_ft_openpi_pi05_eef_preinsert_async
         FEATURE="$PWD/logs/preinsert-sft/$SFT/checkpoints/global_step_2000/actor"
         STATS="$DATASET/norm_stats.json"

      To measure the SFT baseline, evaluate one frozen proposal with no edits.

      .. code-block:: bash

         rlinf eval "maniskill/$CONFIG" \
           algorithm.num_candidates=1 algorithm.num_edits=0 \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS"

      Start EXPO-FT training. TensorBoard records critic updates under ``train/prefix/update_step`` and evaluation success under ``eval/success_once``.

      .. code-block:: bash

         rlinf train "$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.logger.log_path="$PWD/logs/expo_ft"

      To evaluate a saved checkpoint, export its online actor and target critic. This example uses the first save at runner epoch 50.

      .. code-block:: bash

         ACTOR="$PWD/logs/expo_ft/$CONFIG/checkpoints/global_step_50/actor"
         python -m toolkits.rlt.export_expo_ft_checkpoint "$ACTOR"
         rlinf eval "maniskill/$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.ckpt_path="$ACTOR/expo_ft_eval.pt"

   .. tab-item:: EXPO-FT (joint pick and insert)

      The robot starts with an empty gripper and must pick up the peg before inserting it. Download the joint-action SFT checkpoint and its normalization statistics.

      .. code-block:: bash

         hf download ChikaYokoyama/maniskill_rlt_1000_new --local-dir ./data/joint \
           --exclude '*/dcp_checkpoint/*'
         CONFIG=maniskill_prefix_expo_ft_openpi_pi05_async
         FEATURE="$PWD/data/joint/global_step_1000/actor"
         STATS="$FEATURE/maniskill_peginsertionside_joint/norm_stats.json"

      Start EXPO-FT training. TensorBoard records critic updates under ``train/prefix/update_step`` and evaluation success under ``eval/success_once``.

      .. code-block:: bash

         rlinf train "$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.logger.log_path="$PWD/logs/expo_ft"

      To evaluate a saved checkpoint, export its online actor and target critic. This example uses the first save at runner epoch 50.

      .. code-block:: bash

         ACTOR="$PWD/logs/expo_ft/$CONFIG/checkpoints/global_step_50/actor"
         python -m toolkits.rlt.export_expo_ft_checkpoint "$ACTOR"
         rlinf eval "maniskill/$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.ckpt_path="$ACTOR/expo_ft_eval.pt"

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

EXPO-FT: ManiSkill EEF Pre-Insertion (1 mm)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For this EXPO-FT run, we trained the actor and critic on two RTX 6000D GPUs with ``maniskill_prefix_expo_ft_openpi_pi05_eef_preinsert_async``. The SFT policy stayed frozen.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/expo_ft_preinsert_eval_first_100k_five_seeds.png
   :alt: Evaluation success rates for the frozen SFT policy and EXPO-FT checkpoints every 20,000 critic updates
   :width: 100%

   Every checkpoint was evaluated on the same five environment seeds, with 10 episodes per seed. The frozen SFT policy succeeded in 20/50 episodes (40%). EXPO-FT reached 60% at 40,000 critic updates, fell to 44% at 80,000, and rose to 78% (39/50) at 100,000, a gain of 38 percentage points over SFT.

For the figure, we set ``env.eval.rollout_epoch=1`` and ``env.eval.use_fixed_reset_state_ids=true``. We ran each checkpoint once for each value of ``env.eval.seed``: 2026, 3026, 4026, 5026 and 6026.

The environment seeds fix the initial states. EXPO-FT samples candidate actions and edits, then randomly selects two target critics to rank them. With no rollout seed set, two evaluations of the same 800,000-update checkpoint succeeded in 36/50 (72%) and 39/50 (78%) episodes.
