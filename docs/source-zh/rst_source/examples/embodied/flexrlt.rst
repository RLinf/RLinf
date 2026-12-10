FlexRLT
========

在 ManiSkill 中，FlexRLT 利用冻结的 π₀.₅ 特征训练策略。STEAM 决定何时让 actor 接管，EXPO 则从候选动作及其修正版中选出一组执行。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 算法
      :text-align: center

      TD3 · AC · EXPO

   .. grid-item-card:: 模型
      :text-align: center

      冻结 π₀.₅ + MLP

   .. grid-item-card:: 环境 / 数据
      :text-align: center

      ManiSkill 插孔任务

   .. grid-item-card:: 训练
      :text-align: center

      STEAM（4 卡）· EXPO（2 卡）

| **STEAM 流程：** 安装 OpenPI + ManiSkill → 下载权重与 Backbone → 启动 ``maniskill_prefix_stage2_td3_mlp_steam`` → 观察 ``env/success_once``。
| **前置条件：** :doc:`环境安装 </rst_source/start/installation>` · STEAM 使用 4 张 NVIDIA GPU（建议单卡 80 GB），EXPO 使用 2 张。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/flexrlt_flow_zh.png
   :alt: FlexRLT 的采集、可选 STEAM 路由、replay 和 actor-critic 更新流程
   :width: 100%

   VLA 保持冻结，Actor 和 Critic 从 replay 学习。本页配置用 STEAM 判断 Actor 接管的时机，其他配置也可以使用环境 gate。

与 RL Token 对比
~~~~~~~~~~~~~~~~

预设 ``maniskill_prefix_stage2_td3_mlp_steam`` 运行 ManiSkill 的 ``PegInsertionSideWideClearance-v1`` 任务：输入主相机与腕部 RGB 图像、语言指令和关节状态，输出 10 步 × 8 维关节增量动作块，使用稀疏插入成功奖励。

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 维度
     - :doc:`RL Token <rlt>`
     - FlexRLT
   * - 表示来源
     - Stage 1 学到的 RL token
     - VLA 特征池化，也兼容学到的 RL token
   * - 在线 RL 前的准备
     - 联合训练 VLA 和 token transformer
     - 特征池化可直接从 base 或 SFT VLA checkpoint 启动
   * - 组件搭配
     - RLT 示例配套的 actor-critic 组合
     - 特征模型、Actor、Critic 和算法可分别选择

本例使用图像 prefix 池化和 TD3。如需替换特征模型、网络头或更新规则，见 :doc:`../../extending/flexrlt`。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: ManiSkill（TD3 + STEAM）
      :sync: flexrlt-maniskill

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. 下载权重与 Backbone**

      将特征 VLA、Expert VLA、STEAM value model、校准 phase head 以及 SigLIP / Gemma backbone 下载到 ``./data/steam_peg``，并将 STEAM value model 的 ``config.json`` 指向本地 backbone 目录：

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

      **3. 启动训练**

      .. code-block:: bash

         CKPT_ROOT="$(pwd)/data/steam_peg"
         bash examples/embodiment/run_embodiment.sh maniskill_prefix_stage2_td3_mlp_steam \
           rollout.prefix_feature_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_1000/actor" \
           rollout.expert_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_3000/actor" \
           rollout.routing_gate.model.model_path="$CKPT_ROOT/rlt_steam_value_model_sft/checkpoints/global_step_5000/actor" \
           rollout.routing_gate.actor_switch.phase_head_path="$CKPT_ROOT/steam_phase_head.pt"

      日志与 TensorBoard 文件保存在 ``logs/<timestamp>-maniskill_prefix_stage2_td3_mlp_steam/``。预热更新完成后，STEAM 在关键阶段启用 Actor 控制，Expert gate 默认在 ``shadow`` 模式下记录接管建议。

      .. dropdown:: 为其他任务校准 STEAM（可选）

         任务、相机或控制策略变化后，采集 20 步 phase 特征并离线拟合 phase head：

         .. code-block:: bash

            bash examples/embodiment/run_embodiment.sh maniskill_prefix_stage2_td3_mlp_steam_calibration
            TRACE_DIR=$(ls -d "$(pwd)"/logs/*-maniskill_prefix_stage2_td3_mlp_steam_calibration/maniskill_prefix_stage2_td3_mlp_steam_calibration/gate_calibration | tail -n 1)
            python toolkits/rlt/calibrate_steam_gates.py "$TRACE_DIR" \
              --phase-head-output "$(pwd)/data/steam_peg/steam_phase_head.pt" \
              --yaml-output "$(pwd)/data/steam_peg/steam_gate_recommendation.yaml" --device cpu

         将新生成的 ``steam_phase_head.pt`` 传给 ``phase_head_path``，并保持 gate 阈值为 ``null`` 以加载建议值。

.. _maniskill-eef-preinsert:

在 ManiSkill 上运行 EXPO
----------------------------------------

EXPO 让冻结的 π₀.₅ 提出候选动作，再从原动作和微调后的动作中选一组执行。先按上文安装 OpenPI 和 ManiSkill，准备 2 张 NVIDIA GPU。从下面两种任务中任选一种，再启动在线训练。更新规则见 :doc:`EXPO 算法 <../../reference/algorithms/expo>`。

.. tab-set::

   .. tab-item:: 末端控制：从预插入位姿开始

      夹爪起步时已经握住插销，销尖距孔口 50 mm，单侧间隙为 1 mm。采集器只保留回放成功且最大状态误差不超过 0.002 的示范。腕部相机版 Panda 的模型随 ManiSkill 安装。在仓库根目录采集示范，并计算 10 维末端状态和动作的归一化统计。

      .. code-block:: bash

         DATASET="$PWD/data/preinsert/dataset"
         python -m toolkits.lerobot.collect_maniskill_peg_preinsert \
           --output ./data/preinsert --num-episodes 400 --max-attempts 2000
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_maniskill_eef_rot6d --repo-id "$DATASET"

      按 :doc:`OpenPI SFT <sft_openpi>` 中的转换示例准备 π₀.₅ 基座权重，输出到 ``./pi05_base_openpi``。转换时使用刚生成的统计文件，动作长度设为 ``--action-horizon 10``。启动 SFT 时，采样器和 OpenPI 数据转换都要指向同一份数据。

      .. code-block:: bash

         SFT=maniskill_peg_preinsert_eef_sft_openpi_pi05
         bash examples/sft/run_vla_sft.sh "$SFT" \
           "data.train_data_paths=[{dataset_path:$DATASET,weight:1.0}]" \
           actor.model.model_path="$PWD/pi05_base_openpi" \
           actor.model.openpi_data.repo_id="$DATASET" \
           actor.model.openpi_data.norm_stats_path="$DATASET/norm_stats.json" \
           runner.logger.log_path="$PWD/logs/preinsert-sft"

      先测 SFT 基线。每次只生成 1 组候选动作，关闭动作修正，就会直接执行 SFT 策略的预测。评测使用与 EXPO 相同的 50 个回合。

      .. code-block:: bash

         CONFIG=maniskill_prefix_expo_openpi_pi05_eef_preinsert_async
         FEATURE="$PWD/logs/preinsert-sft/$SFT/checkpoints/global_step_2000/actor"
         STATS="$DATASET/norm_stats.json"
         bash evaluations/run_eval.sh maniskill "$CONFIG" \
           algorithm.num_candidates=1 algorithm.num_edits=0 \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS"

   .. tab-item:: 关节控制：从抓取到插孔

      这个任务从空夹爪开始，需要先抓起插销。下载关节控制策略的 SFT 权重和配套的归一化统计。

      .. code-block:: bash

         hf download ChikaYokoyama/maniskill_rlt_1000_new --local-dir ./data/joint \
           --exclude '*/dcp_checkpoint/*'
         CONFIG=maniskill_prefix_expo_openpi_pi05_async
         FEATURE="$PWD/data/joint/global_step_1000/actor"
         STATS="$FEATURE/maniskill_peginsertionside_joint/norm_stats.json"

在线训练与评测
~~~~~~~~~~~~~~

沿用所选任务的配置、权重和统计文件启动训练。在 TensorBoard 中查看更新次数 ``prefix/update_step`` 和评测成功率 ``eval/success_once``。

.. code-block:: bash

   bash examples/embodiment/run_async.sh "$CONFIG" \
     rollout.prefix_feature_model.model_path="$FEATURE" \
     rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
     runner.logger.log_path="$PWD/logs/expo"

.. dropdown:: 单独评测 EXPO checkpoint

   单独评测时，从同一份 checkpoint 取出在线 actor 和目标 critic。下面用第 50 轮保存的第一份 checkpoint。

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

可视化与结果
------------

运行 ``tensorboard --logdir ./logs`` 查看 ``env/success_once`` 与 ``eval/success_once``，指标说明与日志后端配置见 :doc:`训练指标 </rst_source/reference/metrics>`。

下图比较 RL Token（TD3，8 卡）与 FlexRLT（4 卡，冻结 π₀.₅ + STEAM）在 ManiSkill 插孔任务上的结果，每组使用 64 个训练环境与 256 个评估环境。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/flexrlt_maniskill_sr_zh.png
   :alt: RL Token 与 FlexRLT 在 ManiSkill 插入任务上的训练和评估成功率
   :width: 100%

   左图为训练 SR 原始值和最近 20 步均值，右图为各检查点的评估 SR。

.. list-table:: ManiSkill 插入任务成功率
   :header-rows: 1

   * - 方法
     - GPU 数
     - Train，第 235–254 步均值
     - Eval，第 250 步
     - 截至第 250 步的最高 Eval
   * - RL Token（TD3）
     - 8
     - 57.19%
     - 57.03%
     - 59.38%
   * - FlexRLT，min-Q（运行 1）
     - 4
     - 56.09%
     - 61.72%
     - 61.72%
   * - FlexRLT，min-Q（运行 2）
     - 4
     - 57.34%
     - 62.89%
     - 62.89%
   * - FlexRLT，TD3（Q1）
     - 4
     - 59.61%
     - 56.25%
     - 60.16%

ManiSkill 末端预插入（1 mm）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

独立评测对两个模型使用相同的 5 个环境种子，每个种子跑 10 个回合。冻结的 π₀.₅ SFT 模型在 50 个回合中成功 20 次（40%）。经过 80 万次 critic 更新的 EXPO 成功 36 次（72%），提高了 32 个百分点。

.. figure:: https://raw.githubusercontent.com/lancel-nv/RLinf/dc33b850142b197f8aa064fbdcac87fd53a203e6/pic/expo_preinsert_eval_50k.png
   :alt: EXPO 每 5 万次 critic 更新的评测成功率，以及训练前的 SFT 和 80 万次更新后 EXPO 的五种子评测结果
   :width: 100%

   菱形标出训练前的 SFT 和训练结束后的 EXPO 在 5 个环境种子上的独立评测结果。折线每隔 5 万次 critic 更新取一个点，每次用环境种子 2026 评测 50 个回合，5 万次时成功率为 74%，80 万次时为 80%。完整日志每 1 万次更新记录一次评测，第 69 万和第 74 万次更新时均达到峰值 84%。
