FlexRLT
========

在 ManiSkill 中，FlexRLT 用冻结的 π₀.₅ 特征训练 policy。STEAM 决定何时让 actor 接管，EXPO-FT 则从候选动作及其修正版中选出一组执行。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 算法
      :text-align: center

      TD3 · AC · EXPO-FT

   .. grid-item-card:: 模型
      :text-align: center

      冻结 π₀.₅ + MLP

   .. grid-item-card:: 环境 / 数据
      :text-align: center

      ManiSkill 插孔任务

   .. grid-item-card:: 训练
      :text-align: center

      STEAM（4 卡）· EXPO-FT（2 卡）

| **STEAM 流程：** 安装 OpenPI + ManiSkill → 下载权重与 Backbone → 启动 ``maniskill_prefix_stage2_td3_mlp_steam`` → 观察 ``env/success_once``。
| **前置条件：** :doc:`环境安装 </rst_source/start/installation>` · STEAM 使用 4 张 NVIDIA GPU（建议单卡 80 GB），EXPO-FT 使用 2 张。下载末端预插入任务的基座权重需要 ``gsutil``。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/flexrlt_flow_zh.png
   :alt: FlexRLT 的采集、可选 STEAM 路由、replay 和 actor-critic 更新流程
   :width: 100%

   VLA 保持冻结，Actor 和 Critic 从 replay 学习。STEAM 示例用门控判断何时让 actor 接管。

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

STEAM 示例使用图像 prefix 池化和 TD3。如需替换特征模型、网络头或更新规则，见 :doc:`../../extending/flexrlt`。

安装与运行
----------

.. dropdown:: 安装 OpenPI 和 ManiSkill

   区域镜像和 Docker 镜像见 :doc:`环境安装 </rst_source/start/installation>`。

   .. code-block:: bash

      git clone https://github.com/RLinf/RLinf.git && cd RLinf
      pip install rlinf-cli
      rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

EXPO-FT 的更新规则见 :doc:`算法参考 <../../reference/algorithms/expo_ft>`。

.. tab-set::

   .. tab-item:: ManiSkill（TD3 + STEAM）
      :sync: flexrlt-maniskill

      **1. 下载权重与 Backbone**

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

      **2. 启动训练**

      .. code-block:: bash

         CKPT_ROOT="$(pwd)/data/steam_peg"
         rlinf train maniskill_prefix_stage2_td3_mlp_steam \
           rollout.prefix_feature_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_1000/actor" \
           rollout.expert_model.model_path="$CKPT_ROOT/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints/global_step_3000/actor" \
           rollout.routing_gate.model.model_path="$CKPT_ROOT/rlt_steam_value_model_sft/checkpoints/global_step_5000/actor" \
           rollout.routing_gate.actor_switch.phase_head_path="$CKPT_ROOT/steam_phase_head.pt"

      日志与 TensorBoard 文件保存在 ``logs/<timestamp>-maniskill_prefix_stage2_td3_mlp_steam/``。预热更新完成后，STEAM 在关键阶段启用 Actor 控制，Expert gate 默认在 ``shadow`` 模式下记录接管建议。

      .. dropdown:: 为其他任务校准 STEAM（可选）

         任务、相机或控制策略变化后，采集 20 步 phase 特征并离线拟合 phase head：

         .. code-block:: bash

            rlinf train maniskill_prefix_stage2_td3_mlp_steam_calibration
            TRACE_DIR=$(ls -d "$(pwd)"/logs/*-maniskill_prefix_stage2_td3_mlp_steam_calibration/maniskill_prefix_stage2_td3_mlp_steam_calibration/gate_calibration | tail -n 1)
            python toolkits/rlt/calibrate_steam_gates.py "$TRACE_DIR" \
              --phase-head-output "$(pwd)/data/steam_peg/steam_phase_head.pt" \
              --yaml-output "$(pwd)/data/steam_peg/steam_gate_recommendation.yaml" --device cpu

         将新生成的 ``steam_phase_head.pt`` 传给 ``phase_head_path``，并保持 gate 阈值为 ``null`` 以加载建议值。

   .. tab-item:: EXPO-FT（末端预插入）
      :name: maniskill-eef-preinsert

      夹爪起步时已握住插销，销尖距孔口 50 mm，单侧间隙为 1 mm。先采集示范，再计算 10 维归一化统计。采集器只保留回放成功且最大状态误差不超过 0.002 的示范。

      .. code-block:: bash

         DATASET="$PWD/data/preinsert/dataset"
         python -m toolkits.lerobot.collect_maniskill_peg_preinsert \
           --output ./data/preinsert --num-episodes 400 --max-attempts 2000
         python -m toolkits.lerobot.calculate_norm_stats \
           --config-name pi05_maniskill_eef_rot6d --repo-id "$DATASET"

      用刚生成的末端动作统计转换 π₀.₅ 基座权重，动作长度设为 10 步。然后启动 SFT。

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

      SFT 完成后，设置 EXPO-FT 的配置名、权重和统计文件路径。

      .. code-block:: bash

         CONFIG=maniskill_prefix_expo_ft_openpi_pi05_eef_preinsert_async
         FEATURE="$PWD/logs/preinsert-sft/$SFT/checkpoints/global_step_2000/actor"
         STATS="$DATASET/norm_stats.json"

      如需测量 SFT 基线，只生成一组候选动作并关闭动作修正。

      .. code-block:: bash

         rlinf eval "maniskill/$CONFIG" \
           algorithm.num_candidates=1 algorithm.num_edits=0 \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS"

      启动 EXPO-FT 训练。TensorBoard 中的 ``train/prefix/update_step`` 记录 critic 更新次数，``eval/success_once`` 记录评测成功率。

      .. code-block:: bash

         rlinf train "$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.logger.log_path="$PWD/logs/expo_ft"

      单独评测时，从同一个 checkpoint 导出在线 actor 和目标 critic。下面使用第 50 个训练 epoch 保存的权重。

      .. code-block:: bash

         ACTOR="$PWD/logs/expo_ft/$CONFIG/checkpoints/global_step_50/actor"
         python -m toolkits.rlt.export_expo_ft_checkpoint "$ACTOR"
         rlinf eval "maniskill/$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.ckpt_path="$ACTOR/expo_ft_eval.pt"

   .. tab-item:: EXPO-FT（关节控制抓取与插孔）

      机器人从空夹爪开始，先抓起插销，再插入孔中。下载关节控制的 SFT 权重和配套的归一化统计。

      .. code-block:: bash

         hf download ChikaYokoyama/maniskill_rlt_1000_new --local-dir ./data/joint \
           --exclude '*/dcp_checkpoint/*'
         CONFIG=maniskill_prefix_expo_ft_openpi_pi05_async
         FEATURE="$PWD/data/joint/global_step_1000/actor"
         STATS="$FEATURE/maniskill_peginsertionside_joint/norm_stats.json"

      启动 EXPO-FT 训练。TensorBoard 中的 ``train/prefix/update_step`` 记录 critic 更新次数，``eval/success_once`` 记录评测成功率。

      .. code-block:: bash

         rlinf train "$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.logger.log_path="$PWD/logs/expo_ft"

      单独评测时，从同一个 checkpoint 导出在线 actor 和目标 critic。下面使用第 50 个训练 epoch 保存的权重。

      .. code-block:: bash

         ACTOR="$PWD/logs/expo_ft/$CONFIG/checkpoints/global_step_50/actor"
         python -m toolkits.rlt.export_expo_ft_checkpoint "$ACTOR"
         rlinf eval "maniskill/$CONFIG" \
           rollout.prefix_feature_model.model_path="$FEATURE" \
           rollout.prefix_feature_model.openpi_data.norm_stats_path="$STATS" \
           runner.ckpt_path="$ACTOR/expo_ft_eval.pt"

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

EXPO-FT：ManiSkill 末端预插入（1 mm）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

本次 EXPO-FT 实验使用 ``maniskill_prefix_expo_ft_openpi_pi05_eef_preinsert_async`` 配置，在两张 RTX 6000D 上训练 actor 和 critic。SFT policy 的权重保持冻结。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/expo_ft_preinsert_eval_first_100k_five_seeds.png
   :alt: 冻结的 SFT policy 及 EXPO-FT 每 2 万次 critic 更新后的评测成功率
   :width: 100%

   各点均使用相同的 5 个环境种子，每个种子评测 10 个回合。冻结的 SFT policy 的成功率为 40%（20/50）。EXPO-FT 的成功率在 4 万次 critic 更新时达到 60%，8 万次时回落到 44%，10 万次时为 78%（39/50），比 SFT 高 38 个百分点。

图中各次评测均设置 ``env.eval.rollout_epoch=1`` 和 ``env.eval.use_fixed_reset_state_ids=true``。将 ``env.eval.seed`` 依次设为 2026、3026、4026、5026 和 6026，每个 checkpoint 在每个种子下评测一次。

环境种子固定了初始状态。评测时，EXPO-FT 会采样候选动作和修正量，再随机抽取两个目标 critic 给动作打分。两次评测都未设置 rollout 种子，同一个 80 万步 checkpoint 分别成功了 36/50 回合（72%）和 39/50 回合（78%）。
