MPS GPU 共享与自动调优
======================

当环境仿真（``env``）与策略推理（``rollout``）在同一张 NVIDIA GPU 上跨 pipeline stage 运行时，两者的 kernel 默认会串行排队执行。开启 NVIDIA MPS（Multi-Process Service）后，两个 worker 组可以并发执行，并通过按组配额限制各自可用的 GPU SM 比例。

在 RLinf 中使用 MPS GPU 共享只需两步：

1. （可选）对训练配置运行 ``toolkits/auto_mps_tuning/tuning.py``，搜索当前 GPU 与负载下的最优 SM 配额，并评估关闭流水线（``pipeline_stage_num: 1``）是否更快。
2. 在训练 YAML 的 ``cluster.mps`` 中填写需要接入 MPS 的 worker 组及可选 SM 百分比上限（省略或设为 ``null`` 默认 100），随后照常启动训练。

适用场景
--------

满足以下条件时适合开启 MPS GPU 共享：

- ``env`` 与 ``rollout`` 共卡部署在同一组 NVIDIA GPU 上，且 ``rollout.pipeline_stage_num >= 2``。
- 仿真器在 env worker 进程内直接执行 CUDA kernel（如 ManiSkill），且仿真与推理单独运行时均未占满全部 SM。
- 训练时长足够长，rollout 加速收益能够覆盖一次性的离线调优开销。

以下场景不建议开启 MPS：

- 使用 CPU 或子进程仿真器（如 LIBERO、CALVIN、Habitat），env worker 进程内不会执行 GPU 仿真 kernel。
- ``env`` 与 ``rollout`` 分别部署在不同 GPU 上的分离式部署。
- 当前显存占用已接近上限（env 与 rollout 并发执行会提高峰值显存）。
- 调优耗时高于训练本身的短时调试任务。

前提条件
--------

- 单节点部署，且为 Volta 及以上架构的 NVIDIA GPU（暂不支持 MIG 设备）。
- ``PATH`` 中可执行 ``nvidia-smi`` 与 ``nvidia-cuda-mps-control``。
- 使用进程内 CUDA 仿真器（如 ManiSkill）。

快速开始
--------

第一步：搜索最优 MPS 配额（可选）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

对任意包含至少两个 rollout pipeline stage 的共卡同步具身配置运行调优脚本，无需提前在 YAML 中启用 ``cluster.mps``：

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py \
     --config-name maniskill_ppo_mlp \
     rollout.pipeline_stage_num=2

若配置文件位于 ``examples/embodiment/config`` 之外，可传入 ``--config-path`` 与 ``--config-name``\ （以及任意调优参数或 Hydra 覆盖项）：

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py \
     --config-path tests/e2e_tests/embodied \
     --config-name maniskill_ppo_mlp_mps

默认设置下，调优会在 ``runner.logger.log_path`` 下的独立目录 ``mps_tuning/runs/`` 中运行约 30 轮以内的短窗口与完整窗口试验，成功后更新 ``mps_tuning/recommendation.json`` 并输出可直接复制的 YAML 片段：

- 若 MPS 100/100 慢于无 MPS 基线，调优脚本会建议保持 ``cluster.mps.enabled: false``。
- 完成完整窗口 MPS 验证后，脚本还会运行一轮 ``rollout.pipeline_stage_num: 1`` 的无 MPS 完整窗口验证。若该配置在当前环境数下发生 OOM，脚本会记录告警并保留最优 MPS 配额；若 ``pipeline_stage_num: 1`` 更快，则建议改用 ``rollout.pipeline_stage_num: 1`` 并关闭 MPS。

第二步：配置配额并启动训练
~~~~~~~~~~~~~~~~~~~~~~~~~~

在训练 YAML 中添加 ``cluster.mps`` 配置（详见 :doc:`具身智能配置说明 <embodiment_config>`）。在 ``worker_groups`` 中，使用显式 worker 组名（需与对应组件的 ``group_name`` 一致）映射各自的 SM 百分比上限（1–100，两组之和无需等于 100）：

.. code-block:: yaml

   cluster:
     num_nodes: 1
     component_placement:
       actor,env,rollout: all
     mps:
       enabled: true
       worker_groups:
         EnvGroup: 100
         RolloutGroup: 89

也可以将 ``worker_groups`` 写成列表（如 ``[EnvGroup, RolloutGroup]`` 或 ``[${env.group_name}, ${rollout.group_name}]``），此时列表中所有组默认使用 100% 配额。使用映射写法时必须填写显式组名，因为 OmegaConf 不会对 YAML 映射的键名做变量插值。

可直接运行的示例：

- ManiSkill MLP 默认 100/100 MPS 配额（无需外部权重）：

.. code-block:: bash

   rlinf train maniskill_ppo_mlp_mps

- ManiSkill OpenPI Pi0.5 的 100/89 MPS 配额示例（运行前需先将 ``examples/embodiment/config/maniskill_ppo_openpi_pi05_mps.yaml`` 中的 ``actor.model.model_path`` 改为本地模型路径）：

.. code-block:: bash

   rlinf train maniskill_ppo_openpi_pi05_mps

自动调优命令行参数
------------------

可通过命令行选项直接向 ``toolkits/auto_mps_tuning/tuning.py`` 调整调优预算：

.. list-table:: 自动调优命令行参数
   :header-rows: 1
   :widths: 32 12 56

   * - 参数
     - 默认值
     - 说明
   * - ``--warmup-windows``
     - 1
     - 每轮短搜索试验中不计入统计的预热窗口数。
   * - ``--measure-windows``
     - 2
     - 每轮短搜索试验中计入统计的测量窗口数（取中位数）。
   * - ``--window-chunks``
     - 4
     - 短搜索试验中每个 epoch 的动作块数，不超过完整 epoch；设为 ``none`` 时使用完整 epoch。
   * - ``--validation-warmup-windows``
     - 1
     - 完整窗口验证阶段的预热 epoch 数。
   * - ``--validation-windows``
     - 1
     - 完整窗口验证阶段的测量 epoch 数，使用耗时中位数。
   * - ``--min-percentage``
     - 10
     - 配额搜索下限，单位为百分比。
   * - ``--max-trials``
     - 24
     - MPS 短测次数上限，包含 100/100 对照；无 MPS 基线与完整窗口验证另计。
   * - ``--trial-timeout-s``
     - 3600
     - 每轮试验的超时秒数，包含初始化和测量。

兼容性与限制
------------

- 托管 MPS 仅支持单节点 NVIDIA GPU 集群（``cluster.num_nodes: 1``）。只有 ``cluster.mps.worker_groups`` 中列出的 worker 组会接入私有 MPS daemon，未列出的组（例如 ``ActorGroup``）会绕过 MPS。
- 使用子进程或 CPU 仿真器（如 LIBERO、CALVIN、Habitat）时，env worker 进程内不会创建 CUDA 上下文，会在 MPS 接入校验阶段超时。
- 自动调优要求所分配的 GPU 同构、env 与 rollout 的 placement 相同、单环境 ``env.train`` 配置、rollout 至少有两个 pipeline stage，且使用基于 HuggingFace 后端的标准同步具身训练 rollout。
- 对于 ``runner.use_training_pipeline``、异构多环境配置、reward model、ART、ReFL、SuperMimic、RLT、prefix off-policy 训练或其他进程内 CUDA rollout 后端（如 PhyAI engine），可直接在训练 YAML 中配置 ``cluster.mps``，无需运行自动调优脚本；子进程 rollout 后端（如 SGLang）暂不支持。
- 校准使用冻结权重，整体训练收益需结合端到端单步耗时评估。

输出产物
--------

自动调优产物均写入 ``runner.logger.log_path`` 目录下。每次运行都会使用独立时间戳目录保存试验记录，不会删除历史结果，且仅在调优完成后原子更新顶层推荐文件：

.. list-table:: MPS 自动调优输出路径
   :header-rows: 1
   :widths: 48 52

   * - 路径（相对于 ``runner.logger.log_path``）
     - 说明
   * - ``mps_tuning/recommendation.json``
     - 最近一次成功调优的结论及推荐的 ``cluster.mps`` / ``pipeline_stage_num`` 配置。
   * - ``mps_tuning/runs/<run_id>/recommendation.json``
     - 该次调优归档的推荐结论。
   * - ``mps_tuning/runs/<run_id>/resource_probe/resources.json``
     - 实测的 MPS 百分比与 GPU SM 上限映射。
   * - ``mps_tuning/runs/<run_id>/<trial>/run.log``
     - 单轮校准试验的 worker 输出日志。
   * - ``mps_tuning/runs/<run_id>/<trial>/measurement.json``
     - 单轮试验记录的窗口与服务耗时中位数。
   * - ``mps_tuning/runs/<run_id>/<trial>/input.yaml``
     - 单轮试验使用的解析配置。
