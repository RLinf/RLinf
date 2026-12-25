MPS GPU 共享与自动调优
======================

环境仿真（``env``）与策略推理（``rollout``）在同一张 NVIDIA GPU 上按流水线阶段共享执行时，两者的 kernel 默认串行排队。NVIDIA MPS（Multi-Process Service）可让两类 kernel 并发执行，并通过配额限制各自可用的 GPU 计算单元（SM）比例。

在 RLinf 中使用 MPS GPU 共享的流程如下：

1. （可选）对训练配置运行调优脚本 ``toolkits/auto_mps_tuning/tuning.py``，搜索适合当前 GPU 与负载的 SM 配额，并对比关闭流水线（``pipeline_stage_num: 1``）的性能。
2. 在训练 YAML 中设置 ``mps.enabled: true`` 及所需的 ``env_percentage`` 与 ``rollout_percentage``；省略或设为 ``null`` 时默认按 100 处理（两侧均省略即 100/100），随后按常规方式启动训练。

适用场景
--------

满足以下条件时适合启用 MPS GPU 共享：

- ``env`` 与 ``rollout`` worker 部署在同一组 NVIDIA GPU 上，且 ``rollout.pipeline_stage_num >= 2``。
- 仿真器在 env worker 进程内直接执行 CUDA kernel（如 ManiSkill），且单靠仿真或单靠推理都无法打满 GPU SM。
- 训练周期足够长，rollout 加速收益可覆盖一次性调优耗时。

以下场景不建议开启 MPS：

- 使用 CPU 或子进程仿真器（如 LIBERO、CALVIN、Habitat），env worker 进程内不执行 GPU 仿真 kernel。
- ``env`` 与 ``rollout`` 分布在独立 GPU 上的分离部署。
- 显存已接近上限的任务（并发执行 env 与 rollout kernel 会抬高峰值显存占用）。
- 短时调试任务，调优耗时超过训练本身。

前提条件
--------

- 单节点部署，使用 Volta 或更新架构的 NVIDIA GPU（不支持 MIG 设备）。
- ``PATH`` 中存在 ``nvidia-smi`` 和 ``nvidia-cuda-mps-control``。
- 使用进程内（in-process）CUDA 仿真器（如 ManiSkill）。

快速开始
--------

第一步：运行配额调优（可选）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

对任意同卡同步具身配置运行调优脚本（无需预先在 YAML 中开启 ``mps.enabled``）：

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-name maniskill_ppo_mlp

如需调优不在 ``examples/embodiment/config`` 目录下的自定义配置，通过 ``--config-path`` 与 ``--config-name`` 指定路径与文件名（支持追加 Hydra 覆盖参数）：

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-path tests/e2e_tests/embodied --config-name maniskill_ppo_mlp_mps

默认设置下，调优最多执行约 30 轮短测与完整窗口验证，结束后将推荐结果保存至 ``runner.logger.log_path`` 下的 ``mps_tuning/recommendation.json`` 并在终端打印可直接复制的 YAML 片段：

- 若 MPS 100/100 慢于无 MPS 基线，脚本建议保持 ``mps.enabled: false``。
- 完整窗口 MPS 验证后，脚本还会补测关闭 MPS 且 ``rollout.pipeline_stage_num: 1`` 的完整窗口基线：若当前环境数下触发 OOM，脚本输出警告并保留最优 MPS 配额；若不开启流水线更快，脚本会提醒将 ``rollout.pipeline_stage_num`` 设为 1 并关闭 MPS。

第二步：配置配额并启动训练
~~~~~~~~~~~~~~~~~~~~~~~~~~

在训练 YAML 中添加 ``mps`` 配置段（参见 :doc:`具身训练配置 <embodiment_config>`）。两侧百分比各自独立限制对应 worker 组的计算单元上限（取值 1–100，无需相加等于 100）：

.. code-block:: yaml

   cluster:
     component_placement:
       actor,env,rollout: all

   rollout:
     pipeline_stage_num: 2

   mps:
     enabled: true
     env_percentage: 100
     rollout_percentage: 89

``mps.enabled`` 为 true 时，省略或设为 ``null`` 的一侧默认使用 100（两侧均省略则使用 100/100）；``mps.enabled`` 为 false 或省略时，使用原生无 MPS 训练。

可直接运行的示例：

- 免下载外部权重的 ManiSkill MLP 示例（默认 100/100 配额）：

.. code-block:: bash

   rlinf train maniskill_ppo_mlp_mps

- ManiSkill OpenPI Pi0.5 示例（预置 100/89 配额；先在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05_mps.yaml`` 中将 ``actor.model.model_path`` 替换为本地权重目录）：

.. code-block:: bash

   rlinf train maniskill_ppo_openpi_pi05_mps

自动调优参数
------------

在 YAML 的 ``mps.auto_tuning`` 下覆盖字段，或在运行 ``tuning.py`` 时通过 Hydra 命令行参数覆盖，即可调整测量预算：

.. list-table:: 自动调优参数
   :header-rows: 1
   :widths: 28 12 60

   * - 参数
     - 默认值
     - 说明
   * - ``warmup_windows``
     - 1
     - 每轮短测的预热窗口数，不计入报告耗时。
   * - ``measure_windows``
     - 2
     - 每轮短测的测量窗口数，使用耗时中位数比较。
   * - ``window_chunks``
     - 4
     - 短测每个 epoch 的 action chunk 数，不超过原始 epoch 长度；``null`` 表示完整 epoch。
   * - ``validation_warmup_windows``
     - 1
     - 完整窗口验证的预热 epoch 数。
   * - ``validation_windows``
     - 1
     - 每轮完整窗口验证的测量 epoch 数，使用耗时中位数。
   * - ``min_percentage``
     - 10
     - 配额搜索下限，单位为百分比。
   * - ``max_trials``
     - 24
     - MPS 短测次数上限，包含 100/100 对照；无 MPS 基线与完整窗口验证另计。
   * - ``trial_timeout_s``
     - 3600
     - 每轮试验的超时秒数，包含初始化和测量。

兼容性与限制
------------

- MPS GPU 共享（``mps.enabled: true``）仅适用于同步具身训练（``examples/embodiment/train_embodied_agent.py``），不支持异步训练、离线强化学习与独立评测。
- 使用子进程或 CPU 仿真器（如 LIBERO、CALVIN、Habitat）时，env worker 进程内不会创建 CUDA 上下文，会在 MPS 接入校验阶段超时。
- 自动调优要求所分配的 GPU 同构、env 与 rollout 的 placement 相同、单环境 ``env.train`` 配置、rollout 至少有两个 pipeline stage，且使用基于 HuggingFace 后端的标准同步具身训练 rollout。
- 对于 ``runner.use_training_pipeline``、异构多环境配置、reward model、ART、ReFL、SuperMimic、RLT、prefix off-policy 训练或其他进程内 CUDA rollout 后端（如 PhyAI engine），可直接在训练 YAML 中配置 MPS 配额，无需运行自动调优脚本；子进程 rollout 后端（如 SGLang）暂不支持。
- 校准使用冻结权重，整体训练收益需结合端到端单步耗时评估。

输出产物
--------

自动调优产物均写入 ``runner.logger.log_path`` 目录下：

.. list-table:: MPS 自动调优输出路径
   :header-rows: 1
   :widths: 44 56

   * - 路径（相对于 ``runner.logger.log_path``）
     - 说明
   * - ``mps_tuning/recommendation.json``
     - 结构化调优结论及推荐的 ``mps`` / ``pipeline_stage_num`` 配置。
   * - ``mps_tuning/resource_probe/resources.json``
     - 实测的 MPS 百分比与 GPU SM 上限映射。
   * - ``mps_tuning/<trial>/run.log``
     - 单轮校准试验的 worker 输出日志。
   * - ``mps_tuning/<trial>/measurement.json``
     - 单轮试验记录的窗口与服务耗时中位数。
   * - ``mps_tuning/<trial>/input.yaml``
     - 单轮试验使用的解析配置。
