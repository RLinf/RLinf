MPS GPU 共享与自动调优
======================

当环境仿真（``env``）与策略推理（``rollout``）在同一张 NVIDIA GPU 上跨流水阶段共享设备时，两者的 kernel 通常按时间片轮流执行。NVIDIA MPS（Multi-Process Service）支持两者并发执行，配额（quota）则限制每个 worker 组可使用的 GPU 计算单元（SM）上限。

RLinf 可在训练前为 env 和 rollout worker 自动选择配额：先通过短测搜索候选配额，再用完整 rollout epoch 验证，最后以选定配额启动训练。每轮试验都会重新启动 worker；默认配置下，首次训练前最多运行约 30 轮试验，也可能提前结束。如果 MPS 100/100 比无 MPS 短测更慢，则关闭 MPS 直接训练。

完成最优 MPS 配额的完整窗口验证后，还会补测一轮 ``rollout.pipeline_stage_num: 1`` 的无 MPS 完整窗口验证：若当前环境数下触发 OOM，会打印告警提醒用户并保留最优 MPS 方案；若不开启流水线更快，会提醒用户当前配置关闭 ``pipeline_stage_num >= 2`` 更快，并自动关闭 MPS、以单 stage 启动训练。实际最快配置以 ``runner.logger.log_path`` 下最终用于正式训练的 ``training.yaml`` 为准。

适用场景
--------

以下情况适合启用 MPS GPU 共享：

- ``env`` 与 ``rollout`` worker 共置在同一批 NVIDIA GPU 上，且 ``rollout.pipeline_stage_num >= 2``。
- 仿真器在 env worker 进程内执行 CUDA kernel（如 ManiSkill），且仿真与推理单独运行时均未打满 GPU SM。
- 训练时长足够摊薄一次性的训练前校准开销（或在固定配额模式下直接复用已测得的配额）。

以下情况不建议启用 MPS：

- env 与 rollout 采用分离部署（disaggregated placement），各自独占不同 GPU。
- ``rollout.pipeline_stage_num`` 为 ``1``，env 与 rollout 不会并发重叠。
- 仿真器运行在 CPU 或子进程中（如 LIBERO、CALVIN、Habitat），env worker 进程内无 CUDA 上下文。
- 显存已接近上限（并发执行 env 与 rollout kernel 会抬高峰值显存占用）。
- 短时调试任务，校准耗时超过训练本身。

前提条件
--------

- 单节点部署，使用 Volta 或更新架构的 NVIDIA GPU（不支持 MIG 设备）。
- ``PATH`` 中存在 ``nvidia-smi`` 和 ``nvidia-cuda-mps-control``。
- 使用进程内（in-process）CUDA 仿真器（如 ManiSkill）。

快速开始
--------

直接运行免下载外部权重的 ManiSkill MLP 自动调优配置：

.. code-block:: bash

   rlinf train maniskill_ppo_mlp_mps

对于 VLA 任务，先在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05_mps.yaml`` 中修改 ``actor.model.model_path``，将默认占位路径 ``/path/to/model/RLinf-Pi05-ManiSkill-25Main-SFT`` 替换为本地权重目录，再运行：

.. code-block:: bash

   rlinf train maniskill_ppo_openpi_pi05_mps

如需在其他同卡 ManiSkill 配置中启用自动调优（参见 :doc:`具身训练配置 <embodiment_config>`），添加以下字段：

.. code-block:: yaml

   cluster:
     component_placement:
       actor,env,rollout: all

   rollout:
     pipeline_stage_num: 2

   mps:
     enabled: true

``mps.enabled`` 为 false 或省略时，使用普通训练。在硬件与工作负载不变时，可在 ``mps`` 下指定固定配额复用已有结果。两侧百分比各自独立限制对应 worker 组的计算单元上限（取值 1–100，无需相加等于 100）：

.. code-block:: yaml

   mps:
     enabled: true
     env_percentage: 100
     rollout_percentage: 89

填写任意一侧即进入固定配额模式并跳过校准，未填写的一侧默认为 100。两侧均省略或均为 ``null`` 时启用自动调优。

自动调优参数
------------

在 ``mps.auto_tuning`` 下覆盖相应字段即可调整测量预算：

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
     - 每轮试验的超时秒数，包含初始化和测量；退出清理使用单独的超时。

兼容性与限制
------------

- 受管理的 MPS（``mps.enabled: true``）仅支持同步具身训练入口（``examples/embodiment/train_embodied_agent.py``）；异步训练、离线强化学习与独立评测入口会在配置校验阶段直接拒绝 ``mps.enabled: true``。
- 使用子进程或 CPU 仿真器（如 LIBERO、CALVIN、Habitat）时，env worker 进程内不会创建 CUDA 上下文，会在 MPS 接入校验阶段超时。
- 自动调优要求所分配的 GPU 同构、env 与 rollout 的 placement 相同、单环境 ``env.train`` 配置、rollout 至少有两个 pipeline stage，且使用基于 HuggingFace 后端的标准同步具身训练 rollout。
- 使用 ``runner.use_training_pipeline``、异构多环境（``env.train.envs``）、reward model、ART、ReFL、SuperMimic、RLT、prefix off-policy 训练或其他进程内 CUDA rollout 后端（如 PhyAI engine）时请改用固定配额；子进程 rollout 后端（如 SGLang）暂不支持。
- 校准使用冻结权重，整体训练收益需结合端到端耗时评估。

输出产物
--------

校准与训练产物均写入 ``runner.logger.log_path`` 目录下：

.. list-table:: MPS 输出路径
   :header-rows: 1
   :widths: 42 58

   * - 路径（相对于 ``runner.logger.log_path``）
     - 说明
   * - ``run_embodied.log``
     - 主日志，记录各轮试验结果、回退决定、最终配额、耗时和提升。
   * - ``training.yaml``
     - 最终用于正式训练的权威配置（以其中的 ``pipeline_stage_num`` 与 MPS 开关作为实际最快配置为准）。
   * - ``mps_tuning/resource_probe/resources.json``
     - 实测的 MPS 百分比与 GPU SM 上限映射。
   * - ``mps_tuning/<trial>/run.log``
     - 单轮校准试验的 worker 输出日志。
   * - ``mps_tuning/<trial>/measurement.json``
     - 单轮试验记录的窗口与服务耗时中位数。
   * - ``mps_tuning/<trial>/input.yaml``
     - 单轮试验使用的解析配置。
