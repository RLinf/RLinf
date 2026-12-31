RUA 白盒 Agent（Qwen3.8-27B）
=============================

本实践使用 RLinf 的 :doc:`具身智能体 <index>` 架构，通过在线强化学习在 LIBERO 与双臂 RoboDojo 上将 ``Qwen3.8-27B`` 训练为 **RUA（Robot-Use Agent）白盒 Agent**。与黑盒连续动作头不同，白盒 Agent 读取叠加坐标标尺的多视角相机画面、基座坐标系机械臂位姿与结构化执行反馈，在 ``<think>`` 内显式推理，再输出透明可解释的 JSON 感知或运动工具调用，交由环境服务后端的闭环控制器执行。

概览
----

在稀疏 0/1 终局奖励、长度正则 GRPO 与闭环多环境配额下，端到端训练推理型 VLM 完成多轮单臂与双臂桌面操作任务。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 环境
      :text-align: center

      LIBERO（``libero_gso``、``libero_all``）· RoboDojo（ARX X5）

   .. grid-item-card:: 算法
      :text-align: center

      GRPO（``grpo_dynamic`` + ``reinforce``）· DAPO 过滤 · Score centering

   .. grid-item-card:: 任务
      :text-align: center

      多轮单臂与双臂桌面操作

   .. grid-item-card:: 硬件
      :text-align: center

      单机（8 × B300）· 2 机（16 × 80 GB+ GPU）

| **你将完成：** 安装环境 → 下载 ``Qwen3.8-27B`` → 启动 Ray（多机）→ 启动训练 → 观察 ``rollout/episode_success``。
| **前置条件：** :doc:`环境安装 </rst_source/start/installation>` · :doc:`多节点 Ray 集群 </rst_source/guides/multi_node>`\ （多机配置）· 所有节点共享可见的存储目录。

单条轨迹中，智能体读取带 0–1000 边框坐标标尺的相机画面、舍入后的基座坐标系机械臂位姿以及结构化执行反馈，在 ``<think>`` 内推理并输出一个 JSON 工具调用——既可调用零步 3D 深度查询工具，也可发出闭环运动指令。环境服务在后端运行闭环控制，直到机械臂到位、受阻停滞、任务成功或原生步数预算耗尽，随后将新观测以 loss mask = 0 追加到上下文中继续下一轮，直至任务结束。

本实践背后的分离式异步采样与训练数据面见 :doc:`../../concepts/session_server_architecture` 与 :doc:`index`。

任务
~~~~

.. list-table::
   :header-rows: 1
   :widths: 16 24 32 28

   * - 环境
     - 任务 / 任务集
     - 配置
     - 侧重点
   * - LIBERO
     - ``libero_gso``\ （Goal、Spatial、Object，共 30 任务）
     - ``libero_gso_grpo_qwen3_8_sglang.yaml``
     - 第一阶段 2 机默认配置（16 卡：8 卡 Actor + 8 卡 TP8 采样，每步 16 组，80k 预算，开启 top-K score centering）
   * - LIBERO
     - ``libero_gso``\ （Goal、Spatial、Object，共 30 任务）
     - ``libero_gso_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 第一阶段单机 8 × B300 配置（4 卡 Actor + 4 卡 2 个 TP2 副本并开启 3 步 NEXTN MTP，每步 16 组）
   * - LIBERO
     - ``libero_all``\ （Goal、Spatial、Object、Long，共 40 任务）
     - ``libero_all_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 第二阶段单机 8 × B300 课程训练，从第一阶段导出的 HF 权重热启（``lr: 5e-7``，``clip_grad: 0.5``，``max_turns: 100``）
   * - LIBERO + RoboDojo
     - ``libero_all``\ （40 任务）+ ``general_pickup``、``align_blocks``
     - ``libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 第三阶段单机 8 × B300 跨本体混训（4 卡 Actor + 2 卡 SGLang TP1 + 2 卡 RoboDojo Isaac Sim，闭环 1:1 ``task_quotas``）

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - 字段
     - 说明
   * - 观测
     - 多视角 512x512 RGB 图像（LIBERO：旋转 180° 的 ``[agentview]`` 与 ``[wrist]``；RoboDojo ARX X5：``[head]``、``[left_wrist]``、``[right_wrist]``）及可选 ``0..1000`` 坐标标尺，加上基座坐标系下舍入后的机械臂位姿（厘米与弧度）、夹爪宽度与结构化执行反馈（``outcome``、``actual_delta_cm``、``gripper_status``、``budget_left_pct``）。
   * - 工具与动作
     - 一个 ``json`` 代码块包含单个工具调用：零步深度查询 ``pixel_to_3d``\ （将 1–4 个归一化图像点经标定 RGB-D 深度反投影至机器人基座厘米坐标）、可选 ``zoom_crop``，或闭环运动指令 ``move_to``、``move_delta``、``set_gripper``\ （``open`` / ``close``，双臂 RoboDojo 支持 ``left`` / ``right`` / ``both``）。格式错误在 ``max_format_errors_per_episode`` 次内返回错误提示供重试，超限后结束并计 ``0.0`` 奖励。
   * - 奖励
     - 失败轨迹严格保持 ``0.0``\ （保留 DAPO 等奖励组过滤；可选配置 ``dense_reward_weight`` 开启严格低于完全成功奖励的阶段进度塑形）；成功轨迹为 ``1.0`` 减去超过 ``length_target_tokens`` 后的有界线性长度惩罚（``length_penalty_alpha: 0.15``），配合 ``grpo_std_floor: 0.25`` 与 ``seq-mean-token-mean`` 损失聚合。
   * - 提示词
     - 按本体定制的系统提示词定义坐标系、相机朝向、标尺规范与工具格式，每轮追加观测 JSON 与带相机标签的新帧（或纯文本工具回复）。LIBERO 指令中的左右方向已做镜像，与旋转后的相机画面一致。

安装与运行
----------

.. include:: ../embodied/_setup_common.rst

2 机默认配置需先拉起多节点 Ray 集群，并在每个节点执行 ``ray start`` 前导出唯一的 ``RLINF_NODE_RANK``\ （头节点为 ``0``，工作节点为 ``1``）。单机 8 × B300 配置会自动拉起本地 Ray 实例。

.. tab-set::

   .. tab-item:: 第一阶段（LIBERO-GSO）
      :sync: stage1

      **1. 安装环境**

      安装包含 LIBERO 与 SGLang ``0.5.22``\ （CUDA 13 wheel）的具身 Qwen3.8 环境，并在每个节点激活：

      .. code-block:: bash

         pip install rlinf-cli
         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         rlinf install embodied --model qwen3_8 --env libero && source .venv/bin/activate

      **2. 下载模型**

      将 ``Qwen/Qwen3.8-27B`` 下载到所有节点共享可见的目录（启动脚本默认导出 ``HF_HUB_OFFLINE=1`` 与 ``TRANSFORMERS_OFFLINE=1``）：

      .. code-block:: bash

         hf download Qwen/Qwen3.8-27B --local-dir ./Qwen3.8-27B

      **3. 启动训练**

      .. list-table::
         :header-rows: 1
         :widths: 28 40 32

         * - 场景
           - 配置（``examples/embodiment/config/``）
           - 说明
         * - 2 机默认（16 卡）
           - ``libero_gso_grpo_qwen3_8_sglang.yaml``
           - ``cluster.num_nodes: 2``，8 卡 Actor + 8 卡 TP8 采样，每步 16 组，80k 预算
         * - 单机 8 × B300（275 GB）
           - ``libero_gso_grpo_qwen3_8_sglang_b300_8gpu.yaml``
           - ``cluster.num_nodes: 1``，4 卡 Actor + 4 卡采样（2 个 TP2 副本 + NEXTN MTP），每步 16 组

      使用本地模型路径启动单机 8 × B300 第一阶段训练：

      .. code-block:: bash

         MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
           rlinf train libero_gso_grpo_qwen3_8_sglang_b300_8gpu \
           actor.model.model_path=$PWD/Qwen3.8-27B \
           rollout.model.model_path=$PWD/Qwen3.8-27B \
           actor.tokenizer.tokenizer_model=$PWD/Qwen3.8-27B

      或在 2 机集群头节点启动 16 卡默认配置：

      .. code-block:: bash

         rlinf train libero_gso_grpo_qwen3_8_sglang \
           actor.model.model_path=$PWD/Qwen3.8-27B \
           rollout.model.model_path=$PWD/Qwen3.8-27B \
           actor.tokenizer.tokenizer_model=$PWD/Qwen3.8-27B

      .. dropdown:: 进阶配置（可选）

         按集群规模、工具选项或显存余量调整 YAML 时，重点修改下表字段：

         .. list-table::
            :header-rows: 1
            :widths: 22 40 38

            * - 类别
              - 配置项
              - 说明
            * - 节点划分与步数
              - ``cluster.num_nodes``、``cluster.component_placement``、``runner.max_steps``、``runner.seq_length``
              - 将 ``actor`` 与 ``rollout`` 放在互不重叠的 GPU 上；异步模式下 ``reward`` 与 ``rollout`` 共用卡号。
            * - 工具与反馈
              - ``tools.embodied_env.enable_depth_tools``、``tools.embodied_env.overlay_coord_ruler``、``agentloop.max_query_turns_per_episode``
              - 保持深度查询与坐标标尺开启以获得精确 3D 定位；长程任务集可适当调高查询上限。
            * - 长度控制与 GRPO
              - ``agentloop.length_penalty_alpha``、``agentloop.length_target_tokens``、``algorithm.grpo_std_floor``、``algorithm.loss_agg_func``
              - 使用 ``seq-mean-token-mean`` 与 ``grpo_std_floor: 0.25``，防止全成功组把微小长度差异放大为过大梯度。
            * - 多环境闭环配额
              - ``rollout_buffer.task_bucket_key``、``rollout_buffer.task_quotas``
              - 按环境分别设置 ``batch_groups``、``max_inflight_groups``、``max_ready_groups`` 及可选下限 ``min_batch_groups``，防止快环境饿死慢仿真器并确保发往各 Actor DP rank 的批次配比均衡交错。
            * - 缓冲与滞后上限
              - ``rollout_buffer.max_inflight_groups``、``rollout_buffer.max_buffered_groups``、``agentloop.max_actor_accept_staleness``
              - 让推理引擎保持满载，同时约束 policy 滞后。
            * - 多模态缓存与磁盘卸载
              - ``session_server.use_media_urls``、``rollout.sglang.mm_preprocess_cache_size_mb``、``session_server.disk_offload``
              - 通过内容寻址 ``/media/<sha256>`` URL 配合 SGLang 多模态预处理缓存跨轮复用 KV/GDN 与视觉预处理缓存，并用 ``session_server.disk_offload`` 自动落盘超限数据块。
            * - 组过滤与 score centering
              - ``algorithm.down_sampling.down_sampling_config.reject_equal_reward``、``algorithm.score_centering``、``session_server.topk_log_probs``
              - 开启 DAPO 零方差组过滤；保持 ``score_centering: True`` 与 ``topk_log_probs: 32`` 开启。

   .. tab-item:: 第二阶段（LIBERO-All）
      :sync: stage2

      **1. 导出第一阶段权重**

      将第一阶段最佳 FSDP Actor checkpoint 导出为 HuggingFace safetensors 目录（例如 ``./stage1_hf_ckpt``），使第二阶段以全新优化器状态与更低学习率启动。

      **2. 启动训练**

      .. list-table::
         :header-rows: 1
         :widths: 28 40 32

         * - 场景
           - 配置（``examples/embodiment/config/``）
           - 说明
         * - 单机 8 × B300（LIBERO-All）
           - ``libero_all_grpo_qwen3_8_sglang_b300_8gpu.yaml``
           - 40 任务（Goal + Spatial + Object + Long），``lr: 5e-7``，``clip_grad: 0.5``，``max_turns: 100``，``length_target_tokens: 16000``

      从导出的第一阶段 HF 权重启动 ``libero_all`` 训练：

      .. code-block:: bash

         MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
           rlinf train libero_all_grpo_qwen3_8_sglang_b300_8gpu \
           actor.model.model_path=$PWD/stage1_hf_ckpt \
           rollout.model.model_path=$PWD/stage1_hf_ckpt \
           actor.tokenizer.tokenizer_model=$PWD/stage1_hf_ckpt

   .. tab-item:: 第三阶段（LIBERO + RoboDojo）
      :sync: stage3

      **1. 导出第二阶段权重并准备 RoboDojo 隔离环境**

      将第二阶段 FSDP Actor checkpoint 导出为 HuggingFace safetensors 目录（例如 ``./stage2_hf_ckpt``），并准备好隔离的 RoboDojo Isaac Sim 虚拟环境（例如 ``.venv-robodojo``）。

      **2. 启动训练**

      以闭环 1:1 ``task_quotas`` 启动 ``libero_all`` 与双臂 ARX X5 RoboDojo（``general_pickup``、``align_blocks``）跨本体混训：

      .. code-block:: bash

         MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
           ROBODOJO_ASSETS_ROOT=$PWD/robodojo_assets \
           ROBODOJO_SOURCE_ROOT=$PWD/RoboDojo \
           rlinf train libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu \
           envs.robodojo.cohort_python=$PWD/.venv-robodojo/bin/python \
           actor.model.model_path=$PWD/stage2_hf_ckpt \
           rollout.model.model_path=$PWD/stage2_hf_ckpt \
           actor.tokenizer.tokenizer_model=$PWD/stage2_hf_ckpt

可视化与结果
------------

启动 TensorBoard（``tensorboard --logdir logs/``，指标说明见 :doc:`训练指标 <../../reference/metrics>`）以观察训练状态：

- **采样表现：** ``rollout/episode_success``、``rollout/libero/episode_success``、``rollout/robodojo/episode_success`` 与 ``rollout/gen_tokens``。
- **缓冲区与数据面：** ``rollout/buffer/dropped_equal_reward``、``rollout/buffer/task/<env>/buffered`` 与 ``rollout/session_server/payload_queued_groups``\ （本地排队的组数稳定贴近缓冲区大小，说明被过滤掉的多模态组已及时释放采样节点内存）。
- **优化稳定性：** ``train/actor/grad_norm`` 与 ``train/actor/sc_train_head_mass``。

.. list-table::
   :header-rows: 1
   :widths: 34 24 42

   * - 配置
     - 硬件
     - 实测运行参考
   * - ``libero_gso_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 单机（8 × 275 GB B300）
     - 第一阶段（Step 64，每任务 50 trials）：**53.93%** LIBERO-GSO ID（Goal 58.8%、Spatial 50.4%、Object 52.6%，共 1,500 集）与 **17.60%** 零样本 LIBERO-10 OOD（500 集），LIBERO-All 44.85%（基座 7.65%），格式错误率 0.018 次/集。
   * - ``libero_all_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 单机（8 × 275 GB B300）
     - 第二阶段（Step 200，共 2,000 集）：**65.35%** LIBERO-All（Goal 74.0%、Spatial 87.0%、Object 73.6%、LIBERO-10 26.8%），**48.66%** LIBERO-Pro（4 类扰动，3,200 集），**49.86%** LIBERO-Plus（7 类扰动，2,800 集）。
   * - ``libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu.yaml``
     - 单机（8 × 275 GB B300）
     - 第三阶段（Step 136）：**84.8%** RoboDojo 严格未见 ``layout_set=0`` 宏平均（``general_pickup`` 84.6%、``align_blocks`` 85.0%，基座 7.7%），**63.05%** LIBERO-All（37/40 任务破零），**50.89%** LIBERO-Plus（较二阶段 +1.03 pp），以及 **18.0%** RoboDojo 4 未见任务零样本成功率（基座 4.7%）。

常见问题
--------

**工作节点加入 Ray 时报 ``InvalidAuthToken``**
   Ray 2.60 及以上版本在未配置共享 token 时会拒绝未认证加入；在所有节点执行 ``ray start`` 前导出 ``RAY_AUTH_MODE=disabled``。

**actor GPU 显存溢出（OOM）**
   保持 ``actor.fsdp_config.enable_gradient_accumulation: False`` 与 ``actor.fsdp_config.gradient_checkpointing_use_reentrant: False``，让 FSDP2 在每个 micro-batch 逐层归约梯度；训练长程 ``libero_all`` 或三相机 RoboDojo 序列时可调低 ``actor.fsdp_config.activation_cpu_offload_gpu_limit_gb``。

**采样在凑满一个批次前长时间卡住**
   调高 ``rollout.max_running_requests`` 或 ``rollout_buffer.max_inflight_groups`` 时，同步调大 ``rollout.sglang.max_mamba_cache_size``，确保活跃多轮轨迹有足够的循环状态槽位。

延伸阅读
--------

- :doc:`../../concepts/session_server_architecture`：了解 Session Server 控制面 / 数据面分离架构与单组多轮生命周期。
- :doc:`index`：浏览具身智能体示例与适用场景。
- :doc:`../../guides/async_agentic`：调整准入上限、滞后上限与权重同步暂停模式。
- :doc:`../../guides/session_server`：配置 session server、payload 分片、磁盘卸载、媒体 URL 缓存与路由策略。
- :doc:`../../guides/multi_node`：多节点 Ray 集群与 ``RLINF_NODE_RANK`` 配置说明。
- :doc:`../../reference/metrics`：查看 rollout、policy 滞后与训练指标。
