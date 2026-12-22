RPent R1 具身 Agent 训练
========================

使用 RLinf 的共卡异步 GRPO 流程与 `RPent <https://github.com/RLinf/RPent>`__ 的 R1 episode 运行时，训练多轮视觉语言机械臂操作 Agent。RPent 负责提示词构造、上下文压缩、工具校验以及单实例仿真服务；RLinf 负责 OpenAI 会话的 token 与 logprob 组装、活跃 episode 调度以及策略更新。

.. note::

   当前配方通过 HTTP 连接外部启动的 ``rpent-r1 serve`` 仿真端点。后续基于 :doc:`环境服务 </rst_source/concepts/env_server>` 的集群托管与仿真器 GPU 调度将直接接入同一运行时，训练流程保持不变。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Qwen3.5-4B · Qwen3.8-27B

   .. grid-item-card:: 算法
      :text-align: center

      共卡异步 GRPO · TIS / IcePop

   .. grid-item-card:: 环境
      :text-align: center

      RPent R1 仿真器（LIBERO、RoboTwin 等）

   .. grid-item-card:: 硬件
      :text-align: center

      4 卡（单环境）· 64–128 卡（多环境）

| **你将完成：** 安装 RLinf 与 RPent → 启动仿真端点 → 准备 JSONL 任务清单与模型权重 → 启动训练 → 在 TensorBoard 查看指标。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · :doc:`异步 Agent RL </rst_source/guides/async_agentic>` · :doc:`Session Server </rst_source/guides/session_server>`。

安装与运行
----------

中国大陆用户在 ``rlinf install`` 末尾追加 ``--use-mirror``，并在下载权重前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。通用字段说明见 :doc:`训练配置 </rst_source/reference/configuration>`。

.. tab-set::

   .. tab-item:: 单环境（4 卡）

      **1. 安装环境**

      在训练环境中安装 RLinf agentic 依赖与 HTTP/OpenAI 客户端包，并参考 `RPent 仓库 <https://github.com/RLinf/RPent>`__ 在对应环境中安装 ``rpent`` 包及目标仿真器（例如 LIBERO）：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic --model megatron && source .venv/bin/activate
         uv pip install httpx openai

      **2. 启动仿真端点**

      在仿真环境中启动一个或多个 ``rpent-r1 serve`` 进程，并确认 ``/health`` 返回健康状态与正整数容量：

      .. code-block:: bash

         rpent-r1 serve --robot libero --host 0.0.0.0 --port 28561
         curl http://127.0.0.1:28561/health

      单个进程一次服务一局 episode。在集群托管上线前，如需更高并发，可在不同端口启动多个进程，并将地址列表或逗号分隔字符串填入 ``env.rpent.libero.endpoints``。

      **3. 准备数据与权重**

      训练 JSONL 每行包含一条提示词与一个 JSON 编码的任务清单（标明环境名称与任务套件、任务编号、随机种子等参数）。导出本地路径环境变量：

      .. code-block:: bash

         export RPENT_MODEL_PATH=./models/Qwen3.5-4B-SFT
         export RPENT_DATA_ROOT=./rpent_data
         export LIBERO_POOL_URL=http://127.0.0.1:28561

      **4. 启动训练**

      使用 ``examples/agent/rpent/config/train_qwen3.5_4b_rpent_libero.yaml`` 启动 4 卡 LIBERO 训练（若仅做单槽位快速验证，可在配置中将 batch size 与 episode 配额调为 1）：

      .. code-block:: bash

         rlinf train rpent/train_qwen3.5_4b_rpent_libero \
           runner.output_dir=./results

      请在 ``env.rpent.libero.endpoints`` 中提供不少于 ``sampling_episodes`` 的健康仿真槽位。启动阶段会探测所有 ``/health`` 端点，总健康容量不足时会立即报错退出。

   .. tab-item:: 多环境（64–128 卡）

      **1. 安装环境**

      在训练节点安装相同的 RLinf agentic 依赖，并在独立仿真节点部署各环境的 RPent 仿真服务池：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic --model megatron && source .venv/bin/activate
         uv pip install httpx openai

      **2. 配置服务池与路径**

      在训练节点设置权重目录、数据集根目录与仿真主机地址：

      .. code-block:: bash

         export RPENT_MODEL_PATH=./models/Qwen3.8-27B
         export RPENT_DATA_ROOT=./rpent_data
         export RPENT_ENV_HOST=127.0.0.1

      **3. 启动 Stage 1 或 Stage 2 训练**

      Stage 1 配方默认需要 **8 节点（64 张训练卡，``cluster.num_nodes=8``）** 与独立仿真主机，Stage 2 需要 **16 节点（128 张训练卡，``cluster.num_nodes=16``）**\ （多机集群启动方法见 :doc:`多机训练 </rst_source/guides/multi_node>`）。启动默认开启推理侧 MTP 的 Stage 1 训练：

      .. code-block:: bash

         rlinf train rpent/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu \
           runner.output_dir=./results

.. dropdown:: 参考配置与关键参数

   ``examples/agent/rpent/config/`` 下提供四份参考配置：

   .. list-table::
      :header-rows: 1
      :widths: 38 18 44

      * - 配置文件
        - 规模
        - 用途
      * - ``train_qwen3.5_4b_rpent_libero.yaml``
        - 4 卡（单环境）
        - 最小单环境共卡异步 GRPO + TIS/IcePop 配方
      * - ``train_qwen3.5_4b_rpent_libero_robotwin.yaml``
        - 4 卡（双环境）
        - 双环境混合配方，验证每任务配额下限、上限与路由
      * - ``train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu.yaml``
        - 64 训练卡（5 环境）
        - Stage 1 五环境混合配方，开启推理侧 MTP
      * - ``train_qwen3.8_27b_rpent_async_grpo_stage2_7env_128gpu.yaml``
        - 128 训练卡（7 环境）
        - Stage 2 七环境混合配方，开启自适应难度采样

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - 配置组
        - 作用
      * - ``env.rpent.<name>``
        - 配置各环境仿真端点列表、JSONL 数据路径、episode 配额以及可选的步数与图像分辨率覆盖项。
      * - ``agentloop.history_compaction``
        - 配置传给 RPent 压缩器的上下文窗口、token 上限及保留轮次/图像数；建议搭配 ``session_server.strict_chat_prefix: true``。
      * - ``agentloop.*_penalty``
        - 配置响应截断惩罚、协议错误惩罚、长度惩罚以及过程奖励环境列表。
      * - ``rpent_algo=bypass``
        - 关闭重算与 TIS 的轻量调试覆盖组（默认使用 ``rpent_algo=tis``）。

可视化与结果
------------

使用 TensorBoard 查看日志与训练曲线；W&B / SwanLab 配置见 :doc:`训练指标 </rst_source/reference/metrics>`：

.. code-block:: bash

   tensorboard --logdir ./results

重点核对以下三组指标以确认端到端链路正常：

- **任务表现：** ``rpent/`` 前缀下的全局及分环境成功率、平均塑形奖励与未惩罚任务奖励。
- **单局健康度：** ``rpent/`` 前缀下的平均轮数、响应截断率、协议错误率与非法工具调用率。
- **调度与前缀复用：** ``rollout/buffer/`` 下的活跃 episode 数与准入等待统计，以及 ``session_server/`` 下的前缀复用与历史改写计数。
