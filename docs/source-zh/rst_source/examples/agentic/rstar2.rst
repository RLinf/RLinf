rStar2 强化学习
===============

复现 `rStar2-Agent: Agentic Reasoning Technical Report <https://arxiv.org/abs/2508.20722>`__ 中的多轮代码执行强化学习实验，在 RLinf 中用内置沙箱 Python 环境训练 Qwen2.5-7B-Instruct 解答数学题。默认配置训练 150 步后，RLinf 在 AIME 24、AIME 25 与 Math 500 上达到 **45.79** 的平均准确率。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Qwen2.5-7B-Instruct

   .. grid-item-card:: 算法
      :text-align: center

      GRPO（多轮工具调用 RL）

   .. grid-item-card:: 工具
      :text-align: center

      沙箱 Python 环境 · Math-Verify

   .. grid-item-card:: 硬件
      :text-align: center

      8×H100（Megatron）

| **你将完成：** 安装依赖 → 下载模型并生成数据 → 运行 ``rlinf train``。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · 代码执行沙箱需安装 ``bwrap``\ （bubblewrap）或 Docker。

安装与运行
----------

中国大陆用户在 ``rlinf install`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。

.. tab-set::

   .. tab-item:: Qwen2.5-7B-Instruct（Megatron · 8×H100）

      **1. 安装环境**

      安装 agentic 环境与数学奖励依赖：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate
         uv pip install math-verify sympy pylatexenc

      **2. 下载模型并准备数据**

      下载基础模型并生成处理后的训练数据（默认输出到 ``./dapo/train.jsonl``）：

      .. code-block:: bash

         hf download Qwen/Qwen2.5-7B-Instruct --local-dir ./Qwen2.5-7B-Instruct
         python examples/agent/rstar2/data_process/process_train_dataset.py

      **3. 启动训练**

      训练开始时，RLinf 自动拉起内置的沙箱 Python 环境，退出时自动清理。传入模型和数据集路径，运行 ``rstar2-qwen2.5-7b-megatron.yaml``：

      .. code-block:: bash

         rlinf train rstar2/rstar2-qwen2.5-7b-megatron \
           rollout.model.model_path=./Qwen2.5-7B-Instruct \
           'data.train_data_paths=["./dapo/train.jsonl"]'

      .. dropdown:: 进阶配置（可选）

         **沙箱后端：** 默认配置使用 ``bwrap`` 隔离 Python 执行并禁用网络。如果运行在禁用 ``bwrap`` 用户命名空间的容器内，可传入 ``sandboxes.python_exec.type=container`` 改用 Docker（默认镜像 ``python:3.11-slim``）；受信任的本地调试可传入 ``sandboxes.python_exec.type=local`` 跳过操作系统隔离。更多容器镜像、CPU 与内存限制配置见 :doc:`环境服务与隔离 </rst_source/guides/env_server>`。

         **常驻执行服务：** 如需在多次训练间复用代码执行服务或部署到独立 CPU 节点，运行下方命令启动服务，并在 ``rlinf train`` 中传入 ``env.train.endpoint=http://127.0.0.1:8000``\ （跨节点时替换为服务节点 IP）：

         .. code-block:: bash

            rlinf env serve --config rstar2/rstar2-qwen2.5-7b-megatron --port 8000

         修改 ``examples/agent/rstar2/config/rstar2-qwen2.5-7b-megatron.yaml`` 时，保持 ``algorithm.recompute_logprobs: False`` 与 ``algorithm.shuffle_rollout: False``。

可视化与结果
------------

运行 ``tensorboard --logdir ../results`` 查看 reward 与响应长度曲线；更多指标与 W&B/SwanLab 配置见 :doc:`训练指标 </rst_source/reference/metrics>`。

下图和表格展示默认配置训练 150 步后 RLinf 与 Verl 的效果对比。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rstar2-RLinf-7b.jpg
   :width: 80%
   :align: center
   :alt: Qwen2.5-7B-Instruct in RLinf

   Qwen2.5-7B-Instruct in RLinf

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rstar2-Verl-7b.jpg
   :width: 80%
   :align: center
   :alt: Qwen2.5-7B-Instruct in Verl

   Qwen2.5-7B-Instruct in Verl

.. list-table:: **7B 模型验证结果（150 步）**
   :header-rows: 1
   :widths: 35 15 15 15 20

   * - 框架
     - AIME 24
     - AIME 25
     - Math 500
     - 平均值
   * - `RLinf <https://github.com/RLinf/RLinf>`_
     - **33.65**
     - 24.11
     - **79.60**
     - **45.79**
   * - `Verl <https://github.com/volcengine/verl>`_
     - 31.77
     - **25.94**
     - 76.20
     - 44.64

**参考：** `rStar2 & veRL-SGLang <https://github.com/volcengine/verl/pull/3397>`__。
