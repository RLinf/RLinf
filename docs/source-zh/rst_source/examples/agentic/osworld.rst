OSWorld
=======

在 OSWorld 的 Ubuntu 桌面任务上用异步 GRPO 训练 Qwen3.5-4B。RLinf 通过多模态 Session Server 直接运行上游 OSWorld Agent，并用环境服务管理 Ubuntu KVM 容器。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Qwen3.5-4B

   .. grid-item-card:: 算法
      :text-align: center

      GRPO（异步）

   .. grid-item-card:: 任务
      :text-align: center

      OSWorld（Ubuntu 桌面 GUI）

   .. grid-item-card:: 硬件
      :text-align: center

      单机 8×A100-80GB · 两机 16×A100 + KVM 宿主机

| **你将完成：** 安装 RLinf 与独立 OSWorld 虚拟环境 → 下载 ``Qwen3.5-4B`` 与 ``Ubuntu.qcow2`` → 启动单机或两机异步 GRPO → 在 TensorBoard 查看奖励与训练指标。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · 具备 ``/dev/kvm`` 与 Docker 的 Linux 宿主机（或独立 KVM 宿主机）。

单机模式在一台 8 卡机器上同时运行训练、rollout 与本机 Ubuntu KVM 容器；两机模式将 rollout（节点 0）与训练（节点 1）拆到 16 张 GPU 上，并连接独立 KVM 宿主机上的环境服务。

安装与运行
----------

中国大陆用户在 ``rlinf install`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__，通用配置项见 :doc:`训练配置 </rst_source/reference/configuration>`。

.. tab-set::

   .. tab-item:: 单机训练（8×A100）

      **1. 安装环境**

      安装 RLinf 的 agentic 环境：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate

      在仓库根目录克隆 `OSWorld <https://github.com/xlang-ai/OSWorld>`__ 仓库（基于上游 ``main`` 分支的 ``mm_agents/qwen`` Agent 验证），创建独立 Python 3.10 虚拟环境安装 RLinf 与其依赖，并拉取 Ubuntu KVM 容器镜像：

      .. code-block:: bash

         git clone https://github.com/xlang-ai/OSWorld.git ./OSWorld
         uv venv ./osworld-venv --python 3.10
         uv pip install --python ./osworld-venv/bin/python -e . --no-deps
         uv pip install --python ./osworld-venv/bin/python -r ./OSWorld/requirements.txt aiohttp msgpack pyyaml
         docker pull happysixd/osworld-docker:latest

      **2. 下载模型与镜像**

      下载 Qwen3.5-4B 权重并创建 ``./osworld_vm`` 目录，再按 `OSWorld 仓库 <https://github.com/xlang-ai/OSWorld>`__ 说明下载 ``Ubuntu.qcow2`` 放至 ``./osworld_vm/Ubuntu.qcow2``：

      .. code-block:: bash

         hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B
         mkdir -p ./osworld_vm

      **3. 启动训练**

      使用 ``examples/agent/osworld/config/train_qwen3_5_4b_osworld_async.yaml`` 启动单机 8×A100 异步 GRPO（GPU 0–1 运行 CP=2 actor，GPU 2–7 运行 6 个 SGLang rollout 服务）：

      .. code-block:: bash

         rlinf train osworld/train_qwen3_5_4b_osworld_async \
           rollout.model.model_path=./Qwen3.5-4B \
           env.train.python=./osworld-venv/bin/python \
           'sandboxes.osworld_vm.volumes=["./osworld_vm/Ubuntu.qcow2:/System.qcow2:ro"]' \
           runner.output_dir=./results

      启动成功后，日志会打印 6 个 SGLang worker 通过首次权重校验，随后输出每条轨迹的回合数、奖励与训练步进度。

   .. tab-item:: 两机训练（独立 KVM 宿主机）

      两机配置默认设置 ``cluster.num_nodes: 2``\ （节点 0 运行 rollout 与 Session Server，节点 1 运行 DP=2、CP=4 actor），并将 Ubuntu KVM 容器交给独立 KVM 宿主机执行。GPU 训练节点无需安装 Docker 或开启 ``/dev/kvm``。

      **1. 在 KVM 宿主机安装并启动环境服务**

      在每台 KVM 宿主机克隆 RLinf 与 `OSWorld <https://github.com/xlang-ai/OSWorld>`__，创建独立 OSWorld 虚拟环境，拉取 Ubuntu KVM 镜像，并将 ``Ubuntu.qcow2`` 放至 ``./osworld_vm/Ubuntu.qcow2``：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         git clone https://github.com/xlang-ai/OSWorld.git ./OSWorld
         uv venv ./osworld-venv --python 3.10
         uv pip install --python ./osworld-venv/bin/python -e . --no-deps
         uv pip install --python ./osworld-venv/bin/python -r ./OSWorld/requirements.txt aiohttp msgpack pyyaml
         docker pull happysixd/osworld-docker:latest
         mkdir -p ./osworld_vm

      使用 ``examples/agent/osworld/config/osworld_env_server.yaml`` 启动独立环境服务：

      .. code-block:: bash

         ./osworld-venv/bin/rlinf env serve \
           --venv ./osworld-venv \
           --config examples/agent/osworld/config/osworld_env_server.yaml \
           --split train --host 0.0.0.0 --port 18080

      服务就绪后会输出 ``18080`` 端口监听地址，并在后台预热待命 KVM 容器。

      **2. 在 GPU 节点安装依赖并下载模型**

      在两个 GPU 节点安装 RLinf agentic 依赖，并克隆 ``./OSWorld`` 提供任务清单与上游 Qwen Agent：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate
         git clone https://github.com/xlang-ai/OSWorld.git ./OSWorld

      在仓库根目录下载 Qwen3.5-4B 权重：

      .. code-block:: bash

         hf download Qwen/Qwen3.5-4B --local-dir ./Qwen3.5-4B

      **3. 启动训练**

      在节点 0 设置 ``RLINF_NODE_RANK=0``、节点 1 设置 ``RLINF_NODE_RANK=1`` 并启动 Ray 集群，确保模型权重、``./OSWorld`` 与共享落盘目录在两个 GPU 节点上的路径一致。随后启动训练，将 ``env.train.endpoint`` 指向 KVM 宿主机地址：

      .. code-block:: bash

         rlinf train osworld/train_qwen3_5_4b_osworld_2node_async \
           rollout.model.model_path=./Qwen3.5-4B \
           'env.train.endpoint=["http://10.0.0.10:18080"]' \
           session_server.disk_offload.dir=/mnt/shared/rlinf_osworld_offload \
           runner.output_dir=./results

.. dropdown:: 进阶配置与故障排查

   ``train_qwen3_5_4b_osworld_async.yaml`` 与 ``osworld_env_server.yaml`` 中的常用集群调优项如下：

   .. code-block:: yaml

      sandboxes:
        osworld_vm:
          enforce_resource_limits: false  # 在未委托 cgroup v2 的 DinD / rootless 容器上设为 false

      env:
        train:
          total_num_envs: 24
          warm_size: 8
          warm_concurrency: 8
          shared_url_cache_dir: ./osworld_url_cache  # 可选：任务下载文件的本地共享缓存目录

      agentloop:
        max_turns: 50       # 单条轨迹最大交互轮数
        image_max: 20       # 触发历史折叠前保留的活跃截图数
        fold_size: 10       # 达到 image_max 时一次折叠的最早截图数
        enable_thinking: false

   - **Docker-in-Docker（DinD）cgroup 报错**\ （``openat2 .../pids.max: no such file or directory``）：将 ``sandboxes.osworld_vm.enforce_resource_limits`` 设为 ``false``，改由容器内 QEMU 限制 CPU 与内存，不走 Docker cgroup。
   - **代理任务失败或任务文件下载慢：** 离线桌面训练保持 ``data.osworld.exclude_proxy: true``，将 ``env.train.shared_url_cache_dir`` 指向本地共享缓存目录；开启外网代理时，同时设置 ``NO_PROXY=127.0.0.1,localhost,::1``。
   - **虚拟机槽位不足：** 按并发组数调大 ``env.train.total_num_envs`` 或 ``agentloop.env_allocate_timeout_s``，匹配 KVM 宿主机容量。

可视化与结果
------------

使用 TensorBoard（``tensorboard --logdir ./results``）查看奖励、前缀连续性与 Megatron 训练指标；完整指标定义与 W&B/SwanLab 配置见 :doc:`训练指标 </rst_source/reference/metrics>`。底层运行时说明见 :doc:`环境服务 </rst_source/guides/env_server>`、:doc:`Session Server </rst_source/guides/session_server>` 与 :doc:`异步 Agentic RL </rst_source/guides/async_agentic>`。

下表记录了 ``Qwen3.5-4B`` 在单机 8×A100-80GB 上 2 步快速验证的实测指标（12 个 Ubuntu KVM 容器，``max_turns=8``、``rollout_batch_size=2``、``group_size=4``）。

.. list-table:: **单机 8×A100-80GB 快速验证记录（Qwen3.5-4B）**
   :header-rows: 1
   :widths: 36 22 22 20

   * - 指标
     - Step 0
     - Step 1
     - 说明
   * - ``train/actor/ratio`` / ``ratio_abs``
     - 0.9994 / 0.0081
     - 1.0002 / 0.0069
     - 18K 序列下 logprob 偏差小于 1%
   * - ``train/actor/approx_kl``
     - 0.001394
     - 0.000297
     - policy 更新平稳
   * - ``rollout/reward_scores_traj``
     - 0.375
     - 0.500
     - 真实 Ubuntu KVM 评测奖励
   * - ``rollout/max_total_length``
     - 18,532
     - 18,413
     - 1920×1080 PNG 桌面多轮交互
   * - ``rollout/session_server/prefix_rewritten``
     - 0
     - 0
     - 19 条轨迹无前缀重写与解析失败
   * - ``time/sync_weights``
     - 1.01 s
     - 0.88 s
     - Megatron 同步至 6 个 SGLang worker
   * - ``time/training``
     - 494.1 s
     - 216.1 s
     - 每步 8 条轨迹（CP=2，Step 0 含首次编译）
