vLLM-Omni 具身推理后端
======================

RLinf 可以对接外部 `vLLM-Omni <https://github.com/vllm-project/vllm-omni>`_ 服务，用于具身 π₀.₅ PPO 训练与独立评测。FSDP Actor 训练与仿真继续留在 RLinf 环境中，rollout 通过 HTTP 调用 ``vllm serve --omni`` 采样动作，并在每步训练后同步最新权重。

session server 数据面的工作方式见 :doc:`Session Server 架构 <../../concepts/session_server_architecture>` 与 :doc:`Session Server <../session_server>`。

前置条件
--------

需要一台配备 NVIDIA GPU 的 Linux 主机，并准备两个独立 Python 虚拟环境，避免 OpenPI 与 vLLM-Omni 的 PyTorch 和 Transformers 依赖冲突：

- **RLinf 训练环境**：运行 Actor 训练、LIBERO 环境与 CPU session server。
- **vLLM-Omni 推理环境**：运行开启 RL policy 推理与 Weight Transfer Engine（WTE）的服务。

.. _vllm-omni-installation-zh:

安装步骤
--------

第一步：安装 RLinf、OpenPI 与 LIBERO
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

参考 :doc:`安装指南 <../../start/installation>` 安装 OpenPI 与 LIBERO 环境：

.. code-block:: bash

   pip install rlinf-cli
   rlinf install \
     --install-rlinf \
     embodied \
     --model openpi \
     --env libero
   source .venv/bin/activate

第二步：搭建 vLLM-Omni 推理环境
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

参考 `vLLM-Omni 官方安装指南 <https://vllm-omni.readthedocs.io/en/latest/getting_started/installation/>`_ 创建第二个虚拟环境并安装支持 RL policy 推理与 WTE 的 ``vllm-omni``\ ，然后检查命令是否可用：

.. code-block:: bash

   uv venv /path/to/vllm-omni-venv --python 3.12
   source /path/to/vllm-omni-venv/bin/activate
   uv pip install vllm
   git clone https://github.com/vllm-project/vllm-omni.git
   cd vllm-omni
   uv pip install --no-build-isolation -e .
   vllm serve --help

准备模型权重
------------

下载 π₀.₅ LIBERO SFT checkpoint，并将 ``actor.model.model_path`` 指向该目录，保证 Actor 与服务端使用一致的权重和归一化统计量：

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir /path/to/RLinf-Pi05-LIBERO-SFT

启动推理服务
------------

训练前在推理 GPU 上启动 ``vllm serve``\ （或在配置中开启 ``rollout.vllm_omni.auto_launch: true``\ ），并确认能力接口返回正常：

.. code-block:: bash

   VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
   VLLM_OMNI_PI05_COMPILE=0 \
   /path/to/vllm-omni-venv/bin/vllm serve \
     /path/to/RLinf-Pi05-LIBERO-SFT \
     --omni \
     --host 127.0.0.1 \
     --port 8100 \
     --enforce-eager \
     --disable-log-stats \
     --weight-transfer-config '{"backend": "ipc"}'

   curl -sf http://127.0.0.1:8100/v1/rl/capabilities

.. warning::

   CUDA IPC 权重传输会在服务端反序列化 pickle 句柄。启用 ``weight_transfer_backend: ipc`` 时须设置 ``VLLM_ALLOW_INSECURE_SERIALIZATION=1``\ ，且仅绑定回环或受信任的内网地址。

配置 RLinf
----------

在 OpenPI π₀.₅ PPO 配置（例如 ``examples/embodiment/config/libero_goal_ppo_openpi_pi05.yaml``\ ）中将权重同步切换为 ``bucket_syncer`` 并添加以下配置：

.. code-block:: yaml

   defaults:
     - weight_syncer/bucket_syncer@weight_syncer

   algorithm:
     recompute_logprobs: True
     importance_sampling_fix: True
     importance_sampling_clip: 2.0

   rollout:
     rollout_backend: vllm_omni
     enable_offload: False
     vllm_omni:
       server_url: "http://127.0.0.1:8100"
       weight_transfer_backend: "ipc"

由于外部服务不含 critic 价值头，须同时开启 ``algorithm.recompute_logprobs: True`` 与 ``algorithm.importance_sampling_fix: True``\ （见 :doc:`PPO <../../reference/algorithms/ppo>`\ ），RLinf 会自动启用 session server 并在 Actor 侧补算价值估计。

.. dropdown:: ``rollout.vllm_omni`` 可选配置项

   .. list-table::
      :header-rows: 1
      :widths: 34 16 50

      * - 配置项
        - 默认值
        - 说明
      * - ``rollout.vllm_omni.server_urls``
        - ``null``
        - 多实例扩展时传入的 HTTP 地址列表。
      * - ``rollout.vllm_omni.auto_launch``
        - ``False``
        - 初始化时为每个 rollout rank 自动拉起本地 ``vllm serve --omni`` 进程。
      * - ``rollout.vllm_omni.server_bin``
        - ``"vllm"``
        - ``auto_launch: true`` 使用的可执行文件路径；跨虚拟环境时设为 ``/path/to/vllm-omni-venv/bin/vllm``\ 。
      * - ``rollout.vllm_omni.deploy_config``
        - ``null``
        - 可选的 Pi0.5 部署 YAML 路径；未指定时自动传入 ``--weight-transfer-config``\ 。
      * - ``rollout.vllm_omni.ipc_device_index`` / ``ipc_device_indices``
        - ``0`` / ``null``
        - 接收 WTE IPC 句柄的 CUDA 设备编号（或按 rank 指定的编号列表）。
      * - ``rollout.vllm_omni.expected_policy_version``
        - ``null``
        - 独立评测时可选校验的服务端权重版本号。
      * - ``rollout.vllm_omni.image_transport_dtype``
        - ``"float16"``
        - 发送到服务端的图像张量精度（``"float16"`` 或 ``"float32"``\ ）。
      * - ``rollout.vllm_omni.timeout``
        - ``120.0``
        - 控制面 HTTP 超时秒数。

运行训练与独立评测
------------------

在 RLinf 环境中启动训练或独立评测：

.. code-block:: bash

   # PPO 训练
   bash examples/embodiment/run_embodiment.sh <your-vllm-omni-config>

   # 连接已启动服务运行独立评测
   bash examples/embodiment/run_embodiment.sh <your-vllm-omni-config> runner.only_eval=True

重点观察 ``env/success_once``\ 、``actor/rollout_train_logprob_gap``\ （约 0.001–0.01）和 ``actor/importance_sampling_weight``\ （接近 1.0）。

若独立评测传入 ``runner.ckpt_path`` 加载权重，服务端须开启 ``--weight-transfer-config``\ 。

性能对比
--------

RLinf 的 SGLang 具身后端暂不支持 ``openpi``\ ，下文以原生 Hugging Face 作为同配置 π₀.₅ 对照基线（3 张 RTX 3090，8 步 LIBERO-Goal PPO，``RLinf/RLinf-Pi05-LIBERO-SFT``\ ，eager 模式，8 个并行环境、每步 40 个动作 chunk）：

.. list-table::
   :header-rows: 1
   :widths: 26 14 14 14 16 16

   * - Rollout 后端
     - Policy 前向 (s)
     - Rollout 总耗时 (s)
     - 权重同步 (s)
     - 平均成功率（第 1–8 步）
     - 平均 Logprob 偏差
   * - Hugging Face
     - 57.33
     - 81.38
     - 1.92
     - 65.6%
     - 0.0042
   * - vLLM-Omni（SessionServer）
     - 32.67
     - 66.09
     - 2.06
     - 75.0%
     - 0.0049

耗时取第 2–8 步均值（排除第 1 步预热），vLLM-Omni 取得 **1.75× policy 前向加速** 与 **1.23× 端到端 rollout 加速**，critic 价值损失均稳定收敛（0.220 → 0.037 对比 HF 的 0.370 → 0.055）。在带 critic 的 PPO 中，FSDP Actor 补算价值会增加每步 96.68 s 开销（HF 为 0.04 s，单步总耗时 398.91 s 对比 316.91 s），使用无 critic 的 GRPO 可免除该开销。
