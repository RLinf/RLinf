vLLM-Omni 具身推理后端
======================

在 LIBERO-Goal 或 LIBERO-Spatial 上训练 OpenPI π₀.₅ 时，vLLM-Omni 根据观测生成动作，RLinf 运行 LIBERO 环境，FSDP actor 负责训练。每轮 PPO 更新后，actor 先通过 BucketWeightSyncer 将权重广播给各个 rollout worker，再由各个 worker 通过权重传输引擎（WTE）将权重发给对应的 vLLM-Omni 推理服务。单独评测也使用这个服务。

运行条件
--------

准备一台配备 NVIDIA GPU 的 Linux 主机。默认使用 CUDA IPC 同步权重，每个 rollout worker 必须与对应的推理服务共用一块 GPU，actor 可以部署在其他节点。下面的命令以一个 rollout rank 为例，服务监听本机的 8200 端口。

安装
----

在 RLinf 仓库根目录安装训练环境：

.. code-block:: bash

   pip install rlinf-cli
   rlinf install --install-rlinf embodied --model openpi --env libero

在独立的推理环境中安装支持 π₀.₅ 批量推理和原生 WTE 的 vLLM-Omni 版本。训练还要求服务的 ``/v1/rl/capabilities`` 接口返回 ``train_trace`` 和 ``weight_reload``\ ，且两项均为真。所需接口见\ `服务端实现 <https://github.com/vllm-project/vllm-omni/pull/11466>`_\ 。

准备 checkpoint
---------------

把 checkpoint 下载到训练和推理环境都能访问的目录，保留其中的 LIBERO 归一化统计文件。

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir RLinf-Pi05-LIBERO-SFT

``RLinf/RLinf-Pi05-LIBERO-SFT`` 不含 ``tokenizer_config.json``\ ，vLLM-Omni 会从 ``google/paligemma-3b-pt-224`` 加载 tokenizer。可将 PaliGemma 的 tokenizer 文件放入本地 checkpoint 目录，或在推理环境中配置有权访问该模型的 Hugging Face token。

配置推理后端
------------

两个示例都选择 ``rollout_backend: vllm_omni``\ ，并通过 ``hybrid_engines/vllm_omni@rollout.vllm_omni`` 加载公共配置。\ ``rollout.vllm_omni.deploy_config`` 指向仓库自带的单阶段 π₀.₅ 部署文件。

若改用 NCCL，在 RLinf 中设置 ``rollout.vllm_omni.weight_transfer_backend=nccl``\ ：自行管理服务时，启动命令需指定 ``--weight-transfer-config '{"backend":"nccl"}'`` 或使用已配置 NCCL 的部署 YAML；若由 worker 启动服务（\ ``auto_launch=True``\ ），还需将 ``rollout.vllm_omni.deploy_config`` 指向一份包含 ``weight_transfer_config.backend: nccl`` 的部署 YAML 副本，而非仓库自带的 IPC 部署文件。

图像默认按 ``float32`` 传输，以保留 actor 使用的观测精度。把 ``image_transport_dtype`` 改为 ``float16`` 可将图像传输量减半，服务收到的像素值也会损失精度。

.. warning::

   vLLM 的 CUDA IPC 引擎需要设置 ``VLLM_ALLOW_INSECURE_SERIALIZATION=1`` 才能反序列化 ``ipc_handles_pickled``\ 。启用此选项时，请在可信主机上让服务只监听回环地址，或隔离服务，只允许可信客户端连接。

要自行管理服务，在推理环境中进入仓库根目录，运行以下命令，并在训练或评测期间保持服务运行：

.. code-block:: bash

   VLLM_ALLOW_INSECURE_SERIALIZATION=1 vllm serve "$PWD/RLinf-Pi05-LIBERO-SFT" --omni --host 127.0.0.1 --port 8200 \
     --deploy-config examples/embodiment/config/hybrid_engines/vllm_omni_pi05_deploy.yaml \
     --weight-transfer-config '{"backend":"ipc"}' --enforce-eager

下文的启动命令通过 ``auto_launch=False`` 连接这个服务。若由 worker 启动服务，每个 rollout 节点上的 ``server_bin`` 都应指向推理环境的 ``vllm`` 可执行文件。

使用多个 rollout rank 时，先覆盖 ``cluster.component_placement`` 为各个 rank 分配 GPU。每个 rank 启动一个外部服务，分别配置部署文件中的 ``stages[0].devices`` 和端口，再按 rank 顺序将服务地址填入 ``rollout.vllm_omni.server_urls``\ 。

按相同顺序在 ``rollout.vllm_omni.ipc_device_indices`` 中填写各个 worker 看到的 CUDA 设备编号。RLinf 默认按 worker 隔离 GPU，每个 worker 看到的设备编号通常都是 0，因此两个 rank 通常填 ``[0, 0]``\ 。

校正 rollout 与 actor 的概率差异
---------------------------------

服务返回采样动作的对数概率。在 ``algorithm`` 中启用 ``recompute_logprobs`` 后，actor 会在更新前重新计算这些动作的对数概率。启用 ``importance_sampling_fix`` 后，PPO 按 actor 与服务端的动作概率之比给样本加权。两个示例均通过 ``importance_sampling_clip`` 将权重上限设为 1.0。相关指标见 :doc:`PPO <../../reference/algorithms/ppo>`\ 。

训练与评测
----------

回到 RLinf 训练环境，在仓库根目录运行 Spatial 示例。训练 Goal 时，将示例名换成 ``libero_goal_ppo_openpi_pi05_vllm_omni``\ 。

.. code-block:: bash

   rlinf train libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

训练结束后，如需评测 SFT checkpoint，先用下载的权重重启服务，再运行评测命令。

.. code-block:: bash

   rlinf eval libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

检查运行结果
------------

在 ``logs/<timestamp>-<config-name>/`` 中检查服务连接记录。由 worker 启动服务时，各 rank 的服务日志保存在 ``/tmp/rlinf_vllm_omni_servers``\ 。

在 TensorBoard 中，``eval/success_once`` 显示 LIBERO 任务成功率，``train/actor/importance_sampling_weight`` 显示平均重要性权重，``train/actor/importance_sampling_clip_fraction`` 显示权重超过上限的样本占比。
