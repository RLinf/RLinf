Cosmos3 监督微调
================

在 LIBERO 演示数据上用 FSDP2 对 NVIDIA Cosmos3-Edge 或 Cosmos3-Nano（OmniMoT 视频世界模型）做 SFT，并将训练后的权重导出为 ``model_diffusers`` 目录，供 :doc:`Cosmos3 SGLang 评测 </rst_source/evaluations/guides/cosmos3_sglang>` 或 :ref:`Cosmos3-Edge Diffusion-NFT 训练 <diffusion-nft-cosmos3>` 使用。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Cosmos3-Edge · Cosmos3-Nano

   .. grid-item-card:: 方法
      :text-align: center

      FSDP2 SFT

   .. grid-item-card:: 数据
      :text-align: center

      LIBERO（LeRobot v3）

   .. grid-item-card:: 硬件
      :text-align: center

      4–8 张 A800 / A100 80 GB GPU

| **你将完成：** 安装 ``.venv`` → 将基座权重转为 DCP 基座权重 → 下载 LIBERO 数据 → 运行 ``rlinf train`` → 导出 ``model_diffusers`` 目录。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · Cosmos3 DCP 基座权重 · Wan2.2 VAE · LIBERO LeRobot v3 数据集。

安装与运行
----------

.. include:: _setup_common.rst

执行 ``rlinf install`` 会自动把已验证版本的 ``NVIDIA/cosmos-framework`` 克隆到 ``.venv/cosmos-framework``，其中包含 LIBERO 动作统计文件（``libero_native_frame_wise_relative_rot6d.json``）。如需复用本地目录，可在安装前导出 ``COSMOS_FRAMEWORK_PATH``。

.. tab-set::

   .. tab-item:: Cosmos3-Edge

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero && source .venv/bin/activate

      **2. 下载并转换基座权重**

      下载固定版本的 ``nvidia/Cosmos3-Edge`` 权重与 Wan2.2 VAE：

      .. code-block:: bash

         hf download nvidia/Cosmos3-Edge \
           --revision 344d602b128d1bbdacb43b08d0a3626f46343e29 \
           --local-dir ./assets/Cosmos3-Edge
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      在 ``.venv`` 中将 ``./assets/Cosmos3-Edge`` 转为 DCP 基座权重，并将 tokenizer 与 VAE 指向本地文件：

      .. code-block:: bash

         COSMOS_DEVICE=cpu python -m cosmos_framework.scripts.convert_model_to_dcp \
           --checkpoint-path "$PWD/assets/Cosmos3-Edge" \
           --config-file "$VIRTUAL_ENV/cosmos-framework/cosmos_framework/inference/configs/model/Cosmos3-Edge.yaml" \
           --output-path "$PWD/assets/Cosmos3-Edge-DCP-py311" \
           --experiment-overrides \
             'model.config.tokenizer.bucket_name=""' \
             'model.config.tokenizer.object_store_credential_path_pretrained=""' \
             "model.config.tokenizer.vae_path=$PWD/assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" \
             model.config.vlm_config.tokenizer.repository=null \
             "model.config.vlm_config.tokenizer.tokenizer_type=$PWD/assets/Cosmos3-Edge"

      保留 ``./assets/Cosmos3-Edge`` 目录：SFT 需要读取其中的 tokenizer 与 processor 配置，后续导出权重也会用它作为模板。

      **3. 下载 LIBERO 数据**

      下载 4 个 LIBERO LeRobot v3 套件（``data_type: libero_all`` 需要至少 4 张 GPU；如果只跑 ``libero_10``，只需下载 ``libero_10``）：

      .. code-block:: bash

         for suite in libero_spatial libero_object libero_goal libero_10; do
           hf download "lerobot/${suite}" --repo-type dataset --local-dir "./data/LIBERO_LeRobot_v3/${suite}"
         done

      **4. 启动 SFT**

      在 ``examples/sft/config/libero_sft_cosmos3_edge.yaml`` 中填写本地路径（默认 ``micro_batch_size: 64`` / ``global_batch_size: 256`` 对应 4 卡，8 卡运行时请将 ``actor.micro_batch_size`` 改为 ``32``）：

      .. code-block:: yaml

         data:
           train_data_paths: ./data/LIBERO_LeRobot_v3

         actor:
           model:
             model_path: ./assets/Cosmos3-Edge-DCP-py311
             tokenizer_path: ./assets/Cosmos3-Edge
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth

      在仓库根目录启动 Edge SFT（日志与 checkpoint 默认写入 ``logs/<timestamp>-libero_sft_cosmos3_edge/``）：

      .. code-block:: bash

         rlinf train libero_sft_cosmos3_edge

   .. tab-item:: Cosmos3-Nano

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero && source .venv/bin/activate

      **2. 下载并转换基座权重**

      下载 ``nvidia/Cosmos3-Nano``、Qwen3-VL tokenizer 文件与 Wan2.2 VAE：

      .. code-block:: bash

         hf download nvidia/Cosmos3-Nano --local-dir ./assets/Cosmos3-Nano
         hf download Qwen/Qwen3-VL-8B-Instruct --include "*token*" "vocab.json" "merges.txt" --local-dir ./assets/Qwen3-VL-8B-Instruct-tokenizer
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      在 ``.venv`` 中将 ``./assets/Cosmos3-Nano`` 转为 DCP 基座权重：

      .. code-block:: bash

         python -m cosmos_framework.scripts.convert_model_to_dcp \
           --checkpoint-path ./assets/Cosmos3-Nano \
           --no-use-ema-weights \
           -o ./assets/Cosmos3-Nano-DCP-py311

      **3. 下载 LIBERO 数据**

      .. code-block:: bash

         for suite in libero_spatial libero_object libero_goal libero_10; do
           hf download "lerobot/${suite}" --repo-type dataset --local-dir "./data/LIBERO_LeRobot_v3/${suite}"
         done

      **4. 启动 SFT**

      在 ``examples/sft/config/libero_sft_cosmos3.yaml`` 中填写本地路径：

      .. code-block:: yaml

         data:
           train_data_paths: ./data/LIBERO_LeRobot_v3

         actor:
           model:
             model_path: ./assets/Cosmos3-Nano-DCP-py311
             tokenizer_path: ./assets/Qwen3-VL-8B-Instruct-tokenizer
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth

      在仓库根目录启动 Nano SFT（日志与 checkpoint 默认写入 ``logs/<timestamp>-libero_sft_cosmos3/``）：

      .. code-block:: bash

         rlinf train libero_sft_cosmos3

.. warning::

   务必保持 ``actor.model.load_to_device: false``。初始化时 Cosmos3 会在 CPU 上同时构建在线网络（BF16）与 FP32 EMA 副本，再由 FSDP2 分片到 GPU；直接加载到单张 80 GB GPU 会导致 OOM。

.. dropdown:: 关键配置

   Cosmos3 公共模型默认值定义在 ``examples/embodiment/config/model/cosmos3.yaml``，并由 ``cosmos3_edge.yaml`` 与 ``cosmos3_nano.yaml`` 继承。常用 SFT 配置项如下：

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - 配置项
        - 说明
      * - ``actor.model.model_path``
        - Cosmos3 DCP 基座权重目录。
      * - ``actor.model.tokenizer_path``
        - 本地 tokenizer 目录（Edge 指向 ``./assets/Cosmos3-Edge``，Nano 指向 Qwen3-VL tokenizer 目录）。
      * - ``actor.model.wan_vae_path``
        - ``Wan2.2_VAE.pth`` 权重文件路径。
      * - ``actor.model.load_to_device``
        - 保持 ``false``，由 FSDP2 从 CPU 直接分片到 GPU。
      * - ``actor.model.ema_enabled``
        - 开启 Cosmos3 power-EMA（rate 为 0.1）；显存紧张时可设为 ``false``。
      * - ``actor.micro_batch_size`` / ``global_batch_size``
        - 每卡微批与全局批大小（Edge：4 卡默认 64 / 256，8 卡需设 ``actor.micro_batch_size=32``；Nano：32 / 2048）。
      * - ``runner.max_steps`` / ``save_interval``
        - 总训练步数与保存间隔（Edge：10000 / 1000；Nano：5000 / 500）。

.. dropdown:: 动作表示（10 维 rot6d 与 7 维 axis-angle）

   Cosmos3 内部使用 10 维 rot6d 表示动作，LIBERO 环境使用 7 维 axis-angle：

   .. list-table::
      :header-rows: 1
      :widths: 24 20 56

      * - 表示
        - 维度
        - 组成
      * - ``raw_action_dim``\ （模型侧）
        - 10
        - 3 平移 + 6 rot6d + 1 夹爪
      * - ``action_dim``\ （环境侧）
        - 7
        - 3 平移 + 3 axis-angle + 1 夹爪

   训练时数据加载器在线将 7 维 LIBERO 动作转为 10 维 rot6d，并用 ``cosmos-framework`` 内置的 ``libero_native_frame_wise_relative_rot6d.json``\ （按 20 FPS 计算）做 quantile 归一化。如果使用 10 FPS 社区数据集，需重新计算对应的动作统计文件，并在 RL 与评测配置中将 ``action_stats_path``\ （配合 ``action_normalization: quantile_rot``）指向同一份统计文件。

在 SFT 中切分长序列
~~~~~~~~~~~~~~~~~~~~~~~~~

要让四个 actor 进程共同处理一条打包后的序列，在 Nano 或 Edge 的 SFT 配置中设置：

.. code-block:: yaml

   actor:
     model:
       sft_context_parallel_size: 4

默认值为 1。开启上下文并行时，使用 FSDP2，保留 ``disable_cosmos_parallelism: true``，并把 ``data.num_workers`` 设为至少 1。actor 进程数必须能被组大小整除。这个选项只用于 SFT。

例如，八个进程每四个一组，两组同时训练。组内各进程轮流读取数据包，通过 Gloo 发给同组的其他进程，再各自计算一段序列。RLinf 会把梯度累积次数乘以四，保持全局批大小不变。

固定全局批大小，对比组大小为 1 和 4 时的单步耗时、峰值显存和损失。分发数据包和交换注意力数据都有通信开销，短序列可能用默认值更快。

.. _cosmos3-checkpoint-conversion:

导出 Checkpoint
~~~~~~~~~~~~~~~

SFT 将 FSDP2 权重保存在 ``logs/<timestamp>-<config>/<experiment_name>/checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt``。运行 :doc:`Cosmos3 SGLang 评测 </rst_source/evaluations/guides/cosmos3_sglang>` 或 :ref:`Cosmos3-Edge Diffusion-NFT 训练 <diffusion-nft-cosmos3>` 前，先将权重导出为 ``model_diffusers`` 目录：

.. code-block:: bash

   # Cosmos3-Edge（使用已下载的 HF 快照作为模板）
   python -m toolkits.cosmos3.convert_checkpoint \
     --src ./logs/<timestamp>-libero_sft_cosmos3_edge/libero_sft_cosmos3_edge/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt \
     --base-model-path ./assets/Cosmos3-Edge \
     --out ./assets/cosmos3-edge-policy-liberoall-10k

   # Cosmos3-Nano（如有 Diffusers 模板可加 --base-model-path；否则在 cosmos-framework 导出环境中设置 LIBERO_ROOT 直接导出）
   python -m toolkits.cosmos3.convert_checkpoint \
     --src ./logs/<timestamp>-libero_sft_cosmos3/libero_sft_cosmos3/checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt \
     --out ./assets/cosmos3-nano-policy-liberoall-5k

``convert_checkpoint`` 会校验全部 transformer 权重键名与形状，将权重写入 ``<out>/model_diffusers``，并在提供模板时从 ``--base-model-path`` 复制 tokenizer、VAE、scheduler 与配置文件。传入 ``--use-ema-weights`` 可改为导出 SFT EMA 权重。

输出目录不能已存在，且必须位于基座模型目录之外。如果没有本地模板，可在 ``cosmos-framework`` 导出环境（transformers 4.57.x 与 diffusers 0.39.0）中省略 ``--base-model-path`` 并设置 ``LIBERO_ROOT`` 直接导出。

可视化与结果
------------

在 NVIDIA A800 80 GB GPU 上的 LIBERO SFT 实测结果如下：

.. list-table::
   :header-rows: 1
   :widths: 22 26 16 36

   * - 模型
     - 配置
     - 训练步数
     - 实测结果
   * - Cosmos3-Nano
     - ``libero_sft_cosmos3``
     - 5,000（8 卡，GBS 2048）
     - ``train/loss`` 从 15.4 降至 1.5；``train/flow_matching_loss_action`` 从 1.41 降至 < 0.05；``train/flow_matching_loss_vision`` 从 0.145 降至 0.10。
   * - Cosmos3-Edge
     - ``libero_sft_cosmos3_edge``
     - 10,000（4–8 卡，GBS 256）
     - 导出的 ``model_diffusers`` 目录在 500 条 LIBERO-Spatial 独立评测轨迹上 ``eval/success_once`` 达到 **83.4%**。

Cosmos3-Nano 的训练损失在 500 步 warmup 期间快速下降并在 5,000 步收敛；10,000 步的 Cosmos3-Edge 导出权重可直接作为 :ref:`Cosmos3-Edge Diffusion-NFT 训练 <diffusion-nft-cosmos3>` 的初始权重。

Cosmos3-Nano 在 LIBERO 上完整的 5,000 步 SFT 损失曲线：

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3-sft-training-loss.png
   :width: 100%
   :align: center
   :alt: Cosmos3-Nano 5,000 步 SFT 总训练损失曲线。

   Cosmos3-Nano 在 LIBERO 上 5,000 步 ``train/loss`` 曲线。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3-sft-action-flow-matching-loss.png
   :width: 100%
   :align: center
   :alt: Cosmos3-Nano 5,000 步 SFT 动作流匹配损失曲线。

   Cosmos3-Nano 在 LIBERO 上 5,000 步 ``train/flow_matching_loss_action`` 曲线。

运行 ``tensorboard --logdir ./logs`` 可查看实时训练曲线，指标定义见 :doc:`训练指标 </rst_source/reference/metrics>`。

常见问题
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 现象
     - 处理
   * - 80 GB GPU 初始化报 OOM
     - 保持 ``actor.model.load_to_device: false``；如果显存仍紧张，将 ``actor.model.ema_enabled`` 设为 ``false``。
   * - 加载基座权重报动作头形状不匹配
     - 确认 ``keys_to_skip_loading`` 已跳过基座 DROID 8 维动作头（``examples/embodiment/config/model/cosmos3.yaml`` 默认已配置）。
   * - 离线环境卡在 Hugging Face 下载
     - 预先将 ``Qwen/Qwen3-VL-8B-Instruct``、``Wan-AI/Wan2.2-TI2V-5B``\ （固定版本 ``Wan2.2_VAE.pth``）与 ``Wan-AI/Wan2.2-TI2V-5B-Diffusers``\ （VAE 文件）下载到 ``HF_HOME``，启动前导出 ``HF_HUB_OFFLINE=1`` 与 ``TRANSFORMERS_OFFLINE=1``。
   * - 动作异常或 loss 异常
     - 核对 ``action_normalization``\ （``quantile_rot``）以及 RL 与评测配置的 ``action_stats_path`` 是否与 SFT 所用的动作统计一致。

相关文档
--------

- :ref:`Cosmos3-Edge Diffusion-NFT 训练 <diffusion-nft-cosmos3>`：使用 SGLang rollout 后端，在导出的 Cosmos3-Edge ``model_diffusers`` 目录上做 Diffusion-NFT 强化学习训练。
- :doc:`Cosmos3 SGLang 评测 </rst_source/evaluations/guides/cosmos3_sglang>`：在 LIBERO-Spatial 上评测导出的 Cosmos3-Edge 与 Cosmos3-Nano ``model_diffusers`` 目录。
- :doc:`训练指标 </rst_source/reference/metrics>`：查看训练与评测指标定义。
- :doc:`断点续训 </rst_source/guides/resume>`：配置保存间隔并通过 ``runner.resume_dir`` 恢复训练。
