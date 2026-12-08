Cosmos3 监督微调与 NFT 训练（LIBERO）
========================================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3-architecture.png
   :align: center
   :width: 90%

   Cosmos3 OmniMoT 由自回归理解塔与扩散生成塔构成。

在 LIBERO 演示数据上用 FSDP2 微调 NVIDIA Cosmos3-Nano 或 Cosmos3-Edge，将权重导出为 Diffusers 目录，再用 SGLang（或原生 Hugging Face）rollout 对 Cosmos3-Edge 做 Diffusion-NFT 强化学习训练。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Cosmos3-Nano · Cosmos3-Edge · OmniMoT

   .. grid-item-card:: 方法
      :text-align: center

      SFT · Diffusion-NFT（GRPO）

   .. grid-item-card:: 数据
      :text-align: center

      LIBERO（LeRobot v3）

   .. grid-item-card:: 硬件
      :text-align: center

      4–8 张 A800 / A100 80 GB GPU

| **你将完成：** 安装环境 → 准备基座权重与 LIBERO 数据 → 运行 SFT → 导出 ``model_diffusers`` → 运行 Edge Diffusion-NFT 训练。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · Cosmos3 基座权重（DCP）· Wan2.2 VAE · LIBERO LeRobot v3 数据集（仅 SFT 需要）。

.. _cosmos3-sglang-install:

安装与运行
----------

.. include:: _setup_common.rst

SFT 在 ``.venv`` 中读取 DCP 基座权重；Diffusion-NFT 训练与 SGLang 评测在 ``.venv-sglang`` 中读取导出后的 ``model_diffusers`` 目录。

.. tab-set::

   .. tab-item:: Cosmos3-Edge SFT

      **1. 安装环境**

      .. code-block:: bash

         unset PYTHONPATH
         bash requirements/install.sh embodied --model cosmos3 --env libero
         source .venv/bin/activate

      **2. 下载基座权重并转为 DCP**

      下载固定版本的 ``nvidia/Cosmos3-Edge`` 基座权重与 Wan2.2 VAE：

      .. code-block:: bash

         hf download nvidia/Cosmos3-Edge \
           --revision 344d602b128d1bbdacb43b08d0a3626f46343e29 \
           --local-dir ./assets/Cosmos3-Edge
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      在 ``.venv`` 中将 Edge 权重转为 DCP，覆盖远端 bucket 配置以读取本地 VAE 文件：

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

      保留 ``./assets/Cosmos3-Edge`` 目录：SFT 需要读取其中的 tokenizer 与 processor 配置，后续导出也会将它作为模板。

      **3. 下载 LIBERO 数据**

      下载 4 个 LIBERO LeRobot v3 套件（``data_type: libero_all`` 需要至少 4 张 GPU；若只跑 ``libero_10``，只下载 ``libero_10`` 即可）：

      .. code-block:: bash

         for suite in libero_spatial libero_object libero_goal libero_10; do
           hf download "lerobot/${suite}" --repo-type dataset --local-dir "./data/LIBERO_LeRobot_v3/${suite}"
         done

      **4. 启动 SFT**

      在仓库根目录使用 ``examples/sft/config/libero_sft_cosmos3_edge.yaml`` 启动 Edge SFT：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh libero_sft_cosmos3_edge \
           data.train_data_paths=./data/LIBERO_LeRobot_v3 \
           actor.model.model_path=./assets/Cosmos3-Edge-DCP-py311 \
           actor.model.tokenizer_path=./assets/Cosmos3-Edge \
           actor.model.wan_vae_path=./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
           actor.model.action_stats_path=./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

   .. tab-item:: Cosmos3-Edge Diffusion-NFT

      **1. 安装 SGLang 环境**

      在 ``.venv-sglang`` 中安装 LIBERO、含 Cosmos3 动作采样扩展的 SGLang 0.5.19 Diffusion 运行时以及 ``cosmos-framework``：

      .. code-block:: bash

         unset PYTHONPATH
         bash requirements/install.sh embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang
         source .venv-sglang/bin/activate

      **2. 导出 SFT 权重为 Diffusers 格式**

      用 ``./assets/Cosmos3-Edge`` 作为模板将 SFT 权重导出为 ``model_diffusers``\ （SFT 与 NFT 权重文件差异见 :ref:`权重导出与动作归一化 <cosmos3-checkpoint-conversion>`）：

      .. code-block:: bash

         python -m toolkits.cosmos3.convert_checkpoint \
           --src ./results/libero_sft_cosmos3_edge/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt \
           --base-model-path ./assets/Cosmos3-Edge \
           --out ./assets/cosmos3-edge-policy-liberoall-10k

      **3. 启动 Diffusion-NFT**

      在 4 张 80 GB GPU（``0-3`` 同卡部署）上用 SGLang rollout 启动 Diffusion-NFT：

      .. code-block:: bash

         bash examples/embodiment/run_embodiment.sh libero_spatial_nft_cosmos3_edge_sglang \
           actor.model.model_path=./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers \
           actor.model.wan_vae_path=./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
           actor.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

      初始化阶段 RLinf 会按并行配置在 rollout GPU 上自动拉起 SGLang Diffusion server，训练结束时自动关闭。如需改用原生 Hugging Face rollout，激活 ``.venv`` 并用相同覆盖参数运行 ``libero_spatial_nft_cosmos3_edge_hf``。

   .. tab-item:: Cosmos3-Nano SFT

      **1. 安装环境**

      .. code-block:: bash

         unset PYTHONPATH
         bash requirements/install.sh embodied --model cosmos3 --env libero
         source .venv/bin/activate

      **2. 下载基座权重并转为 DCP**

      下载 ``nvidia/Cosmos3-Nano``、Qwen3-VL tokenizer 文件与 Wan2.2 VAE：

      .. code-block:: bash

         hf download nvidia/Cosmos3-Nano --local-dir ./assets/Cosmos3-Nano
         hf download Qwen/Qwen3-VL-8B-Instruct --include "*token*" "vocab.json" "merges.txt" --local-dir ./assets/Qwen3-VL-8B-Instruct-tokenizer
         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      在 ``.venv`` 中将 Nano 基座权重转为 DCP：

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

      在仓库根目录使用 ``examples/sft/config/libero_sft_cosmos3.yaml`` 启动 Nano SFT：

      .. code-block:: bash

         bash examples/sft/run_vla_sft.sh libero_sft_cosmos3 \
           data.train_data_paths=./data/LIBERO_LeRobot_v3 \
           actor.model.model_path=./assets/Cosmos3-Nano-DCP-py311 \
           actor.model.tokenizer_path=./assets/Qwen3-VL-8B-Instruct-tokenizer \
           actor.model.wan_vae_path=./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
           actor.model.action_stats_path=./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

.. note::

   ``install.sh`` 会将已验证版本的 ``NVIDIA/cosmos-framework`` 克隆到 ``.venv/cosmos-framework`` 与 ``.venv-sglang/cosmos-framework``，其中包含 LIBERO 动作归一化统计文件。

   如需复用本地目录，可在安装前导出 ``COSMOS_FRAMEWORK_PATH`` 或 ``SGLANG_COSMOS3_PATH``。

.. _cosmos3-checkpoint-conversion:

权重导出与动作归一化
~~~~~~~~~~~~~~~~~~~~

``python -m toolkits.cosmos3.convert_checkpoint`` 会校验全部 transformer 权重键名与形状，将权重写入 ``<out>/model_diffusers``，并从模板复制 tokenizer、VAE、scheduler 和配置文件。输出目录不能已存在，且必须位于 ``--base-model-path`` 目录之外。

``--src`` 按训练阶段选择：

- **SFT checkpoint**：``.../checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt``。默认导出在线权重；传入 ``--use-ema-weights`` 可改为导出 SFT EMA 权重。
- **Diffusion-NFT checkpoint**：``.../checkpoints/global_step_<N>/actor/nft_rollout_state.pt``\ （rollout 使用的滞后 NFT EMA 权重）或 ``.../actor/model_state_dict/full_weights.pt``\ （actor 在线权重）。导出这两个文件都不要加 ``--use-ema-weights``。

如果本地没有匹配的 Diffusers 模板，可在 cosmos-framework 导出环境（transformers 4.57.x + diffusers 0.39.0）中省略 ``--base-model-path`` 并设置 ``LIBERO_ROOT`` 直接导出。训练完成后导出最终权重，再按 :doc:`Cosmos3 SGLang 评测 </rst_source/evaluations/guides/cosmos3_sglang>` 评测。

SFT 阶段，数据加载器会在线将 LIBERO 的 7 维 axis-angle 动作（3 平移 + 3 axis-angle + 1 夹爪）转为 10 维 rot6d，并用 ``libero_native_frame_wise_relative_rot6d.json`` 做 quantile 归一化。该统计文件按 20 FPS 的 LIBERO 数据计算；如果换用 10 FPS 社区数据集，需重算统计文件，并保证训练与评测使用一致的 ``action_normalization``\ （``quantile_rot``）和 ``action_stats_path``。

可视化与结果
------------

启动 TensorBoard 查看训练日志与曲线：

.. code-block:: bash

   tensorboard --logdir ./logs

Cosmos3-Edge Diffusion-NFT 训练重点关注以下指标：

- ``env/success_once`` 与 ``env/return``：LIBERO-Spatial 训练采样阶段的成功率与回合回报。
- ``train/actor/nft_loss``、``train/actor/total_loss`` 与 ``train/actor/grad_norm``：actor Diffusion-NFT 损失、总损失与梯度范数。
- ``time/sync_weights``：第 0 步完成全量基线同步，后续步骤以增量 patch 同步。

在 4 张 A800 80 GB GPU 上运行 ``libero_spatial_nft_cosmos3_edge_sglang``\ （64 个环境、4 个 rollout epoch、每步 256 条轨迹、group size 8、``lr: 1.0e-6``，开启 FP32 master AdamW 与 FP32 EMA），50 步训练采样指标实测如下：

.. list-table::
   :header-rows: 1
   :widths: 34 20 20 26

   * - 训练指标
     - 第 1 步
     - 第 50 步
     - 第 41–50 步均值
   * - ``env/success_once``
     - 79.30%
     - 96.48%
     - 95.82%
   * - ``env/return``
     - 3.9648
     - 4.8242
     - 4.7910

在相同的 4 张 A800 配置下，4 个独立 DP1 SGLang server 配合增量 patch 权重同步，相比原生 Hugging Face rollout 可达到 **1.71× rollout 吞吐** 与 **1.55× 端到端单步吞吐**。完整 50 步累计耗时（含 checkpoint 保存，不含 worker 与模型初始化）中，SGLang 为 **6.19 小时**，HF 为 **9.59 小时**。

下面四组实验对比了同时开启 FP32 master weights 与 FP32 EMA 的 HF、SGLang，以及分别关闭其中一项的两组 SGLang 消融实验。四组实验均使用相同的 4 张 A800（micro batch 16、global batch 1024、前 50 步）；浅线为训练 rollout 成功率原始值，粗线为最近 5 步移动平均。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_time_success.png
   :width: 100%
   :align: center
   :alt: HF、SGLang 及两组 FP32 消融实验的训练成功率随时间变化曲线。

   成功率随累计训练时间的变化。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_step_success.png
   :width: 100%
   :align: center
   :alt: HF、SGLang 及两组 FP32 消融实验的训练成功率随步数变化曲线。

   成功率随训练步数的变化，每条曲线对应一次独立运行。

在 500 条 LIBERO-Spatial 独立评测轨迹（``eval/success_once``）上，Cosmos3-Edge 的成功率从 NFT 训练前初始 SFT 权重的 **83.4%** 提升至 50 步 NFT 后导出 EMA 权重的 **98.0%**。在自己的 checkpoint 上运行独立评测请参考 :doc:`Cosmos3 SGLang 评测 </rst_source/evaluations/guides/cosmos3_sglang>`，指标定义见 :doc:`训练指标 </rst_source/reference/metrics>`。

相关参数说明
------------

SFT 参数
~~~~~~~~

SFT 常用配置项：

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 参数
     - 说明
   * - ``actor.model.load_to_device``
     - 设为 ``false``，让 FSDP2 初始化时直接从 CPU 分片加载。
   * - ``actor.model.ema_enabled``
     - 开启 Cosmos3 power-EMA（rate 为 0.1）；显存紧张时可设为 ``false``。
   * - ``actor.micro_batch_size`` / ``global_batch_size``
     - 每卡微批与全局批大小（Nano：32 / 2048；Edge：64 / 256）。
   * - ``runner.max_steps`` / ``save_interval`` / ``resume_dir``
     - 总训练步数、checkpoint 保存间隔与断点续训目录。

Diffusion-NFT 与 SGLang 参数
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Diffusion-NFT 训练与 SGLang rollout 常用配置项：

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 参数
     - 说明
   * - ``actor.model.checkpoint_format``
     - RL 阶段设为 ``diffusers``，直接加载已训练的动作头以及目录内附带的 tokenizer 和 processor。
   * - ``actor.optim.use_fp32_master_params`` / ``algorithm.nft_ema_fp32``
     - 默认均为 ``true``，在保持 BF16 前反向计算的同时用 FP32 累积 ``lr: 1.0e-6`` 的小步更新与 EMA 权重。
   * - ``rollout.enable_offload`` / ``actor.enable_offload``
     - 同卡部署显存紧张时，在两阶段之间自动卸载 rollout 与 actor 权重。
   * - ``weight_syncer/patch_syncer``
     - 要求 ``tp_size: 1`` 且推理权重常驻显存（``dit_cpu_offload: false``）；使用 ``tp_size > 1`` 时，从 ``defaults`` 中去掉这一项，改用全量同步。
   * - ``rollout.sglang.server.dp_size`` / ``tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
     - 单实例并行度（RLinf 按四者乘积自动推导每个 server 的 GPU 数）。RL 训练要求 ``cfg_parallel_degree: 1``，且单个 server 实例不跨节点。
   * - ``session_server.http_max_retries``
     - RL 训练阶段须保持为 ``0``，避免请求重试时重新采样动作。

常见问题与注意事项
------------------

Cosmos3 SFT 与 Diffusion-NFT 训练常见报错与处理方式：

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 现象
     - 处理
   * - 80 GB GPU 初始化或同卡 NFT 报 OOM
     - SFT 保持 ``actor.model.load_to_device: false``\ （Cosmos3 初始化时会先在 CPU 上同时构建在线网络与 FP32 EMA 副本，再由 FSDP2 分片）；同卡运行 SGLang NFT 时，在 YAML 中开启 ``rollout.enable_offload`` 和 ``actor.enable_offload``。
   * - 报 ``sglang version 0.0.0.dev... is not supported``
     - 执行 ``SETUPTOOLS_SCM_PRETEND_VERSION=0.5.19 SGLANG_BUILD_RUST_EXTS=none uv pip install --no-deps --no-build-isolation -e .venv-sglang/sglang-cosmos3/python`` 重装。
   * - SFT 加载基座权重报动作头形状不匹配
     - 确认 ``keys_to_skip_loading`` 已跳过基座 DROID 8 维动作头（``examples/embodiment/config/model/cosmos3.yaml`` 默认已配置）。
   * - 离线环境卡在 Hugging Face 下载
     - 预先将 ``Qwen/Qwen3-VL-8B-Instruct``、``Wan-AI/Wan2.2-TI2V-5B``\ （固定版本 ``Wan2.2_VAE.pth``）与 ``Wan-AI/Wan2.2-TI2V-5B-Diffusers``\ （VAE 文件）下载到 ``HF_HOME``。

       启动前导出 ``HF_HUB_OFFLINE=1`` 与 ``TRANSFORMERS_OFFLINE=1``。
   * - 动作异常或成功率接近 0
     - 核对训练与推理两侧的 ``action_normalization``、``action_stats_path``、``num_inference_steps``、``num_frames`` 与 ``size`` 是否一致。

相关文档
~~~~~~~~

- :doc:`Cosmos3 SGLang 评测 </rst_source/evaluations/guides/cosmos3_sglang>`：在 LIBERO 上评测导出后的 SFT 或 Diffusion-NFT checkpoint。
- :doc:`训练指标 </rst_source/reference/metrics>`：查看 ``env/``、``train/``、``rollout/`` 与 ``time/`` 各指标定义。
- :doc:`Worker Placement 策略 </rst_source/concepts/placement>`：调整 actor、env 与 rollout worker 的 GPU 分配方式。
- :doc:`多节点训练 </rst_source/guides/multi_node>`：将 Cosmos3 训练扩展到多机多卡。
- :doc:`断点续训 </rst_source/guides/resume>`：配置保存频率与断点恢复流程。
- :doc:`具身 Rollout 模型（SGLang） </rst_source/extending/sglang_embodied_model>`：了解如何接入更多 SGLang 具身 policy。
