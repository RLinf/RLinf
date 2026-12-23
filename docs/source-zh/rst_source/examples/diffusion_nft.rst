Diffusion-NFT
=============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/wan.png
   :align: center
   :width: 45%

   使用 Diffusion-NFT 训练的 SD3 与 Wan2.2 生成模型。

使用 Diffusion-NFT 训练视觉生成与具身控制模型：基于 OCR 奖励微调 SD3 或 Wan2.2 的图像与视频文字渲染，或在 LIBERO-Spatial 上基于回合成功奖励训练 Cosmos3-Edge 机器人 policy（支持 SGLang 与 Hugging Face 两种 rollout 后端，见 :ref:`LIBERO-Spatial（Cosmos3-Edge） <diffusion-nft-cosmos3>`）。

概览
----

按模型和输出类型选择配置。目标函数与推导见 `DiffusionNFT 论文 <https://arxiv.org/abs/2509.16117>`_ 和 `官方代码 <https://github.com/NVlabs/DiffusionNFT>`_。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      SD3 / Wan2.2 / Cosmos3-Edge

   .. grid-item-card:: 算法
      :text-align: center

      Diffusion-NFT

   .. grid-item-card:: 输出
      :text-align: center

      图像 / 视频 / 机器人动作

   .. grid-item-card:: 硬件
      :text-align: center

      SD3.5：1–8 张 GPU；Wan2.2：4–8 张 80 GB GPU；Cosmos3-Edge：4 张 80 GB GPU

| **操作流程：** 选择配置 → 启动 Diffusion-NFT 训练 → 检查 OCR 或回合成功 reward 与生成结果。
| **前置条件：** :doc:`视觉生成共用准备 <video_models>`\ （SD3.5：1–8 张 GPU；Wan2.2：4–8 张 80 GB GPU）或 :doc:`Cosmos3 SFT 与权重准备 <embodied/sft_cosmos3>`\ （Cosmos3-Edge：4 张 80 GB GPU）。

任务
~~~~

配置覆盖图像 OCR、逐帧视频 OCR 与 LIBERO-Spatial 具身 policy 训练。

.. list-table::
   :header-rows: 1
   :widths: 22 34 18 26

   * - 模型
     - 配置
     - 输出
     - Reward 粒度
   * - SD3
     - ``sd3_nft_ocr``
     - 图像
     - 每张图像一个 OCR 分数
   * - Wan2.2 TI2V 5B
     - ``wan22_ti2v_5b_nft_ocr``
     - 单帧图像
     - 每张图像一个 OCR 分数
   * - Wan2.2 TI2V 5B
     - ``wan22_ti2v_5b_nft_video_ocr``
     - 视频
     - 对视频帧计算 OCR 分数
   * - Cosmos3-Edge
     - ``libero_spatial_nft_cosmos3_edge_sglang``
     - 16 步动作块
     - LIBERO-Spatial 回合成功奖励（SGLang rollout 后端）
   * - Cosmos3-Edge
     - ``libero_spatial_nft_cosmos3_edge_hf``
     - 16 步动作块
     - LIBERO-Spatial 回合成功奖励（Hugging Face rollout 后端）

观测与动作
~~~~~~~~~~

视觉生成任务对单次生成的图像或视频打分；Cosmos3-Edge 具身任务在 LIBERO-Spatial 环境中交互并按回合完成情况计分。

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - 数据
     - SD3 / Wan2.2（OCR）
     - Cosmos3-Edge（LIBERO-Spatial）
   * - 观测
     - 含有引号内目标文字的文本 prompt。
     - 第三人称与腕部相机图像、机械臂本体状态及任务语言指令。
   * - 动作
     - 生成的图像或视频。
     - 16 步相对动作块（每段 rollout 交互 256 个环境步）。
   * - 奖励
     - 图像 OCR 相似度或视频逐帧 OCR 分数。
     - LIBERO-Spatial 仿真环境返回的回合成功稀疏奖励。

安装与运行
----------

中国大陆用户在 ``rlinf install`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。完整共用准备说明见 :doc:`video_models`。

.. tab-set::

   .. tab-item:: SD3.5 Medium（图像 OCR）

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model diffusion && source .venv/bin/activate

      **2. 下载模型与数据**

      先在 Hugging Face 同意 SD3.5 Medium 的使用协议，再下载权重与 OCR 提示词数据集：

      .. code-block:: bash

         hf download stabilityai/stable-diffusion-3.5-medium --local-dir ./stable-diffusion-3.5-medium
         mkdir -p ./ocr_data
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/train.txt -o ./ocr_data/train.txt
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/test.txt -o ./ocr_data/test.txt

      **3. 启动训练**

      在 ``examples/diffusion/config/sd3_nft_ocr.yaml`` 中设置 ``actor.model.model_path``、``env.train.dataset.path`` 和 ``env.eval.dataset.path``\ （并根据硬件检查 ``cluster.num_nodes``、``cluster.component_placement`` 及 batch 设置），然后启动训练：

      .. code-block:: bash

         rlinf train sd3_nft_ocr

   .. tab-item:: Wan2.2 TI2V 5B（图像 / 视频 OCR）

      **1. 安装环境**

      Wan NFT 配置使用 GPU OCR（``--paddle-gpu``）：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model diffusion --paddle-gpu && source .venv/bin/activate

      **2. 下载模型与数据**

      .. code-block:: bash

         hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir ./Wan2.2-TI2V-5B-Diffusers
         mkdir -p ./ocr_data
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/train.txt -o ./ocr_data/train.txt
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/test.txt -o ./ocr_data/test.txt

      **3. 启动训练**

      在 ``examples/diffusion/config/wan22_ti2v_5b_nft_ocr.yaml``\ （单帧）或 ``examples/diffusion/config/wan22_ti2v_5b_nft_video_ocr.yaml``\ （视频）中设置 ``actor.model.model_path``、``env.train.dataset.path`` 和 ``env.eval.dataset.path``，然后启动训练：

      .. code-block:: bash

         # 单帧图像 OCR
         rlinf train wan22_ti2v_5b_nft_ocr
         # 视频 OCR
         rlinf train wan22_ti2v_5b_nft_video_ocr

启动脚本生成候选、计算 OCR 奖励并更新 LoRA 参数，日志写入 ``logs/<timestamp>-<config>/``。

将 ``runner.resume_dir`` 设为 ``checkpoints/global_step_N`` 目录可恢复 NFT 训练，包括 off-policy 的 EMA rollout 权重。如果旧 checkpoint 缺少 EMA 权重，actor 会记录告警，并用恢复后的 actor 权重初始化 EMA，此时无法精确续训。

配置 NFT 更新
--------------

当前配置将组内 reward 归一化与扩散 velocity space 中的 NFT 更新结合起来：

1. 每个 prompt 生成 ``group_size`` 个候选并计算相对 advantage。图像配置在每个 prompt group 内使用 GRPO 归一化；视频配置则以整段视频为组，归一化帧/chunk reward。
2. 采样一个去噪 step，并重建当前噪声状态（``nft_xcur_source: resample``）。rollout/reference 模型提供旧 velocity 预测，可训练模型预测更新后的 velocity。
3. 计算可训练模型与 reference 模型的 velocity 差值，并按 ``nft_beta`` 缩放构造正负扰动候选。
4. 将两个候选映射到目标空间。当前配置使用 ``nft_target_space: x0``，在 clean sample 空间中分别计算正负候选与 rollout 目标的加权平方误差 energy。
5. 将相对 advantage 映射到 ``[0, 1]`` 后计算 NFT objective。较好的候选更强调正候选 energy，较差的候选更强调负候选 energy；``nft_clip_ratio`` 可限制 velocity update 相对旧 velocity 的幅度。

``nft_tau`` 控制 rollout/reference 权重。标量 ``1.0`` 表示 on-policy；列表 ``[start_tau, end_tau, start_step, end_step]`` 表示线性退火的 EMA 更新。例如 ``[1.0, 0.01, 0, 70]`` 会在前 70 次更新中，从当前策略逐渐过渡到缓慢更新的 reference model。

.. list-table:: 关键 Diffusion-NFT 参数
   :header-rows: 1
   :widths: 28 24 48

   * - 参数
     - 当前配置
     - 作用
   * - ``algorithm.group_size``
     - SD3 与 Wan2.2 图像为 ``24``，Wan2.2 视频与 Cosmos3-Edge 为 ``8``
     - 每个 prompt 或任务初始状态参与相对比较的候选数量。
   * - ``nft_beta``
     - OCR 为 ``0.1``，Cosmos3-Edge 为 ``1.0``
     - 正负 velocity perturbation 的缩放系数。
   * - ``nft_target_space``
     - ``x0``
     - 计算候选 prediction error 的目标空间。
   * - ``nft_weight_mode``
     - ``adaptive``
     - 使用停止梯度的平均绝对误差自适应归一化 energy。
   * - ``nft_clip_ratio``
     - Wan2.2 与 Cosmos3-Edge 为 ``0.1``
     - 限制 velocity update 相对 rollout/reference velocity 的幅度。
   * - ``nft_tau``
     - OCR 为退火区间，Cosmos3-Edge 为 ``0.5``
     - 控制 rollout/reference 权重跟随 actor 的速度。
   * - ``actor.model.*.use_lora`` / ``is_lora``
     - SD3/Wan2.2 为 ``True``，Cosmos3-Edge 为 ``false``
     - SD3/Wan2.2 训练 LoRA adapter，Cosmos3-Edge 训练全量动作 policy 参数。

预期实验结果
------------

.. figure:: https://github.com/user-attachments/assets/6161b286-8df9-41c3-945e-cf30ffd9f185
   :align: center
   :width: 92%

   SD3 图像 OCR、Wan2.2 图像 OCR 和 Wan2.2 视频 OCR 训练的参考 ``env/avg`` reward 曲线。

在上面的参考实验中，三个配置都从较低的初始 OCR reward 上升到约 ``0.8``。Wan2.2 图像和视频实验上升更快，SD3 随后达到接近的区间。该图用于说明预期训练趋势，并不保证完全相同的最终分数；随机种子、prompt、初始 checkpoint、GPU 数量、依赖版本和评测设置都会影响收敛速度与最终 reward。

健康的训练通常应表现为 ``env/avg`` 持续提高，同时 NFT update 相关统计保持在合理范围。除了 scalar reward，也应检查实际生成样本：OCR 可以衡量文字匹配，但无法单独反映视觉质量和视频时序一致性。

.. list-table:: 建议关注的指标
   :header-rows: 1
   :widths: 28 72

   * - 指标
     - 含义
   * - ``env/avg``
     - ``reward.key`` 选择的 reward，也是当前示例的主要任务指标。
   * - ``actor/nft_loss``
     - 实际优化的 NFT objective，应结合 reward 判断，而不是直接作为质量分数。
   * - ``actor/nft_tau``
     - 根据退火区间计算出的当前 rollout/reference EMA 系数。
   * - ``actor/delta_v_norm``
     - 相对 rollout/reference prediction 的 velocity update 大小。
   * - ``actor/clip_frac`` / ``actor/clip_loss_frac``
     - 受 NFT clipping 影响的 update 比例；长期饱和通常表示更新过强。
   * - ``actor/E_pos_mean`` / ``actor/E_neg_mean``
     - 构造 NFT objective 使用的正负候选 energy。

使用 TensorBoard 查看日志。如果在 ``env.*.video_cfg`` 中启用媒体保存，生成样本会写入 ``video_base_dir``。

.. code:: bash

   tensorboard --host 0.0.0.0 --logdir logs/

Scalar 定义与 logger 目录结构见 :doc:`训练指标 </rst_source/reference/metrics>`。

使用 PhyAI 采样训练 Cosmos3-Super
---------------------------------

``libero_spatial_nft_cosmos3_super_phyai`` 配方用四张卡运行 FSDP2 actor，在逻辑卡 0 上共置一个 PhyAI 采样副本。PhyAI 每次去噪 30 步，生成 16 步动作，并把视频和动作的最终状态返回给 actor。actor 用 Diffusion-NFT 更新每层 GEN 注意力的 Q、K、V 和输出投影上的 LoRA 参数（rank 16，alpha 32），然后将这一版适配器同步给下一轮采样。

在已有的 Cosmos3 LIBERO 环境中安装支持 ``cosmos3_policy`` 随机采样和 GEN LoRA 权重更新的 PhyAI 版本。将 ``COSMOS3_SUPER_MODEL_PATH`` 指向带动作头的 Super 权重目录，目录中需包含 Diffusers 格式的 transformer 分片和文本分词器。将 ``WAN_VAE_PATH`` 指向 Wan VAE 权重文件，``COSMOS_FRAMEWORK_PATH`` 指向包含 LIBERO 动作归一化统计量的 cosmos-framework 源码目录。

.. code-block:: bash

   rlinf train libero_spatial_nft_cosmos3_super_phyai \
     actor.model.lora_path=./checkpoints/cosmos3-super/adapter_weights.pt

从头训练 LoRA 时省略 ``actor.model.lora_path``。

.. _diffusion-nft-cosmos3:

LIBERO-Spatial（Cosmos3-Edge）
------------------------------

使用 ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml`` 或 ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_hf.yaml``，在 LIBERO-Spatial 上对 SFT 初始化的 Cosmos3-Edge policy 做 Diffusion-NFT 训练。Diffusion-NFT 同时支持 **SGLang** 与 **Hugging Face** 两种 rollout 后端，两者收敛趋势一致，其中 SGLang 后端采样吞吐更高（实测数据见下文训练结果）。

.. _cosmos3-sglang-install:

安装与运行
~~~~~~~~~~

开始前先准备好 SFT 导出的 Cosmos3-Edge ``model_diffusers`` 目录（见 :doc:`Cosmos3 监督微调 <embodied/sft_cosmos3>` 中的 :ref:`导出 Checkpoint <cosmos3-checkpoint-conversion>`）与 ``Wan2.2_VAE.pth``。

执行 ``rlinf install`` 会将已验证版本的 NVIDIA/cosmos-framework（内含动作统计文件 ``libero_native_frame_wise_relative_rot6d.json``）克隆到 ``.venv-sglang/cosmos-framework``。如需复用本地目录，可在安装前导出 ``COSMOS_FRAMEWORK_PATH`` 或 ``SGLANG_COSMOS3_PATH``。

.. tab-set::

   .. tab-item:: SGLang Rollout

      **1. 安装环境**

      在 ``.venv-sglang`` 中安装 LIBERO、含 Cosmos3 动作采样扩展的 SGLang 0.5.19 以及 ``cosmos-framework``：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate

      **2. 启动训练**

      在 ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml`` 中填写本地路径：

      .. code-block:: yaml

         actor:
           model:
             model_path: ./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
             action_stats_path: ./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

      在 4 张 NVIDIA A800 / A100 80 GB GPU（``0-3`` 同卡部署）上启动训练（日志与 checkpoint 默认保存在 ``logs/<timestamp>-libero_spatial_nft_cosmos3_edge_sglang/``）：

      .. code-block:: bash

         rlinf train libero_spatial_nft_cosmos3_edge_sglang --venv .venv-sglang

      初始化阶段 RLinf 会在每张 rollout GPU 上自动拉起一个 SGLang server，训练结束后自动关闭。

   .. tab-item:: Hugging Face Rollout

      **1. 激活环境**

      复用 :doc:`Cosmos3 监督微调 <embodied/sft_cosmos3>` 中创建的 ``.venv``：

      .. code-block:: bash

         source .venv/bin/activate

      **2. 启动训练**

      在 ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_hf.yaml`` 中填写本地路径：

      .. code-block:: yaml

         actor:
           model:
             model_path: ./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
             action_stats_path: ./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

      使用 Hugging Face rollout 后端启动训练（日志与 checkpoint 默认保存在 ``logs/<timestamp>-libero_spatial_nft_cosmos3_edge_hf/``）：

      .. code-block:: bash

         rlinf train libero_spatial_nft_cosmos3_edge_hf

.. dropdown:: 关键配置与权重导出

   Cosmos3-Edge Diffusion-NFT 常用配置项如下：

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - 配置项
        - 说明
      * - ``actor.model.checkpoint_format``
        - 设为 ``diffusers``，直接加载导出的 ``model_diffusers`` 目录与已训练动作头。
      * - ``actor.optim.use_fp32_master_params`` / ``algorithm.nft_ema_fp32``
        - 保持均为 ``true``，前反向保持 BF16 计算，同时用 FP32 累积 ``lr: 1.0e-6`` 的小步更新与 EMA 权重。
      * - ``weight_syncer/patch_syncer``
        - 开启增量权重同步；要求 ``tp_size: 1`` 且 ``dit_cpu_offload: false``\ （使用 ``tp_size > 1`` 时从 ``defaults`` 中移除，改用全量同步）。
      * - ``rollout.enable_offload`` / ``actor.enable_offload``
        - 同卡显存紧张时开启，在 rollout 与 actor 阶段之间自动卸载权重。
      * - ``session_server.http_max_retries``
        - RL 训练保持为 ``0``，避免请求重试时重新采样动作。

   训练结束后，将滞后 NFT EMA 权重（``nft_rollout_state.pt``）或 actor 在线权重（``full_weights.pt``）导出为 ``model_diffusers`` 目录用于评测（导出这两个文件都不要加 ``--use-ema-weights``）：

   .. code-block:: bash

      python -m toolkits.cosmos3.convert_checkpoint \
        --src ./logs/<timestamp>-libero_spatial_nft_cosmos3_edge_sglang/libero_spatial_nft_cosmos3_edge_sglang/checkpoints/global_step_50/actor/nft_rollout_state.pt \
        --base-model-path ./assets/Cosmos3-Edge \
        --out ./assets/cosmos3-edge-nft-step50

训练结果
~~~~~~~~

以下实验在 4 张 NVIDIA A800 80 GB GPU 上实测（64 个并行环境、4 个 rollout epoch、每步 256 条轨迹、``group_size: 8``、微批 16、全局批 1024、``lr: 1.0e-6``，同时开启 FP32 master weights 与 FP32 EMA）。**SGLang rollout 后端**\ 的收敛趋势与 Hugging Face rollout 后端一致，50 步累计耗时从 **9.59 小时**\ 缩短至 **6.19 小时**\ （**1.71× rollout 吞吐**、**1.55× 端到端单步吞吐**）：

.. list-table::
   :header-rows: 1
   :widths: 36 18 18 28

   * - 指标
     - 初始 / 第 1 步
     - 第 50 步
     - 第 41–50 步均值
   * - 训练采样 ``env/success_once``
     - 79.30%
     - 96.48%
     - 95.82%
   * - 训练采样 ``env/return``
     - 3.9648
     - 4.8242
     - 4.7910
   * - 独立评测 LIBERO-Spatial ``eval/success_once``\ （500 条轨迹）
     - 83.4%（SFT）
     - **98.0%**\ （NFT EMA）
     - —

下图对比了同时开启两项 FP32 选项的 SGLang 与 Hugging Face rollout 后端，以及分别关闭 FP32 master weights 或 FP32 EMA 的两组 SGLang 消融实验。浅线为每步原始成功率，粗线为最近 5 步移动平均。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_step_success.png
   :width: 100%
   :align: center
   :alt: SGLang、Hugging Face 与两组 FP32 消融实验的训练成功率随步数变化曲线。

   训练采样成功率随训练步数的变化（前 50 步）。同时开启两项 FP32 选项时，SGLang 与 Hugging Face 收敛趋势一致。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_time_success.png
   :width: 100%
   :align: center
   :alt: SGLang、Hugging Face 与两组 FP32 消融实验的训练成功率随时间变化曲线。

   训练采样成功率随累计训练时间的变化（SGLang 6.19 小时对比 Hugging Face 9.59 小时）。

常见问题
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 现象
     - 处理
   * - 80 GB GPU 同卡运行报 OOM
     - 在 YAML 中开启 ``rollout.enable_offload: true`` 与 ``actor.enable_offload: true``。
   * - 报 ``sglang version 0.0.0.dev... is not supported``
     - 执行 ``SETUPTOOLS_SCM_PRETEND_VERSION=0.5.19 SGLANG_BUILD_RUST_EXTS=none uv pip install --no-deps --no-build-isolation -e .venv-sglang/sglang-cosmos3/python`` 重装。
   * - ``tp_size > 1`` 时权重同步失败
     - 从 ``defaults`` 中移除 ``weight_syncer/patch_syncer``，改用全量同步。
   * - 动作异常或成功率接近 0
     - 核对 ``action_normalization``\ （``quantile_rot``）、``action_stats_path``、``num_inference_steps``、``num_frames`` 与 ``size`` 是否与 SFT 一致。

相关文档
~~~~~~~~

- :doc:`Cosmos3 监督微调 <embodied/sft_cosmos3>`：训练初始 Cosmos3-Edge SFT 权重并导出 ``model_diffusers`` 目录。
- :doc:`Cosmos3 SGLang 评测 <../evaluations/guides/cosmos3_sglang>`：在 500 条 LIBERO-Spatial 轨迹上评测导出的 ``model_diffusers`` 目录。
- :doc:`训练指标 <../reference/metrics>`：查看 ``env/``、``train/`` 与 ``time/`` 指标定义。
- :doc:`Worker Placement 策略 <../concepts/placement>`：调整 actor、env 与 rollout worker 的 GPU 分配。
