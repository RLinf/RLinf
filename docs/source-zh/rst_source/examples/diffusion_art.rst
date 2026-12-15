DiffusionART
============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/wan.png
   :align: center
   :width: 45%

   使用 DiffusionART 训练的 SD3 与 Wan2.2 生成模型。

使用 DiffusionART 微调 SD3 或 Wan2.2，通过 OCR 奖励改善图像和视频中的文字渲染。完成 :doc:`共用准备步骤 <video_models>` 后，选择对应配置启动训练。

LIBERO 机器人 policy 的训练见 :ref:`LIBERO Object 与 Spatial（OpenPI π₀） <diffusion-art-libero>` 和 :ref:`LIBERO-Spatial（Cosmos3-Edge） <diffusion-art-cosmos3>`。

概览
----

图像和视频配置使用 LoRA、FSDP2 和确定性 ODE 采样，通过 OCR 相似度衡量文字准确性。LIBERO 支持用 FSDP 训练 OpenPI π₀，或用 FSDP2 搭配 SGLang rollout 训练 Cosmos3-Edge，奖励来自稀疏的任务成功信号。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 算法
      :text-align: center

      DiffusionART

   .. grid-item-card:: 模型
      :text-align: center

      SD3 / Wan2.2 / OpenPI π₀ / Cosmos3-Edge

   .. grid-item-card:: 环境 / 数据
      :text-align: center

      OCR 提示词 / LIBERO

   .. grid-item-card:: 训练
      :text-align: center

      FSDP / FSDP2 · LoRA · BF16

任务
~~~~

选择图像生成或视频生成配置。

.. list-table::
   :header-rows: 1
   :widths: 24 42 34

   * - 模型
     - 配置
     - 任务
   * - SD3.5 Medium
     - ``sd3_art_ocr``
     - 图像 OCR
   * - Wan2.2 TI2V 5B
     - ``wan22_ti2v_5b_art_video_ocr``
     - 文生视频 OCR

观测与动作
~~~~~~~~~~

每个生成结果对应一个 OCR 分数，视频奖励取采样帧的分数均值。

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 数据
     - 含义
   * - 观测
     - 文本提示词，目标文字用引号标出。
   * - 动作
     - 生成的图像或视频。
   * - 奖励
     - OCR 相似度分数，范围为 ``[0, 1]``。

ART 如何训练
------------

ART 根据同一提示词下各候选的奖励和最终潜变量计算共享更新方向。训练使用生成轨迹中的去噪状态，两个更新窗口共用第一次更新前冻结的速度目标。

算法推导与参考实现见 `DiffusionART 论文 <https://arxiv.org/abs/2610.12572>`_、`官方代码 <https://github.com/vanzll/DiffusionART>`_ 和 `项目页 <https://vanzll.github.io/diffusionart-project/>`_。

安装与运行
----------

中国大陆用户在 ``rlinf install`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。两个 ART 配置均使用 CPU OCR，完整共用说明见 :doc:`video_models`。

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

      在 ``examples/diffusion/config/sd3_art_ocr.yaml`` 中设置 ``actor.model.model_path``、``env.train.dataset.path`` 和 ``env.eval.dataset.path``\ （GPU 分配由 ``cluster.component_placement`` 控制），然后启动训练：

      .. code-block:: bash

         rlinf train sd3_art_ocr

   .. tab-item:: Wan2.2 TI2V 5B（视频 OCR）

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model diffusion && source .venv/bin/activate

      **2. 下载模型与数据**

      .. code-block:: bash

         hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir ./Wan2.2-TI2V-5B-Diffusers
         mkdir -p ./ocr_data
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/train.txt -o ./ocr_data/train.txt
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/test.txt -o ./ocr_data/test.txt

      **3. 启动训练**

      在 ``examples/diffusion/config/wan22_ti2v_5b_art_video_ocr.yaml`` 中设置 ``actor.model.model_path``、``env.train.dataset.path`` 和 ``env.eval.dataset.path``\ （GPU 分配由 ``cluster.component_placement`` 控制），然后启动训练：

      .. code-block:: bash

         rlinf train wan22_ti2v_5b_art_video_ocr

训练日志写入 ``logs/<timestamp>-<config>/``。图像 OCR 分数记录为 ``env/avg``，视频 OCR 分数记录为 ``env/video_ocr``，指标定义见 :doc:`训练指标 </rst_source/reference/metrics>`。

配置 ART 更新
~~~~~~~~~~~~~

每轮样本数为 ``env.train.total_num_envs * env.train.rollout_epoch``。默认 ``algorithm.art_updates_per_rollout=2``，每轮分两次更新，``actor.global_batch_size`` 取每轮样本数的一半。例如，96 个环境、12 个 rollout epoch 对应每轮 1152 个样本，全局 batch size 为 576。

主要更新参数如下：

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 参数
     - 作用
   * - ``algorithm.art_timestep_fraction``
     - 用于训练的去噪状态比例；SD3 为 ``0.5``，Wan 为 ``0.25``。
   * - ``algorithm.art_guidance_gain``
     - 奖励引导幅度，默认为 ``1.0``。
   * - ``algorithm.art_corrective_mask_enabled``
     - 启用偏移修正 mask，默认为 ``True``。
   * - ``algorithm.art_mask_threshold``
     - 偏移修正阈值，默认为 ``1e-5``，使用 ``sde_kl`` 度量。

.. _diffusion-art-results:

预期实验结果
------------

实验使用 4 张 NVIDIA A800 80 GB GPU、Wan2.2 TI2V 5B、LoRA（rank 为 ``32``，alpha 为 ``64``）、FSDP2、BF16 和 CPU OCR。生成设置为 512 × 512 分辨率、5 帧、10 个去噪步骤，guidance scale 为 ``1.0``。

ART 使用 ``wan22_ti2v_5b_art_video_ocr`` 配置，NFT 使用 ``wan22_ti2v_5b_nft_video_ocr`` 配置。训练奖励取最后 5760 条轨迹的 ``env/video_ocr`` 均值。多次运行的结果用均值 ± 样本标准差表示。

第一组实验中，ART 使用 ``video_level`` 奖励，NFT 使用 ``frame_level`` 奖励。

.. list-table:: 生成 40,320 条轨迹时的 Wan 视频 OCR 结果
   :header-rows: 1
   :widths: 24 8 16 12 20 20

   * - 方法
     - 运行次数
     - 每轮轨迹数
     - 学习率
     - 训练奖励
     - 训练耗时（h）
   * - ART
     - 1
     - 1152
     - 1e-4
     - 0.8584
     - 10.01
   * - NFT
     - 2
     - 576
     - 4e-4
     - 0.7565 ± 0.0544
     - 11.29 ± 0.52

在这组配置下，生成 40,320 条轨迹后，ART 的训练奖励比 NFT 均值高 **13.5%**，训练耗时少 **11.3%**。耗时取训练循环的计时结果。

第二组实验中，两种方法的每轮轨迹数和学习率相同，均使用 ``video_level`` 奖励，各运行一次。表中比较两次运行的前 29 轮。

.. list-table:: 生成 33,408 条轨迹时的 Wan 视频 OCR 结果
   :header-rows: 1
   :widths: 18 22 18 22 20

   * - 方法
     - 每轮轨迹数
     - 学习率
     - 训练奖励
     - 训练耗时（h）
   * - ART
     - 1152
     - 1e-4
     - 0.8446
     - 8.31
   * - NFT
     - 1152
     - 1e-4
     - 0.1076
     - 8.23

复现实验时，在对应配置中设置模型与数据目录，并使用以下共用设置：

.. dropdown:: 进阶配置（可选）

   .. code-block:: yaml

      cluster:
        component_placement:
          actor,env,rollout: "0-3"
      algorithm:
        group_size: 8
      actor:
        seed: 42
        model:
          wan22_ti2v_5b:
            max_generation_batch_size: 2
            compile_transformer_forward: True
            offload_auxiliary_modules: True
      env:
        train:
          total_num_envs: 96
          seed: 42
          reward:
            use_gpu: False
        eval:
          seed: 42
          reward:
            use_gpu: False
      runner:
        val_check_interval: -1

各组实验的 batch 和训练步数设置如下。两组 NFT 均使用 ``algorithm.nft_tau=[1.0,0.01,0,70]``。

.. list-table:: 分组训练配置
   :header-rows: 1
   :widths: 46 18 18 18

   * - 参数
     - ART，1152 条/轮
     - NFT，576 条/轮
     - NFT，1152 条/轮
   * - ``env.train.rollout_epoch``
     - 12
     - 6
     - 12
   * - ``actor.global_batch_size``
     - 576
     - 288
     - 576
   * - ``actor.micro_batch_size``
     - 2
     - 1
     - 2
   * - ``actor.optim.lr``
     - 1e-4
     - 4e-4
     - 1e-4
   * - ``env.train.reward.reward_type``
     - ``video_level``
     - ``frame_level``
     - ``video_level``
   * - ``runner.max_epochs`` / ``runner.max_steps``
     - 70
     - 70
     - 200
   * - ``runner.save_interval``
     - 10
     - -1
     - 10

.. _diffusion-art-libero:

LIBERO Object 与 Spatial
-------------------------

使用 OpenPI π₀ 在完整 LIBERO 轨迹上训练。单任务实验可用自然锚点分组建立基线，或用状态聚类比较相近状态下的动作。

.. list-table:: LIBERO ART 配置
   :header-rows: 1

   * - 任务套件
     - 自然锚点
     - 状态聚类
   * - Object
     - ``libero_object_0_art_openpi``
     - ``libero_object_0_art_cluster_openpi``
   * - Spatial
     - ``libero_spatial_0_art_openpi``
     - ``libero_spatial_0_art_cluster_openpi``

各配置默认训练 task 0，共 50 轮。

选择分组方式
~~~~~~~~~~~~

**自然锚点**\ （``algorithm.art_grouping=index``）比较从相同初始状态出发的轨迹，用各状态下的参考动作减小后续状态分叉带来的影响。先用这种方式建立基线，可以覆盖更多训练数据。

**状态聚类**\ （``algorithm.art_grouping=cluster``）比较同一任务中相近状态下的动作。只有成功入簇的状态参与参数更新，可通过 ``train/actor/cluster_row_frac`` 查看覆盖率。

该模式支持 ``libero_object``、``libero_spatial`` 和 ``libero_10``\ （``libero_10`` 需使用 ``RLinf/RLinf-Pi0-LIBERO-Long-SFT`` checkpoint）。

安装与运行
~~~~~~~~~~

下文结果使用 4 张 NVIDIA A800 80 GB GPU。配置通过 ``cluster.component_placement`` 将 actor、环境和 rollout 部署到同一组 GPU。系统依赖见 :doc:`../start/installation`。

.. tab-set::

   .. tab-item:: OpenPI π₀

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env libero && source .venv/bin/activate

      **2. 下载模型**

      .. code-block:: bash

         hf download RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT --local-dir ./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT

      **3. 启动训练**

      用自然锚点分组训练 Object task 0：

      .. code-block:: bash

         rlinf train libero_object_0_art_openpi \
           actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT

      用状态聚类训练 Spatial task 6：

      .. code-block:: bash

         rlinf train libero_spatial_0_art_cluster_openpi \
           actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT \
           'env.train.task_id_filter=[6]' 'env.eval.task_id_filter=[6]'

      训练其他单任务时，同时修改两个任务过滤器。每 10 轮评估一次，日志保存在 ``logs/<timestamp>-<config>/``。

.. warning::

   默认同时创建 128 个训练环境和 48 个评估环境，主机内存预算应超过 448 GiB。四张 A100 80 GB GPU 上的复现每轮约需 12 分钟。内存较小的机器可将训练环境和 batch size 减半，关闭训练中评估，每 10 轮保存一次：

   .. code-block:: bash

      rlinf train libero_object_0_art_openpi \
        actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT \
        env.train.total_num_envs=64 actor.global_batch_size=1536 \
        runner.val_check_interval=-1 runner.save_interval=10

   这会改变每轮轨迹预算。下表结果使用默认的 128 个训练环境。

.. dropdown:: Spatial 全部 10 个任务联合训练

   两种分组方式都训练 200 轮。由于 ``env.eval.total_num_envs=48`` 且 ``env.eval.max_episode_steps=240``，将 ``env.eval.max_steps_per_rollout_epoch`` 设为 ``2640`` 即可覆盖全部 500 个评估状态（``ceil(500 / 48) * 240 = 2640``）。

   如需使用状态聚类，将配置名替换为 ``libero_spatial_0_art_cluster_openpi``：

   .. code-block:: bash

      rlinf train libero_spatial_0_art_openpi \
        actor.model.model_path=./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT \
        runner.max_steps=200 runner.max_epochs=200 \
        env.train.task_id_filter=null env.eval.task_id_filter=null \
        env.eval.max_steps_per_rollout_epoch=2640

可视化与结果
~~~~~~~~~~~~

以下实验均使用 4 张 NVIDIA A800 80 GB GPU，actor 种子为 42，训练与评估环境种子均为 0。单任务每次评估 50 条轨迹；多次运行的结果用均值 ± 样本标准差表示。

.. list-table:: 自然锚点单任务成功率
   :header-rows: 1

   * - 任务
     - 完整运行次数
     - 第 50 轮
   * - Object 0
     - 3
     - 99.3% ± 1.2%
   * - Spatial 0
     - 1
     - 94.0%
   * - Spatial 1
     - 1
     - 100.0%
   * - Spatial 2
     - 1
     - 100.0%
   * - Spatial 3
     - 1
     - 94.0%
   * - Spatial 4
     - 1
     - 88.0%
   * - Spatial 5
     - 1
     - 0.0%
   * - Spatial 6
     - 4
     - 97.0% ± 2.6%
   * - Spatial 7
     - 1
     - 86.0%
   * - Spatial 8
     - 2
     - 86.0% ± 2.8%
   * - Spatial 9
     - 2
     - 71.0% ± 4.2%

Spatial 5 的初始 SFT 成功率为 2.0%，在稀疏二值奖励下成功轨迹过少，难以提供稳定更新信号。

.. list-table:: 状态聚类单任务成功率
   :header-rows: 1

   * - 任务
     - 完整运行次数
     - 第 50 轮
   * - Spatial 6
     - 2
     - 95.0% ± 1.4%
   * - Spatial 7
     - 1
     - 78.0%
   * - Spatial 8
     - 1
     - 86.0%
   * - Spatial 9
     - 1
     - 38.0%

联合训练每次用一个 policy 学习 Spatial 的全部 10 个任务，共训练 200 轮，每次评估 500 条轨迹。

.. list-table:: Spatial 全部 10 个任务联合训练成功率
   :header-rows: 1

   * - 分组方式
     - 完整运行次数
     - 第 200 轮
     - 最高成功率
     - 对应轮次
   * - 自然锚点
     - 1
     - 74.0%
     - 75.0%
     - 190
   * - 状态聚类
     - 1
     - 72.6%
     - 77.6%
     - 170

运行 ``tensorboard --logdir ./logs`` 查看 ``eval/success_once``。状态聚类模式下，``train/actor/cluster_row_frac`` 表示入簇覆盖率，``train/actor/cluster_active_frac`` 表示产生非零引导的簇占比。通用训练与评估指标见 :doc:`../reference/metrics`。

默认配置在训练中评估，checkpoint 保存处于关闭状态。如需 :doc:`独立评估 LIBERO <../evaluations/guides/libero>`，训练时设置 ``runner.save_interval=10``，再用 π₀ 配置 ``libero_goal_openpi_eval`` 调整任务集和评估步数。评估指南中的 Spatial/Object OpenPI 配置使用 π₀.₅。

独立评估时，``rollout.model.model_path`` 保持指向下载的 SFT 模型，以读取归一化统计；``runner.ckpt_path`` 指向已保存的 ``actor/model_state_dict/full_weights.pt``。

.. _diffusion-art-cosmos3:

LIBERO-Spatial（Cosmos3-Edge）
------------------------------

用 ``libero_spatial_art_cosmos3_edge_sglang`` 在 LIBERO-Spatial 上以 DiffusionART 训练 Cosmos3-Edge SFT policy。默认在 4 张 NVIDIA A800 / A100 80 GB GPU 上运行，采用自然锚点分组（``algorithm.art_grouping: index``）和 SGLang rollout 后端。

安装与运行
~~~~~~~~~~

开始前先准备好 SFT 导出的 Cosmos3-Edge ``model_diffusers`` 目录（见 :doc:`Cosmos3 监督微调 <embodied/sft_cosmos3>` 中的 :ref:`导出 Checkpoint <cosmos3-checkpoint-conversion>`）与 ``Wan2.2_VAE.pth``。如果已在 :ref:`Cosmos3-Edge Diffusion-NFT <cosmos3-sglang-install>` 中建好 ``.venv-sglang``，直接激活即可，不必重复安装。

.. tab-set::

   .. tab-item:: SGLang Rollout

      **1. 安装环境**

      在 ``.venv-sglang`` 中安装 LIBERO、含 Cosmos3 动作采样扩展的 SGLang 0.5.19 与 ``cosmos-framework``：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate

      **2. 启动训练**

      传入本地模型、VAE 与动作统计路径，启动训练：

      .. code-block:: bash

         rlinf train libero_spatial_art_cosmos3_edge_sglang --venv .venv-sglang \
           actor.model.model_path=./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers \
           actor.model.wan_vae_path=./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
           actor.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

      启动时，RLinf 会在每张 rollout GPU 上自动启动一个 SGLang server，训练结束后自动关闭。日志与 checkpoint 保存在 ``logs/<timestamp>-libero_spatial_art_cosmos3_edge_sglang/``。

.. dropdown:: 关键配置与权重导出

   ``examples/embodiment/config/libero_spatial_art_cosmos3_edge_sglang.yaml`` 中的主要配置项如下：

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - 配置项
        - 说明
      * - ``algorithm.art_timestep_fraction``
        - 默认 ``0.25``，SGLang 服务端每步决策从 30 个去噪步中预选 7 步。
      * - ``actor.global_batch_size``
        - 设为 ``512``，将 64 个环境 × 16 个决策步拆为两次互不重叠的 ART 更新。
      * - ``rollout.enable_offload`` / ``actor.enable_offload``
        - 同卡显存紧张时开启，在 rollout 与 actor 阶段之间自动卸载权重。

   训练结束后，将保存的 actor 权重导出为 ``model_diffusers`` 目录，用于 :doc:`Cosmos3 SGLang 评测 <../evaluations/guides/cosmos3_sglang>`：

   .. code-block:: bash

      python -m toolkits.cosmos3.convert_checkpoint \
        --src ./logs/<timestamp>-libero_spatial_art_cosmos3_edge_sglang/libero_spatial_art_cosmos3_edge_sglang/checkpoints/global_step_50/actor/model_state_dict/full_weights.pt \
        --base-model-path ./assets/Cosmos3-Edge \
        --out ./assets/cosmos3-edge-art-step50

运行 ``tensorboard --logdir ./logs`` 查看 ``env/success_once`` 与 ``env/return``\ （指标定义见 :doc:`../reference/metrics`）。按上文导出权重后，参考 :doc:`Cosmos3 SGLang 评测 <../evaluations/guides/cosmos3_sglang>` 运行 500 条独立轨迹评估。
