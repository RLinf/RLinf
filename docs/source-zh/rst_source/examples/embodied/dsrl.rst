DSRL
====

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/dsrl.png
   :align: center
   :width: 70%

   DSRL 在噪声空间中操控冻结的扩散策略。

使用 **DSRL（Diffusion Steering via Reinforcement Learning）** 对预训练的 **Pi0 扩散策略** 做强化学习微调。DSRL 在潜在噪声空间中训练轻量 SAC 智能体来引导冻结的 Pi0 策略，紧凑版本约需 500K 可训练参数。

相关论文： `Steering Your Diffusion Policy with Latent Space Reinforcement Learning <https://arxiv.org/abs/2506.15799>`_ （CoRL 2025, Wagenmaker et al.）

参考实现： `dsrl_pi0 <https://github.com/nakamotoo/dsrl_pi0>`_

核心思路：

1. **轻量级 SAC 智能体**：一个小型 SAC 智能体（约 500K 参数），配备紧凑的 CNN/MLP 编码器，处理观测并在潜在空间中生成噪声。
2. **噪声注入**：生成的噪声作为初始噪声输入到 Pi0 的扩散去噪器中，替代随机采样。
3. **冻结 VLM 主干**：预训练的 Pi0 VLM 和扩散专家模块保持冻结，保留泛化能力。
4. **噪声空间中的 SAC 训练**：SAC 智能体在噪声空间上使用环境奖励训练，采用 10 个 Q-head 集成的 critic 实现稳定的价值估计。

概览
----------------------------------------

DSRL 训练 SAC 智能体，为冻结的扩散策略选择初始噪声。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 算法
      :text-align: center

      DSRL (SAC)

   .. grid-item-card:: 模型
      :text-align: center

      π₀（Compact）、π₀.₅（Reference）

   .. grid-item-card:: 环境 / 数据
      :text-align: center

      LIBERO-Spatial

   .. grid-item-card:: 训练
      :text-align: center

      Reference 约 256 万个可训练参数

| **你将完成：** 安装（同 π₀）→ 运行 ``rlinf train`` → 观察 ``env/success_once``。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · 预训练的 π₀ 或 π₀.₅ 检查点（见 :doc:`pi0`）。

任务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 字段
     - 说明
   * - 环境
     - LIBERO-Spatial——强调空间推理的桌面操作。
   * - 观测
     - 8 维本体感知 + RGB 图像。
   * - 动作
     - 由 π₀ 冻结的扩散去噪器生成的连续动作，由 SAC 噪声操控。

DSRL 原理
----------------------------------------

**DSRL 流程**

1. **观测编码**：轻量级 CNN（64×64 → 64 维）和状态编码器（8 维 → 64 维）处理观测数据。

2. **噪声生成**：压缩高斯噪声 policy（SquashedNormal 分布）为每个动作步生成 32 维潜空间噪声动作。

3. **扩散去噪**：生成的噪声替代随机初始噪声注入 Pi0 的扩散动作采样流程，冻结的扩散去噪器将噪声转换为真实动作。

4. **SAC 训练**：标准 SAC 配合自动熵调节训练噪声生成器：

   - **Actor**：3 层 MLP 的压缩高斯噪声 policy（128 维隐藏层）
   - **Critic**：10 个 Q 网络集成（共约 500K 参数）
   - **目标网络**：Float32 EMA 影子缓冲区，解决 bfloat16 精度问题

安装与运行
----------

.. include:: _setup_common.rst

DSRL 与 :doc:`pi0` 共用 OpenPI 环境与模型依赖。

.. tab-set::

   .. tab-item:: LIBERO（OpenPI π₀）
      :sync: dsrl-pi0

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      下载 LIBERO-Spatial 对应的 OpenPI π₀ SFT 检查点：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT --local-dir ./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT

      **3. 启动训练**

      .. list-table::
         :header-rows: 1
         :widths: 26 48 26

         * - 配方
           - 配置
           - 命令后缀
         * - OpenPI π₀ + DSRL
           - ``examples/embodiment/config/libero_spatial_dsrl_openpi.yaml``
           - ``libero_spatial_dsrl_openpi``

      .. include:: _model_path.rst

      .. code-block:: bash

         rlinf train libero_spatial_dsrl_openpi

   .. tab-item:: OpenPI π₀.₅（Reference）

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      下载公开检查点及随附的归一化统计。配方使用 ``pi05_libero``，并设置 ``discrete_state_input=False``。

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --revision 45ccfcc4e28634f1576ebf78cab0fbe2fd82432d --local-dir ./models/RLinf-Pi05-LIBERO-SFT

      **3. 启动训练**

      在 LIBERO Spatial Task0 上启动训练。同步运行器每十轮在八个有序初态上评估一次，并保存检查点。

      .. code-block:: bash

         rlinf train libero_spatial_dsrl_reference_openpi_pi05 -- actor.model.model_path="$PWD/models/RLinf-Pi05-LIBERO-SFT"

      :doc:`独立评估 </rst_source/evaluations/index>` 时，给 ``rlinf eval`` 同时传入 ``actor.model.model_path="$PWD/models/RLinf-Pi05-LIBERO-SFT"`` 和 ``runner.ckpt_path=<step>/actor/model_state_dict/full_weights.pt``，其中 ``<step>`` 是保存检查点的轮次目录。

      恢复训练时，保留 ``actor.model.model_path="$PWD/models/RLinf-Pi05-LIBERO-SFT"``，通过 ``runner.resume_dir`` 指定已写完的轮次目录，并使用与存档相同的 actor 进程数。完整存档包含回放数据及各进程的查询调度状态。环境和采样随机数流不保证逐步重现。

      .. dropdown:: 训练设置

         每次查询执行十个动作，解码器运行四个 Euler 步。actor、critic、目标网络及温度参数使用 FP32。冻结的解码器沿用 OpenPI 精度。累计有效查询超过 500 后，每个新增有效查询对应五次更新。采集进程收到首次 actor 更新前使用高斯噪声。

         保留 ``env.train.ignore_terminations=False``，并确保单回合步数可被动作块长度整除。该配方分别取 400 和 10。

.. dropdown:: 进阶配置（可选）

   ``libero_spatial_dsrl_openpi.yaml`` 中主要的默认 DSRL、SAC 与环境超参数如下：

   .. code-block:: yaml

      actor:
        model:
          openpi:
            use_dsrl: True              # 启用 DSRL 模式
            dsrl_state_dim: 8           # 机器人本体感知维度
            dsrl_action_noise_dim: 32   # 每步噪声动作维度
            dsrl_num_q_heads: 10        # 集成 critic 中的 Q-head 数量
            dsrl_image_latent_dim: 64   # 图像编码器输出维度
            dsrl_state_latent_dim: 64   # 状态编码器输出维度
            dsrl_hidden_dims: [128, 128, 128]  # MLP 隐藏层维度

      algorithm:
        adv_type: embodied_sac
        loss_type: embodied_sac
        gamma: 0.999             # 折扣因子
        tau: 0.005               # 目标网络软更新系数
        update_epoch: 200        # 每次交互后的训练步数
        train_actor_steps: 10    # actor 训练延迟步数（先训练 critic）
        entropy_tuning:
          alpha_type: softplus
          initial_alpha: 1.0
          target_entropy: -16
          optim:
            lr: 3.0e-4

      env:
        train:
          total_num_envs: 16
          use_step_penalty: True  # 使用 -1/0 奖励风格（步惩罚 + 终止奖励）
          max_episode_steps: 240
        eval:
          total_num_envs: 500
          use_step_penalty: True

可视化与结果
----------------------------------------

使用公开 π₀.₅ 检查点时，Reference 在 LIBERO Spatial Task 0 的同一组固定初态上，训练前和完成 2,215 次 SAC 更新后均取得 8/8。训练从第 1,415 次更新时保存的检查点恢复。

运行 ``tensorboard --logdir ./logs --port 6006`` 查看 ``env/success_once`` 曲线，通过 ``env.eval.video_cfg.save_video=True`` 开启评测视频录制，完整指标和日志后端配置见 :doc:`训练指标 <../../reference/metrics>`。

DSRL 相关指标：

- **环境指标**：

  - ``env/episode_len``：该回合实际经历的环境步数
  - ``env/return``：回合总回报
  - ``env/reward``：环境的 step-level 奖励
  - ``env/success_once``：回合中至少成功一次标志（0 或 1）

- **训练指标**：

  - ``train/sac/critic_loss``：Q 函数集成的损失
  - ``train/critic/grad_norm``：Q 函数的梯度范数

  - ``train/sac/actor_loss``：策略损失（噪声空间中的 GaussianPolicy）
  - ``train/actor/entropy``：策略熵
  - ``train/actor/grad_norm``：策略的梯度范数

  - ``train/sac/alpha_loss``：温度参数的损失
  - ``train/sac/alpha``：温度参数的值

  - ``train/replay_buffer/size``：当前重放缓冲区的大小
  - ``train/replay_buffer/utilization``：重放缓冲区的利用率
