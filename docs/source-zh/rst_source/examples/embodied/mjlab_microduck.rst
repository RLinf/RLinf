mjlab（Microduck）强化学习
==========================

使用 PPO 和 `mjlab <https://github.com/mujocolab/mjlab>`__\ （MuJoCo Warp）在 `Microduck <https://github.com/pollen-robotics/microduck_rl>`__ 双足行走与动作任务上训练 50 Hz MLP policy。仿真通过 `BAM <https://github.com/Rhoban/bam>`__ 模拟电压控制的 Dynamixel XL330 执行器。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      MLP

   .. grid-item-card:: 算法
      :text-align: center

      PPO

   .. grid-item-card:: 任务
      :text-align: center

      Velocity · VelStand · StandUp · SitStand · GroundPick · BallKick · Roulade · Rollers

   .. grid-item-card:: 硬件
      :text-align: center

      单节点 · 单张 NVIDIA GPU

| **你将完成：**\ 安装 → 选择任务 → 启动训练 → 查看 ``eval/return``\ 。
| **前置条件：**\ :doc:`安装 </rst_source/start/installation>` · 支持 CUDA 的 NVIDIA GPU（用于运行 MuJoCo Warp）。

任务
~~~~

用 ``env.train.task_id`` 和 ``env.eval.task_id`` 指定任务。Velocity、VelStand、StandUp、SitStand、GroundPick、BallKick 和 Rollers 任务还提供齿轮间隙变体，在 ``MicroDuck`` 前加上 ``-Backlash`` 即可切换（例如 ``Mjlab-Velocity-Flat-Backlash-MicroDuck``\ ）。

.. list-table::
   :header-rows: 1
   :widths: 46 16 38

   * - 任务 ID
     - 地形
     - 任务目标
   * - ``Mjlab-Velocity-{Flat,Rough}-MicroDuck``
     - 平地 / 崎岖
     - 速度指令与头部姿态跟踪
   * - ``Mjlab-VelStand-{Flat,Rough}-MicroDuck``
     - 平地 / 崎岖
     - 行走与倒地起身一体化 policy
   * - ``Mjlab-StandUp-{Flat,Rough}-MicroDuck``
     - 平地 / 崎岖
     - 倒地起身并保持站姿
   * - ``Mjlab-SitStand-{Flat,Rough}-MicroDuck``
     - 平地 / 崎岖
     - 按指令在坐姿与站姿间切换
   * - ``Mjlab-GroundPick-{Flat,Rough}-MicroDuck``
     - 平地 / 崎岖
     - 下蹲触地后恢复站立
   * - ``Mjlab-BallKick-Flat-MicroDuck``
     - 平地
     - 向前踢出 70 mm 小球
   * - ``Mjlab-Roulade-Flat-MicroDuck``
     - 平地
     - 前滚翻并双脚落地
   * - ``Mjlab-Velocity-Flat-MicroDuck-Rollers``
     - 平地
     - 被动轮滑速度跟踪

观测与动作
~~~~~~~~~~

所有 Microduck policy 共用同一套 61 维 actor 观测与 14 维动作空间，导出的 ONNX 模型可以直接在真机运行时热切换。

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - 字段
     - 规格
   * - 观测
     - Actor（61 维）：机体角速度（3）、重力投影（3）、相对关节位置（14）、关节速度（14）、上一步动作（14）以及指令 ``[twist(3), head_pose(4), body_pose(6)]``\ 。Critic（76 维）：无噪声、无偏置的 actor 观测项，附加机体线速度（3）、双足离地高度（2）、腾空时间（2）、接触标志（2）和足底接触力（6）。
   * - 动作
     - 14 维连续关节位置目标（左腿 5、颈部与头部 4、右腿 5），通过 BAM XL330 执行器模型以 50 Hz 执行。
   * - 奖励
     - 由 ``mjlab`` 计算各任务的稠密奖励与正则项。
   * - 提示词
     - 无。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: MLP

      **1. 安装环境**

      在 Python 3.12 虚拟环境中安装 ``mjlab`` 依赖并激活环境：

      .. code-block:: bash

         bash requirements/install.sh --no-flash-attn embodied --env mjlab
         source .venv/bin/activate

      .. note::

         安装脚本会将 ``pollen-robotics/microduck_rl`` 克隆到虚拟环境中。代码采用 Apache-2.0 协议，3D 机器人网格采用 CC BY-NC-SA 4.0 协议。

      **2. 启动训练**

      在仓库根目录启动平地行走训练：

      .. code-block:: bash

         bash examples/embodiment/run_embodiment.sh mjlab_microduck_ppo_mlp

      这条命令加载 ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml`` 和 ``examples/embodiment/config/env/mjlab_microduck.yaml``\ ，默认在单张 GPU 上以 4096 个并行环境训练。

      切换到其他 Microduck 任务时，修改 ``examples/embodiment/config/env/mjlab_microduck.yaml`` 中的 ``task_id``\ （例如 ``Mjlab-Velocity-Rough-Backlash-MicroDuck``\ ），再重新运行 ``run_embodiment.sh``\ 。

      如果要快速验证或显存较小，可以在 ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml`` 中同步调小 ``env.train.total_num_envs``\ 、\ ``actor.micro_batch_size`` 和 ``actor.global_batch_size``\ 。

      如果要将训练好的 checkpoint 导出为 ONNX 供下游运行时使用，见 ``toolkits/mjlab/README.md``\ 。

可视化与结果
------------

``run_embodiment.sh`` 默认把训练日志和 checkpoint 写入 ``<train_log_path>``\ （\ ``./logs/<timestamp>-mjlab_microduck_ppo_mlp``\ ）。在仓库根目录启动 TensorBoard：

.. code:: bash

   tensorboard --logdir ./logs --port 6006

在 TensorBoard 中查看 ``eval/return``\ 、\ ``env/return``\ 、\ ``env/episode_len`` 以及各项 ``Episode_Reward/*`` 指标。共享指标定义见 :doc:`训练指标 <../../reference/metrics>`\ 。

训练期间每 ``runner.val_check_interval`` 步（默认 ``250``\ ）会自动执行一次评估。如需在训练期间录制评估视频，可在 ``examples/embodiment/config/mjlab_microduck_ppo_mlp.yaml`` 中将 ``env.eval.video_cfg.save_video`` 设为 ``True``\ ；测试训练吞吐时请关闭录像。

下图展示了在单张 RTX 4090、4096 个并行环境下训练 ``Mjlab-Velocity-Flat-MicroDuck`` 5000 步的曲线（\ ``env/return`` 达到 124.8，\ ``env/episode_len`` 达到 967.7 / 1000；中途的小幅回落对应课程难度提升）：

.. raw:: html

   <div style="display: flex; justify-content: space-between; gap: 12px;">
     <div style="flex: 1; text-align: center;">
       <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/mjlab_microduck/return_curve.png" alt="Microduck 回合回报曲线" style="width: 100%;"/>
       <p><em>回合回报（env/return）</em></p>
     </div>
     <div style="flex: 1; text-align: center;">
       <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/mjlab_microduck/episode_len_curve.png" alt="Microduck 回合长度曲线" style="width: 100%;"/>
       <p><em>回合长度（env/episode_len）</em></p>
     </div>
   </div>

评估
----

使用 ``evaluations/run_eval.sh`` 单独评估已保存的 actor checkpoint（完整 CLI 参数见 :doc:`评测 CLI <../../evaluations/reference/cli>`\ ）：

.. code:: bash

   bash evaluations/run_eval.sh mjlab mjlab_microduck_ppo_mlp_eval \
       runner.ckpt_path=<train_log_path>/mjlab_microduck_ppo_mlp/checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt

单独评估将结果写入 ``./logs/<timestamp>-mjlab_microduck_ppo_mlp_eval``\ ，默认在 ``video/eval`` 子目录录制评估视频。追加 ``env.eval.video_cfg.save_video=false`` 可关闭录像，追加 ``env.eval.task_id=<task_id>`` 可评估其他 Microduck 任务，追加 ``env.eval.play_mode=true`` 可从训练扰动配置（平地速度每 3–6 秒随机推力）切换到无头压力测试预设（不打开交互式窗口）：

- **速度 / 坐起 / 踢球任务**\ （Velocity / SitStand / BallKick）：将随机推力间隔缩短至 0.5–1.0 秒，用于测试抗推稳定性。
- **崎岖地形任务**\ （\ ``*-Rough-*``\ ）：关闭地形难度课程，使评估直接覆盖完整地形难度。
- **行走与倒地起身任务**\ （\ ``VelStand``\ ）：倒地后不提前终止回合，并施加更强、更频繁的推倒扰动，用于在单回合内连续测试倒地后起身能力。

下方视频展示了第 5000 步 checkpoint 在 ``Mjlab-Velocity-Flat-MicroDuck`` 上的单独评估效果（\ ``play_mode=false``\ ，16 个并行环境平均 ``eval/return`` 为 149.8，平均 ``eval/episode_len`` 为 903.8 / 1000）：

.. raw:: html

   <div style="text-align: center;">
     <video controls autoplay loop muted playsinline preload="metadata" width="640">
       <source src="https://raw.githubusercontent.com/RLinf/misc/main/pic/mjlab_microduck/microduck_walk_eval.mp4" type="video/mp4">
       你的浏览器不支持视频播放。
     </video>
   </div>

自定义硬件 Sim2Real 适配（Feetech HD-1910 示例）
------------------------------------------------

如果你的 Microduck 并非官方 Dynamixel XL330 + Raspberry Pi Zero 方案（例如采用 **飞特 Feetech HD-1910 串口总线舵机 + Radxa Cubie A7Z + 后置 NP-F550 2S 锂电池**，整机约 987 g），直接部署官方 XL330 策略通常会遇到重心偏差、低频自激振荡或前推无法自平衡等问题。

RLinf 在 ``rlinf/envs/sim/mjlab/tasks/microduck_hd1910.py`` 中提供了一套完整的自定义硬件任务 ``Mjlab-Velocity-Flat-MicroDuck-HD1910`` 及其配置文件 ``examples/embodiment/config/mjlab_microduck_hd1910_ppo_mlp.yaml``\ 。启动方式与标准任务一致：

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh mjlab_microduck_hd1910_ppo_mlp

训练完成后可用 ``toolkits/mjlab/verify_hd1910_mujoco.py`` 做纯 MuJoCo 闭环体检，再用 ``toolkits/mjlab/export_onnx.py --opset 17`` 导出 ONNX 部署到真机。

Sim2Real 关键参数说明与调参指南
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在 ``rlinf/envs/sim/mjlab/tasks/microduck_hd1910.py`` 中，所有影响真机迁移的核心参数分为 5 类，可按实机辨识结果逐项调整：

**1. 质量与质心对齐（``get_hd1910_walk_spec``）**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - 参数
     - 当前值
     - 物理含义与调参方法
   * - ``trunk_base.mass`` / ``ipos[0]``
     - ``0.290 kg`` / ``+0.010 m``
     - 躯干含后置电池质量与前后质心位置。**调参原则**：在零位姿下计算整机仿真质心 ``Sim COM X``，使其尽量贴近脚掌几何中心 ``Foot geom X``\ （当前 ``+13.9 mm`` vs ``+14.5 mm``\ ）。若仿真质心比脚心靠后 10 mm 以上，策略在竖直站立时会学出永久前倾踝偏置，导致真机前推救不回来。
   * - ``jaw_soft`` 质量缩放与 ``ipos[0]``
     - ``×1.45`` / ``+0.033 m``
     - 头部主控板、散热风扇与驱动板的前置负载。若更换更轻/更重的计算板或加装摄像头，按实称质量同比调整缩放倍数与前移量。
   * - ``_LEG_BODIES`` / ``_HEAD_BODIES``
     - ``×1.20`` / ``×1.25``
     - 飞特舵机、金属舵盘与打印件相较官方 XL330 方案的质量比例。
   * - ``randomize_mass_inertia`` / ``randomize_head_com``
     - ``±20%`` / ``±25 mm (X)``
     - 躯干与头部的质量、惯量及质心域随机化（约等价 ``±14 mm`` 整机质心覆盖），用于吸收装机重心误差、线束拉扯与电池配重差异。

**2. 零位站姿（``HOME_FRAME_HD1910``）**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - 参数
     - 当前值
     - 物理含义与调参方法
   * - ``left/right_hip_roll``
     - ``-5°`` / ``+5°``
     - 保证静止站立时双脚底面完全平贴桌面，避免脚掌内/外刃悬空。
   * - ``left/right_knee``
     - ``57.3°`` 折角（``±0.0049 rad``\ ）
     - 标准 ``<`` 鸟腿折角。**注意**：若把零位折角设得过深（如 ``86°``\ ）且 ``pose`` 容忍度太窄，策略容易在训练早期发生奖励饱和并演化为深蹲步态。
   * - ``_TRIM6_RAD`` （髋/踝同步偏移）
     - ``+6.0°``
     - 保持膝盖折角与脚掌水平不变，将双髋向竖直方向回正 ``6°`` 并让双踝同步补偿 ``6°``\ ，等价于把脚掌相对髋部前移约 ``11 mm``\ （重心后移回脚底正中）。**必须与真机部署脚本的 ``--com-trim`` 保持完全一致。**
   * - ``reset_base.z`` / ``nominal_height``
     - ``0.118~0.128 m`` / ``0.117 m``
     - 与零位站姿对应的躯干离地高度，调整零位膝盖折角时需同步更新。

**3. 满载执行器动力学与延迟（``HD1910_ACTUATORS``）**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - 参数
     - 当前值
     - 物理含义与调参方法
   * - ``stiffness`` / ``damping``
     - ``2.0`` / ``0.22``
     - 仿真 PD 刚度（N·m/rad）与阻尼（N·m·s/rad）。**极关键**：真机若用原厂高刚度（如 HD-1910 满电 ``Kp=32``，等效 ``~6.5 N·m/rad``\ ）跑软刚度策略会触发 **7 Hz 俯仰共振**；部署时应通过舵机易失 SRAM 寄存器将腿部 ``Kp/Kd`` 调至与仿真时间常数 ``kd/kp`` 匹配的区间（如 ``Kp=12..16, Kd=48..60``\ ）。
   * - ``effort_limit`` / ``saturation_effort``
     - ``0.60`` / ``0.72 N·m``
     - 对应真机防欠压重启的安全限扭（``Torque_Limit=550``\ ）。若真机提高或降低限扭，按比例同步修改。
   * - ``velocity_limit``
     - ``6.5 rad/s``
     - 实测满载舵机峰值角速度（空载与 50 Hz 轨迹拟合值 ``6.2~6.9 rad/s``\ ）。
   * - ``delay_min_lag`` / ``delay_max_lag``
     - ``7 ~ 13`` 步（``35~65 ms``\ ）
     - 5 ms 物理子步下的纯通信+控制延迟；叠加上层执行器一阶响应后对应真机实测的 **`60~80 ms` 满载闭环滞后**。若仿真延迟设得过小（如 20 ms），真机一提高增益就会在 2.5 Hz 发生极限环自激振荡。
   * - ``randomize_pd_gains`` / ``effort_limits`` / ``joint_friction``
     - ``0.65~1.50×`` / ``0.75~1.25×`` / ``0.5~1.5×``
     - 覆盖电池电压从满电 ``8.4 V`` 跌到 ``6.8 V`` 的扭矩衰减，以及不同舵机单体的齿轮摩擦差异。

**4. 动作空间与原生平滑正则**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - 参数
     - 当前值
     - 物理含义与调参方法
   * - ``joint_pos.scale`` / ``clip``
     - ``0.50`` / ``(-1.5, 1.5)``
     - 每单位策略输出对应 ``0.50 rad``\ ，最大相对摆幅限制在 ``±0.75 rad (±43°)``\ 。相比 ``scale=1.0``，可大幅抑制高频抖动，且保留足够大步幅。部署端 ``--action-scale`` 与 ``--action-clip`` 必须严格对齐，且喂给 ``obs[34:48]`` 的 ``last_action`` 必须是 **缩放与裁剪前的原始输出**。
   * - ``torque_l2``
     - ``-0.02``
     - 惩罚总输出力矩平方，消除舵机高频对抗发抖并降低功耗发热。
   * - ``action_rate_weight`` 课程
     - ``-0.45 → -1.80``
     - 逐步加强相邻步动作变化率惩罚，使策略在原生部署（少用或不用重度软件 EMA 滤波，避免引入额外相位滞后）下依然顺滑。

**5. 姿态、静止站立与抗推课程**

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - 参数
     - 当前值
     - 物理含义与调参方法
   * - ``pose`` （``weight=2.0``\ ）与 ``leg_pose_l2`` （``-0.45``\ ）
     - ``std`` 站立 ``0.12~0.20`` / 行走 ``0.15~0.40``
     - 高斯 ``pose`` 奖励配非饱和二次项 ``leg_pose_l2``\ ，既能把静止腿型稳定在标定零位，又防止大偏移时梯度消失。
   * - ``head_pose_tracking``
     - ``weight=2.5, std=0.25``
     - 约束颈部与头部稳定，消除行走时的剧烈点头/摇头。
   * - ``stand_still`` 与 ``standing_envs`` 课程
     - ``-1.20`` / ``25% → 40%``
     - 零速度指令时惩罚腿部角速度与躯干漂移，确保真机松手站立时静止不动而非原地踏步或慢漂。
   * - ``push_robot.velocity_range``
     - ``x: ±0.42`` / ``y: ±0.30 m/s``
     - 训练期每 3–6 秒施加对称前后/侧向速度冲击，决定真机抗推时能否主动迈步救车。
   * - Actor 观测噪声 ``Unoise``
     - ``gyro ±0.03`` / ``grav ±0.02`` / ``dq ±0.35``
     - 匹配真实 LSM6DSV16X 陀螺仪噪声及 50 Hz 位置差分速度噪声。

致谢
----

本示例基于以下开源项目构建：

- `pollen-robotics/microduck_rl <https://github.com/pollen-robotics/microduck_rl>`__\ ：提供 Microduck 机器人模型、任务定义、奖励与域随机化配置以及 sim2real 方案（代码采用 Apache-2.0 协议，3D 机器人网格采用 CC BY-NC-SA 4.0 协议）。
- `mujocolab/mjlab <https://github.com/mujocolab/mjlab>`__\ ：提供基于 MuJoCo Warp 的强化学习环境框架。
- `Rhoban/bam <https://github.com/Rhoban/bam>`__\ ：提供 BAM Dynamixel XL330 执行器模型。
