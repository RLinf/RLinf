OpenPI
======

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 40%

   OpenPI π₀ / π₀.₅ 视觉-语言-动作模型。

RLinf 提供与官方 JAX 数值对齐的原生 PyTorch OpenPI 实现，覆盖从 **全量监督微调（SFT）**、**在线强化学习（PPO / GRPO）** 到 **视觉短期记忆（Visual Short Memory）** 的完整链路。

按训练阶段选择对应指南：

.. grid:: 1 3 3 3
   :gutter: 3

   .. grid-item-card:: OpenPI 监督微调
      :link: sft_openpi
      :link-type: doc

      在 LIBERO、BEHAVIOR-1K、RoboTwin 及自定义 LeRobot 数据集上对 π₀ / π₀.₅ 做全量 SFT（含 FP32 权重转换、JAX 对齐配置与 EMA）。

   .. grid-item-card:: OpenPI 强化学习
      :link: pi0
      :link-type: doc

      在 LIBERO、ManiSkill、MetaWorld、CALVIN 等仿真环境中，使用 Flow-SDE / Flow-Noise 对 π₀ / π₀.₅ 做 PPO / GRPO 微调。

   .. grid-item-card:: OpenPI 视觉短期记忆
      :link: pi0/short_memory
      :link-type: doc

      在 LIBERO-Mem 上为 OpenPI π₀.₅ 引入多帧相机历史条件，完成 SFT 与评测。

如需真机端到端指南（遥操作采集 → SFT → 真机部署），请参阅 :doc:`双臂 ARX X5 π₀.₅ <arx5>`、:doc:`Franka π₀ <franka_pi0_sft_deploy>`、:doc:`双臂 Franka π₀.₅ <dual_franka_openpi_pytorch>`、:doc:`双臂 YAM π₀.₅ <yam_openpi>`、:doc:`SO-101 π₀.₅ <so101>` 与 :doc:`UR5e π₀.₅ <ur5e>`。如需基于无分类器引导（``openpi.task: cfg``）的离线强化学习流程，请参阅 :doc:`RECAP <recap>` 与 :doc:`STEAM <steam>`。

.. toctree::
   :hidden:
   :maxdepth: 1

   OpenPI 监督微调 <sft_openpi>
   OpenPI 强化学习 <pi0>
   OpenPI 视觉短期记忆 <pi0/short_memory>
