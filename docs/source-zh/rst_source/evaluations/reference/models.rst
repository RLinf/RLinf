支持的模型
==========

评测配置通过 ``defaults`` 组合 ``examples/embodiment/config/model/`` 中的模型预设，并在 ``rollout.model`` 下覆盖 ``model_path`` 等字段。``evaluations/`` 中已有开箱配置的模型如下：

.. list-table::
   :header-rows: 1
   :widths: 22 16 62

   * - 模型
     - ``model_type``
     - 示例配置
   * - π₀ / π₀.₅（OpenPI）
     - ``openpi``
     - ``libero_spatial_openpi_pi05_eval``、``libero_10_apxinf_pi05_eval``\ （ApxInf）、``behavior_openpi_pi05_eval``、``robolab_pi05_droid_jointpos``、``robotwin_adjust_bottle_openpi_eval``、``realworld_pnp_eval`` 等
   * - OpenVLA-OFT
     - ``openvla_oft``
     - ``libero_10_openvlaoft_eval``、``robotwin_place_empty_cup_openvlaoft_eval``、``maniskill_ood_openvlaoft_eval`` 等
   * - StarVLA
     - ``starvla``
     - ``libero_spatial_starvla_eval``
   * - DreamZero
     - ``dreamzero``
     - ``libero_spatial_dreamzero_eval``、``libero_spatial_dreamzero_eval_sglang``、``realworld_pnp_eval_dreamzero``
   * - Psi0
     - ``psi0``
     - ``simple_psi0_eval``
   * - Evo-1
     - ``evo1``
     - ``libero_spatial_evo1_eval``
   * - FastWAM
     - ``fastwam``
     - ``libero_spatial_fastwam_eval``、``libero_object_fastwam_eval``、``libero_goal_fastwam_eval``、``libero_10_fastwam_eval``
   * - Cosmos3
     - ``cosmos3``
     - ``libero_spatial_cosmos3_edge_eval_sglang``、``libero_spatial_cosmos3_nano_eval_sglang``、``libero_spatial_cosmos3_nano_eval_hf``
   * - FLUX 3 Action
     - ``flux3_action``
     - ``libero_spatial_flux3_action_eval_hf``
   * - MolmoAct2
     - ``molmoact2``
     - ``libero_spatial_molmoact2_eval``、``libero_object_molmoact2_eval``、``libero_goal_molmoact2_eval``、``libero_10_molmoact2_eval``
   * - LingbotVLA 1.0
     - ``lingbotvla``
     - ``robotwin_click_bell_lingbotvla_eval``、``robotwin_place_shoe_lingbotvla_eval``
   * - LingbotVLA 2.0
     - ``lingbotvlav2``
     - ``robotwin_click_bell_lingbotvlav2_eval``、``robotwin_click_bell_lingbotvlav2_sft_eval``
   * - π₀-FAST（LeRobot）
     - ``pi0_fast``
     - ``libero_10_pi0_fast_eval``
   * - OpenWAM
     - ``openwam``
     - ``libero_spatial_openwam_eval``、``libero_object_openwam_eval``、``libero_goal_openwam_eval``、``libero_10_openwam_eval``

FLUX 3 Action 使用要求
----------------------

FLUX 3 Action 评测支持 NVIDIA GPU 和 Hugging Face 推理后端。安装器默认选择 Python 3.12，并将 ``black-forest-labs/flux-action`` 固定到提交 ``9dfd562a51a7d6f47be732bbbdd33260ae3fe786``：

.. code-block:: bash

   rlinf install embodied --model flux3_action --env libero

将 ``evaluations/libero/libero_spatial_flux3_action_eval_hf.yaml`` 中的 ``rollout.model.model_path`` 设为原生、未量化的 ``JointSingleSeq`` 策略目录或 Hugging Face 仓库 ID。checkpoint 必须已经与 LIBERO 末端执行器动作语义以及配置中的旋转、夹爪格式匹配。如果现有 checkpoint 使用 DROID 或 SO-101 关节动作，先按照 :doc:`../../extending/new_model_sft` 在目标 embodiment 数据上微调，不能靠截断动作通道凑齐维度。

模型权重和数据集不随 RLinf 分发。上游代码、权重和数据集分别适用各自的许可证，下载或使用前需要逐一确认。

推理后端
--------

评测支持通过 ``rollout.rollout_backend`` 切换四种推理后端：

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 后端
     - 说明
   * - ``huggingface``
     - 默认进程内 PyTorch 推理，适用于大多数具身评测配置。
   * - ``sglang``
     - 独立 SGLang 具身服务组，适用于 Cosmos3（:doc:`../guides/cosmos3_sglang`）与 DreamZero（:doc:`../guides/dreamzero_sglang`）等世界动作模型。
   * - ``apxinf``
     - 进程内 Rust/CUDA 低延迟推理后端，支持 OpenPI π₀.₅ 在 LIBERO 上评测（``libero_10_apxinf_pi05_eval``，见 :doc:`../../guides/apxinf`）。
   * - ``phyai``
     - 面向 OpenPI π₀.₅ 的 PhyAI 加速 rollout 后端（安装时传入 ``--engine phyai``，见 :doc:`../../guides/rollout-engines/phyai`）。

模型路径设置
------------

在 YAML 或命令行中将 ``rollout.model.model_path`` 设为本地模型目录或 Hugging Face ``owner/repo``\ （首次运行自动下载到 Hugging Face 缓存）。加载 RL 或 SFT 训练产出的 ``.pt`` 权重时，额外设置 ``runner.ckpt_path``。

Standalone 评测脚本
-------------------

部分模型在 ``toolkits/standalone_eval_scripts/`` 下提供遵循特定协议的独立脚本。这些脚本不走 RLinf 并行环境 worker，优先使用 ``rlinf eval``。
