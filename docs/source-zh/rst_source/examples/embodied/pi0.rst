OpenPI 强化学习
===============

.. |huggingface| image:: /_static/svg/hf-logo.svg
   :width: 16px
   :height: 16px
   :class: inline-icon

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 35%

   OpenPI π₀ / π₀.₅ 基于流匹配的 VLA 模型。

使用 RLinf 在多种仿真器上对 **π₀** 与 **π₀.₅** 这两类基于流匹配的 VLA 模型做强化学习微调（PPO / GRPO）。方法细节见论文 `πRL: Online RL Fine-Tuning for Flow-Based Vision-Language-Action Models <https://arxiv.org/abs/2510.25889>`__。

需要微调预训练基座权重得到 SFT checkpoint 时，参阅 :doc:`OpenPI 监督微调 <sft_openpi>`。

概览
----------------------------------------

在 LIBERO、ManiSkill、MetaWorld、CALVIN 上用 PPO 或 GRPO 对 π₀ / π₀.₅ 做 RL 微调。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 环境
      :text-align: center

      LIBERO · ManiSkill · MetaWorld · CALVIN

   .. grid-item-card:: 算法
      :text-align: center

      PPO · GRPO

   .. grid-item-card:: 任务
      :text-align: center

      Spatial · Object · Goal · Long

   .. grid-item-card:: 硬件
      :text-align: center

      NVIDIA CUDA · :ref:`AMD ROCm · 华为昇腾 CANN · 摩尔线程 MUSA · 昆仑芯 XPU <pi0-hardware>`\ （π₀ / π₀.₅，LIBERO · ManiSkill）

| **你将完成：** 安装 → 下载 SFT checkpoint → 选择配置 → 启动 ``rlinf train`` → 观察 ``env/success_once``。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · 一个 π₀ / π₀.₅ SFT checkpoint（见下文）。

任务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

根据环境、任务族以及配置或权重工件选择对应的模型页面。

.. list-table::
   :header-rows: 1
   :widths: 22 24 30 24

   * - 环境
     - 任务 / 套件
     - 配置 / 权重
     - 重点
   * - LIBERO
     - Spatial · Object · Goal · Long
     - ``libero_spatial_ppo_openpi_pi05`` / ``libero_10_grpo_openpi_pi05``
     - 在 LIBERO 操作套件上微调 π0 / π0.5。
   * - ManiSkill3
     - PickCube 及相关任务
     - ``maniskill_ppo_openpi_pi05``
     - 在 ManiSkill3 机器人控制任务上微调 π0.5。
   * - MetaWorld
     - MT50
     - ``metaworld_50_ppo_openpi_pi05``
     - 评测跨 MetaWorld 操作任务的泛化能力。
   * - CALVIN
     - ABC-D
     - ``calvin_abc_d_ppo_openpi_pi05``
     - 训练长程语言条件操作任务。

观测与动作
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38

   * - 字段
     - 说明
   * - Observation
     - 来自 LIBERO、ManiSkill3、MetaWorld 或 CALVIN 的主视角 / 腕部 RGB 与机器人状态。
   * - Action
     - 7 维连续控制，包括末端位置、旋转和夹爪状态。
   * - Reward
     - PPO / GRPO 使用的环境成功信号或 shaped reward。
   * - Prompt
     - 环境提供的自然语言任务描述，由 VLA processor 消费。

π₀ / π₀.₅ 使用 PPO（actor-critic；GAE、ratio clipping、value clipping、entropy regularization）或 GRPO（基于 *G* 个采样动作的 group-relative advantages）训练。

.. _pi0-hardware:

安装与运行
----------

.. include:: _setup_common.rst

NVIDIA CUDA 支持上方列出的全部四个环境（在下方选择 **π₀** 或 **π₀.₅** 标签页）。AMD ROCm、华为昇腾 CANN、摩尔线程 MUSA 和昆仑芯 XPU 通过共用平台安装器与 scheduler 设备 API 支持 OpenPI π₀ / π₀.₅ 在 LIBERO 和 ManiSkill 上运行；非 CUDA 后端上的 ManiSkill 使用 CPU simulation，MUSA 还需要厂商模拟器包。

.. tab-set::

   .. tab-item:: π₀
      :sync: pi0

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      下载 LIBERO Spatial、Object、Goal 的 SFT checkpoint（也可以从 `ModelScope <https://www.modelscope.cn/models/RLinf/RLinf-Pi0-SFT-Spatial-Object-Goal>`__ 下载），或从下表选择其他环境的预训练权重：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT --local-dir ./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT

      .. list-table:: **π₀ 模型列表**
         :header-rows: 1
         :widths: 15 25 15 12 12

         * - 环境
           - 任务说明
           - SFT Model
           - Flow-SDE
           - Flow-Noise

         * - LIBERO
           - Spatial, Object, Goal
           - |huggingface| `SFT Model <https://huggingface.co/RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT>`__
           - -
           - -

         * - LIBERO
           - Long
           - |huggingface| `SFT Model <https://huggingface.co/RLinf/RLinf-Pi0-LIBERO-Long-SFT>`__
           - -
           - -

         * - ManiSkill3
           - 多任务
           - |huggingface| `38.4% <https://huggingface.co/RLinf/RLinf-Pi0-ManiSkill-25Main-SFT>`__
           - |huggingface| `78.8% <https://huggingface.co/RLinf/RLinf-Pi0-ManiSkill-25Main-RL-FlowSDE>`__
           - |huggingface| `77.8% <https://huggingface.co/RLinf/RLinf-Pi0-ManiSkill-25Main-RL-FlowNoise>`__

         * - MetaWorld
           - MT50
           - |huggingface| `50.8% <https://huggingface.co/RLinf/RLinf-Pi0-MetaWorld-SFT>`__
           - |huggingface| `78.1% <https://huggingface.co/RLinf/RLinf-Pi0-MetaWorld-RL-FlowSDE>`__
           - |huggingface| `85.8% <https://huggingface.co/RLinf/RLinf-Pi0-MetaWorld-RL-FlowNoise>`__

         * - CALVIN
           - ABC-D
           - |huggingface| `57.5% <https://huggingface.co/RLinf/RLinf-Pi0-CALVIN-ABC-D-SFT>`__
           - |huggingface| `61.7% <https://huggingface.co/RLinf/RLinf-Pi0-CALVIN-ABC-D-RL-FlowSDE>`__
           - |huggingface| `59.9% <https://huggingface.co/RLinf/RLinf-Pi0-CALVIN-ABC-D-RL-FlowNoise>`__

      .. include:: _model_path.rst

      **3. 启动训练**

      ``examples/embodiment/config/`` 下自带以下 π₀ LIBERO 配置（自定义 GPU 分配参阅 :doc:`Placement <../../concepts/placement>`）：

      .. list-table::
         :header-rows: 1
         :widths: 30 70

         * - 配方
           - 配置文件
         * - π₀ + PPO（Spatial / 快速上手）
           - ``libero_spatial_ppo_openpi.yaml`` · ``libero_spatial_ppo_openpi_quickstart.yaml``
         * - π₀ + PPO / GRPO（LIBERO-10）
           - ``libero_10_ppo_openpi.yaml`` · ``libero_10_grpo_openpi.yaml``

      启动 LIBERO Spatial PPO 训练：

      .. code-block:: bash

         rlinf train libero_spatial_ppo_openpi

      显存较小时改传 ``libero_spatial_ppo_openpi_quickstart``。独立评测见 :doc:`评测 <../../evaluations/index>`。

   .. tab-item:: π₀.₅
      :sync: pi05

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      下载 LIBERO SFT checkpoint（覆盖 Spatial、Object、Goal、Long），或从下表选择其他环境的预训练权重：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. list-table:: **π₀.₅ 模型列表**
         :header-rows: 1
         :widths: 15 25 15 12 12

         * - 环境
           - 任务说明
           - SFT Model
           - Flow-SDE
           - Flow-Noise

         * - LIBERO
           - Spatial, Object, Goal, Long
           - |huggingface| `SFT Model <https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-SFT>`__
           - -
           - -

         * - ManiSkill3
           - 多任务
           - |huggingface| `40.1% <https://huggingface.co/RLinf/RLinf-Pi05-ManiSkill-25Main-SFT>`__
           - |huggingface| `90.9% <https://huggingface.co/RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowSDE>`__
           - |huggingface| `89.7% <https://huggingface.co/RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowNoise>`__

         * - MetaWorld
           - MT50
           - |huggingface| `43.8% <https://huggingface.co/RLinf/RLinf-Pi05-MetaWorld-SFT>`__
           - |huggingface| `70.7% <https://huggingface.co/RLinf/RLinf-Pi05-MetaWorld-RL-FlowSDE>`__
           - |huggingface| `66.1% <https://huggingface.co/RLinf/RLinf-Pi05-MetaWorld-RL-FlowNoise>`__

         * - CALVIN
           - ABC-D
           - |huggingface| `61.3% <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT>`__
           - |huggingface| `87.0% <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE>`__
           - |huggingface| `84.5% <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowNoise>`__

      .. include:: _model_path.rst

      **3. 启动训练**

      ``examples/embodiment/config/`` 下自带以下 π₀.₅ LIBERO 配置（自定义 GPU 分配参阅 :doc:`Placement <../../concepts/placement>`）：

      .. list-table::
         :header-rows: 1
         :widths: 30 70

         * - 配方
           - 配置文件
         * - π₀.₅ + PPO（Spatial）
           - ``libero_spatial_ppo_openpi_pi05.yaml``
         * - π₀.₅ + PPO / GRPO（LIBERO-10）
           - ``libero_10_ppo_openpi_pi05.yaml`` · ``libero_10_grpo_openpi_pi05.yaml``

      启动 LIBERO-10 PPO 训练：

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      独立评测见 :doc:`评测 <../../evaluations/index>`\ （π₀.₅ 还支持通过 :doc:`RTC <../../guides/rtc>` 重叠推理与动作执行以隐藏延迟）。

   .. tab-item:: AMD ROCm
      :sync: rocm

      ROCm 使用 PyTorch 的 CUDA 兼容 API，因此 OpenPI 可直接使用共用的 AMD accelerator 与安装路径。

      **1. 安装环境（LIBERO）**

      .. include:: _amd_libero.rst

      在上述 ROCm 7.2 容器或装有 ROCm 6.x、7.x 的宿主机上，运行以下命令，安装脚本会自动检测 ROCm 版本：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform amd embodied --model openpi --env libero && source .venv/bin/activate

      使用 ROCm 10.0 时，在宿主机上装好兼容的 AMD GPU 驱动。安装脚本从 AMD 的 wheel 索引安装 PyTorch 和 ROCm 运行时，并跳过 flash-attn。将 ``PYTORCH_ROCM_ARCH`` 设为显卡对应的架构：

      .. code-block:: bash

         pip install rlinf-cli
         PYTORCH_ROCM_ARCH=gfx1201 rlinf install --platform amd --rocm 10.0 embodied --model openpi --env libero
         source .venv/bin/activate

      π₀.₅ 的 LIBERO 训练已分别在单张 Radeon PRO W7900（gfx1100）、两张 Radeon AI PRO R9700（gfx1201）和两张 Instinct MI300X（gfx942）上验证。为多种架构安装软件包时，用引号括起列表，例如 ``'gfx942;gfx950'``\ 。ROCm 10.0 下的混合架构训练尚未验证。

      **2. 下载模型**

      下载 π₀.₅ LIBERO SFT checkpoint（或从 **π₀** / **π₀.₅** 标签页的模型列表选择其他权重）：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. include:: _model_path.rst

      **3. 启动 LIBERO 训练**

      在 ``examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`` 中设置模型路径，并在已激活环境中启用软件渲染（受支持的 Radeon GPU 可改用 ``egl``）：

      .. include:: _libero_osmesa.rst

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      **在 AMD ROCm 上运行 ManiSkill**

      安装 OpenPI 的 ManiSkill + LIBERO 组合环境：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform amd embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      使用 ROCm 10.0 时，和上文的 LIBERO 安装一样设置 ``PYTORCH_ROCM_ARCH``\ ：

      .. code-block:: bash

         pip install rlinf-cli
         PYTORCH_ROCM_ARCH=gfx1100 rlinf install --platform amd --rocm 10.0 embodied --model openpi --env maniskill_libero
         source .venv/bin/activate

      ROCm 10.0 的安装已在单张 Radeon PRO W7900（gfx1100）上验证：使用 CPU 仿真和 Vulkan 渲染，完成一次 π₀.₅ PPO 更新。

      在仓库根目录按 :doc:`ManiSkill <maniskill>` 页面的说明下载场景资产。

      配置 CPU simulation：

      .. include:: _maniskill_non_cuda.rst

      π₀.₅ 需要下载 ``RLinf/RLinf-Pi05-ManiSkill-25Main-SFT``，并在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml`` 中设置模型路径（π₀ 改用 ``maniskill_ppo_openpi.yaml``）。按可用设备调整 placement 与 batch size 后启动训练：

      .. code-block:: bash

         rlinf train maniskill_ppo_openpi_pi05

   .. tab-item:: 华为昇腾 CANN
      :sync: ascend

      使用昇腾 LIBERO 容器，或在已安装 CANN 和 NPU 驱动的宿主机上运行。

      **1. 安装环境（LIBERO）**

      .. include:: _ascend_libero.rst

      已发布的 LIBERO 镜像不包含 OpenPI 环境。可以在容器内创建，也可以直接在昇腾宿主机上运行相同命令（会安装匹配的 ``torch-npu`` 并跳过 CUDA flash-attention）：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform ascend embodied --model openpi --env libero && source .venv/bin/activate

      .. include:: _ascend_torch.rst

      **2. 下载模型**

      下载 π₀.₅ LIBERO SFT checkpoint（或从 **π₀** / **π₀.₅** 标签页的模型列表选择其他权重）：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. include:: _model_path.rst

      **3. 启动 LIBERO 训练**

      在 ``examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`` 中设置模型路径，并在已激活环境中启用软件渲染：

      .. include:: _libero_osmesa.rst

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      **在华为昇腾 CANN 上运行 ManiSkill**

      安装 OpenPI 的 ManiSkill + LIBERO 组合环境：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform ascend embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      配置 CPU simulation：

      .. include:: _maniskill_non_cuda.rst

      π₀.₅ 需要下载 ``RLinf/RLinf-Pi05-ManiSkill-25Main-SFT``，并在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml`` 中设置模型路径（π₀ 改用 ``maniskill_ppo_openpi.yaml``）。按可用设备调整 placement 与 batch size 后启动训练：

      .. code-block:: bash

         rlinf train maniskill_ppo_openpi_pi05

   .. tab-item:: 摩尔线程 MUSA
      :sync: musa

      MUSA 通过启用 system site-packages 的虚拟环境复用镜像中的 Python、PyTorch 与 ``torch_musa``。安装器会保留这些厂商包，并跳过仅支持 CUDA 的依赖。

      **1. 安装环境（LIBERO）**

      .. include:: _musa_libero.rst

      进入容器后，创建 OpenPI LIBERO 环境：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform musa embodied --model openpi --env libero && source .venv/bin/activate

      若 Transformers 模型路径指定 ``attn_implementation: flash_attention_2``，但 Transformers 无法检测厂商包，请改用 ``sdpa``。

      **2. 下载模型**

      下载 π₀.₅ LIBERO SFT checkpoint（或从 **π₀** / **π₀.₅** 标签页的模型列表选择其他权重）：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. include:: _model_path.rst

      **3. 启动 LIBERO 训练**

      在 ``examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`` 中设置模型路径，并在已激活环境中启用软件渲染：

      .. include:: _libero_osmesa.rst

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      **在摩尔线程 MUSA 上运行 ManiSkill**

      使用厂商模拟器镜像及其中已有的 OpenPI 环境：

      .. include:: _musa_maniskill.rst

      .. code-block:: bash

         source switch_env openpi

      配置 CPU simulation：

      .. include:: _maniskill_non_cuda.rst

      π₀.₅ 需要下载 ``RLinf/RLinf-Pi05-ManiSkill-25Main-SFT``，并在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml`` 中设置模型路径（π₀ 改用 ``maniskill_ppo_openpi.yaml``）。按可用设备调整 placement 与 batch size 后启动训练：

      .. code-block:: bash

         rlinf train maniskill_ppo_openpi_pi05

   .. tab-item:: 昆仑芯 XPU
      :sync: kunlun

      **1. 安装环境**

      .. include:: _kunlun_libero.rst
         :end-before: .. model-image

      进入容器后，创建并激活 OpenPI 环境：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform kunlun embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      .. include:: _kunlun_libero.rst
         :start-after: .. model-image

      模型镜像已预装 OpenPI 环境。进入容器后，激活该环境并安装 RLinf CLI。

      .. code-block:: bash

         source switch_env openpi
         pip install rlinf-cli

      **2. 下载模型**

      下载 π₀.₅ LIBERO SFT checkpoint（或从 **π₀** / **π₀.₅** 标签页的模型列表中选择其他适用于 LIBERO 的权重）：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. include:: _model_path.rst

      **3. 启动 LIBERO 训练**

      选择与模型版本和训练任务匹配的 YAML 配置文件。以 π₀.₅ 在 LIBERO Spatial 上的 GRPO 训练为例，在 ``examples/embodiment/config/libero_spatial_grpo_openpi_pi05.yaml`` 中设置模型路径，并按需调整训练参数。

      .. include:: _libero_osmesa.rst
         :end-before: .. end-osmesa-env

      启动训练：

      .. code-block:: bash

         rlinf train libero_spatial_grpo_openpi_pi05

      **在昆仑芯 XPU 上运行 ManiSkill**

      ManiSkill 和 LIBERO 共用第 1 步配置的 OpenPI 环境。运行以下命令前，确认环境已激活。

      下载 π₀.₅ ManiSkill SFT checkpoint。

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-ManiSkill-25Main-SFT --local-dir ./RLinf-Pi05-ManiSkill-25Main-SFT

      在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml`` 中，将 ``actor.model.model_path`` 设为下载的 checkpoint 目录。

      .. include:: _kunlun_maniskill.rst

      启动 PPO 训练。

      .. code-block:: bash

         rlinf train maniskill_ppo_openpi_pi05


.. dropdown:: 进阶配置（可选）

   **OpenPI 模型与流式 RL 参数**

   - **执行块长度与网络 horizon**：``num_action_chunks`` / ``openpi.action_chunk`` 控制环境实际执行的步数；网络 ``action_horizon`` 默认取自 ``openpi.config_name`` 对应的官方 ``TrainConfig``\ （``pi0_libero`` 为 ``50``，``pi05_libero`` 为 ``10``）。checkpoint 的 horizon 与该配置不同时，再覆写 ``openpi.action_horizon``。
   - **π₀.₅ 开关与 critic 位置**：用 ``openpi.config_name``\ （如 ``pi05_libero``）和 ``actor.model.pi05: True`` 启用 π₀.₅。π₀.₅ PPO 应设 ``openpi.value_after_vlm: True``，将 critic 接在 VLM 输出之后。
   - **加噪方式与去噪步数**：用 ``num_steps`` 调整流匹配步数；``openpi.noise_method`` 支持 `flow_sde <https://arxiv.org/abs/2505.05470>`__\ （``noise_level: 0.5``、``joint_logprob: False``、``algorithm.entropy_bonus: 0.0``，示例见 ``libero_spatial_ppo_openpi.yaml``）和 `flow_noise <https://arxiv.org/abs/2505.22094>`__\ （``noise_logvar_range: [0.08, 0.16]``、``joint_logprob: True``、``algorithm.entropy_bonus: 0.005``，示例见 ``maniskill_ppo_openpi.yaml``）。
   - **内核编译**：``actor.model.openpi.torch_compile`` 为 ``True`` 且 Python 环境包含 ``triton`` 模块时，OpenPI 会用 ``torch.compile`` 编译激活函数、旋转位置编码和门控残差更新等计算（π₀.₅ 模板默认开启；未安装 Triton 的后端保持 eager 执行）。若已安装 Triton 但 Inductor 无法运行（例如使用 Isaac Sim），在实验 YAML 中将其设为 ``False``：

     .. code-block:: yaml

        actor:
          model:
            openpi:
              torch_compile: False

   **梯度检查点与 FSDP 分片**

   - RL 配方保持 ``gradient_checkpointing: False``；SFT、CFG 与在线 DAgger 支持开启梯度检查点并配合 ``gradient_checkpointing_use_reentrant: False``\ （见 :doc:`sft_openpi`）。
   - RLinf 原生 PyTorch ``Pi0`` 主干暂不支持 PEFT LoRA；如需冻结 VLM，请设置 ``actor.model.openpi.train_expert_only: True``。
   - OpenPI 支持 FSDP1 的 ``no_shard``、``shard_grad_op`` 和 ``full_shard``。设置 ``actor.fsdp_config.sharding_strategy: full_shard`` 与 ``actor.fsdp_config.use_orig_params: true`` 可在 actor 各 rank 间分片训练状态，同时保留配方原有的混合精度配置。

   **最小测试配置与 OOM 排查**

   ``libero_spatial_ppo_openpi_quickstart.yaml`` 下调了 ``env.train.rollout_epoch``\ （8 → 2）、``env.train.total_num_envs``\ （64 → 32）、``actor.micro_batch_size``\ （128 → 64）、``actor.global_batch_size``\ （2048 → 256）和 ``actor.optim.lr``\ （5e-6 → 1e-6），并开启 actor 与 rollout 的 offload。在 4 张 H100 上，同等墙钟时间内的收敛效果与标准配置接近：

   .. image:: https://github.com/user-attachments/assets/80d098f6-5286-4ff4-89be-547f43a4dc86
      :alt: 最小测试案例对比
      :width: 95%
      :align: center

   如果仍出现 OOM：

   - **rollout 阶段 OOM**：将渲染后端从 ``egl`` 换为 ``osmesa``，把 ``env.train.total_num_envs`` 减半（32 → 16）并将 ``env.train.rollout_epoch`` 翻倍（2 → 4），确认开启 ``actor.enable_offload: True``。
   - **actor 阶段 OOM**：调小 ``actor.micro_batch_size``\ （64 → 32），保证 ``actor.global_batch_size`` 为 ``micro_batch_size`` × GPU 数量的整数倍，并开启 ``rollout.enable_offload: True``。

   **独立子任务评测脚本**

   需要输出与官方 ``openpi`` 一致的子任务成功率，或评测 MetaWorld（暂不支持 ``env.eval.auto_reset=True``）时，可使用 `toolkits/standalone_eval_scripts/openpi/README.md <https://github.com/RLinf/RLinf/blob/main/toolkits/standalone_eval_scripts/openpi/README.md>`__ 中的独立脚本。

.. _openpi-batch-invariant:

.. dropdown:: 用 Batch-Invariant 算子对齐 rollout 与 actor 的 log-prob（可选）

   rollout 与 actor replay 的 batch size 或注意力路径不一致时，同一动作算出的 log-prob 可能存在偏差。开启 ``batch_invariant_ops`` 后，OpenPI 的图像 patch 投影、线性投影、FFN、RMSNorm 方差归约与注意力算子会在不同 batch size 下保持一致的前向计算路径，同时 SigLIP 注意力直接走显式 memory-efficient SDPA，自动绕开 ``nn.MultiheadAttention`` 推理专用 fast path。

   前置条件：

   - NVIDIA Ampere（SM80+）及以上 GPU。
   - PyTorch 2.6 及以上版本与 Triton。

   **开启 batch-invariant 算子**

   在 OpenPI 训练 YAML 中开启 ``actor.model.openpi.batch_invariant_ops: True``\ （或通过 Hydra 命令行传入 ``actor.model.openpi.batch_invariant_ops=true``）：

   .. code-block:: yaml

      actor:
        model:
          openpi:
            batch_invariant_ops: True

   Hugging Face rollout 默认继承 actor 的设置，也可在 ``rollout.model.openpi`` 下单独覆盖（基础配置不含 ``rollout.model.openpi``，命令行覆盖时键名前需加 ``+``，如 ``+rollout.model.openpi.batch_invariant_ops=false``）。省略该项或设为 ``False`` 时使用标准 PyTorch 算子。

   **覆盖范围与边界**

   - **使用 batch-invariant 算子的层**：SigLIP 图像 patch 投影、编码器投影与 MLP，PaliGemma 与 action expert 的注意力投影、FFN、RMSNorm 方差归约与 adaRMS 调制层，以及动作/状态/时间 MLP、value head 与 ``flow_noise`` 噪声头均运行在固定累加顺序的 Triton 算子上（FP32 线性层采用 TF32x3 计算、FP32 累加）；SigLIP 与 Gemma 注意力使用 PyTorch 的 memory-efficient SDPA 后端，Gemma RoPE 保持 eager 执行，GELU-GLU 与 gated residual 使用独立的动态形状编译路径。
   - **保留标准 PyTorch 算子与互斥项**：短记忆时序注意力（``short_memory: True``）、PEFT LoRA adapter（``is_lora: True``）、RLT token transformer（``use_rlt: True``）与 DSRL SAC head（``task: dsrl``）仍使用标准 PyTorch 算子。``batch_invariant_ops: True`` 不可与 ``pytorch_numerics: True`` 同时启用。

   **验证数值一致与性能开销**

   - 验证前确保 rollout 与 actor 的权重、注意力实现和前向精度一致（使用 FP32 master weights 搭配 BF16 FSDP 时，参见 :ref:`对齐 rollout 与 actor 的 FSDP 混合精度 <openpi-rollout-precision>`）。
   - 在 YAML 中加入 ``algorithm.recompute_logprobs: True``\ （因 ``algorithm/ppo.yaml`` 未声明该键，命令行需写作 ``+algorithm.recompute_logprobs=True``），观察首次优化器更新前的 ``train/actor/rollout_train_joint_logprob_gap_max``。
   - 需要自动卡控数值漂移时，可在 YAML 中设置 ``algorithm.max_recompute_logprob_gap``\ （命令行写作 ``+algorithm.max_recompute_logprob_gap=...``）。
   - 在常用 batch size 下检查每步耗时与峰值显存：固定 tile 的主要开销集中在小 batch rollout 延迟，actor 训练耗时与峰值显存与基线接近。

.. _openpi-rollout-precision:

.. dropdown:: 对齐 rollout 与 actor 的 FSDP 混合精度（可选）

   用 FP32 master weights 搭配 ``hybrid_engines/openpi_fsdp`` 的 BF16 混合精度训练 OpenPI，既能保证 optimizer 更新稳定，又能降低计算开销（详见 :doc:`../../extending/new_model_fsdp`）。如果不对齐，未分片的 Hugging Face rollout 模型会一直跑在全 FP32 上，forward 时容易报 BF16/FP32 dtype 不匹配，或者和 actor 出现数值漂移。开启 ``rollout.match_actor_precision: true`` 后，rollout 会在权重同步前复现 actor 各 FSDP1 wrapper 的参数、buffer 和输入 dtype（权重同步见 :doc:`../../extending/weight_syncer`）。

   前置条件：

   - 仅用于训练（不支持 ``runner.only_eval=True`` 或 ``runner.task_type=embodied_eval``）。
   - rollout 与 actor 保持相同的模型存储精度（下例为 ``fp32``）。
   - 关闭 ``actor.fsdp_config.amp_autocast.enabled``、``actor.fsdp_config.mixed_precision.cast_forward_inputs`` 与 ``actor.fsdp_config.mixed_precision.cast_root_forward_inputs``\ （``hybrid_engines/openpi_fsdp`` 默认都已设为 ``false``）。
   - 使用 bucket 权重同步时，将 ``weight_syncer.bucket.bucket_dtype`` 设为 ``null`` 或 ``fp32``。

   如果配置继承了 ``base/embodied_rl``，把 ``hybrid_engines/openpi_fsdp@actor.fsdp_config`` 紧跟在它后面。如果是直接写 ``hybrid_engines/fsdp@actor.fsdp_config`` 的独立配置（如 ``libero_10_grpo_openpi_pi05.yaml``），原地替换那一行即可，保证它排在 ``_self_`` 和所有 Hydra override 项之前：

   .. code-block:: yaml

      defaults:
        # ...
        - hybrid_engines/openpi_fsdp@actor.fsdp_config
        - _self_  # 原配置包含时保留；openpi_fsdp 须位于 _self_ 和 override 项之前

      rollout:
        match_actor_precision: true
        model:
          precision: fp32

      actor:
        model:
          precision: fp32
          openpi:
            embed_dtype: bf16
        fsdp_config:
          use_orig_params: true
          mixed_precision:
            param_dtype: bf16
            reduce_dtype: fp32
            buffer_dtype: fp32
          wrappers:
            state_projection:        # 仅 π₀ 使用
              module_names: [state_proj]
            value_head:              # 仅 PPO 使用
              module_names: [value_head]
          mixed_precision_rules:
            state_projection: fp32   # 仅 π₀ 使用
            value_head: fp32         # 仅 PPO 使用

   其中 ``actor.model.openpi.embed_dtype: bf16`` 让 backbone 激活以 BF16 计算、master weights 仍保持 FP32；``hybrid_engines/openpi_fsdp`` 已自带 ``fp32`` policy 及基础 wrapper 规则（projection、norm 和 vision embedding）。

   训练 π₀.₅ 时同时删掉 ``wrappers`` 和 ``mixed_precision_rules`` 里的 ``state_projection``；关闭 ``add_value_head``\ （如 GRPO）时同时删掉两处 ``value_head``。两项都删掉时，顺手去掉空的块，避免留空块报错。

可视化与结果
----------------------------------------

执行 ``tensorboard --logdir ./logs --port 6006`` 启动 TensorBoard，关注任务成功率指标 ``env/success_once``。传入 ``env.eval.video_cfg.save_video=True`` 可保存评估视频，完整指标与日志后端说明见 :doc:`训练指标 <../../reference/metrics>`。

LIBERO 结果
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

我们在 LIBERO 环境中使用 PPO 和 GRPO 训练了 π₀ 和 π₀.₅。通过 RL 训练所获得的结果如下：

.. list-table:: **π₀ 在 LIBERO 环境中的训练结果**
   :header-rows: 1

   * - Model
     - Spatial
     - Object
     - Goal
     - Long
     - Average
     - Δ Avg.

   * - π₀ (few-shot)
     - 65.3%
     - 64.4%
     - 49.8%
     - 51.2%
     - 57.6%
     - ---

   * - +GRPO
     - 97.8%
     - 97.8%
     - 83.2%
     - 81.4%
     - 90.0%
     - +32.4

   * - +PPO
     - **98.4%**
     - **99.4%**
     - **96.2%**
     - **90.2%**
     - **96.0%**
     - **+38.4**

.. list-table:: **π₀.₅ 在 LIBERO 环境中的训练结果**
   :header-rows: 1

   * - Model
     - Spatial
     - Object
     - Goal
     - Long
     - Average
     - Δ Avg.

   * - π₀.₅ (few-shot)
     - 84.6%
     - 95.4%
     - 84.6%
     - 43.9%
     - 77.1%
     - ---

   * - +GRPO
     - 97.4%
     - 99.8%
     - 91.2%
     - 77.6%
     - 91.5%
     - +14.4

   * - +PPO
     - **99.6%**
     - **100%**
     - **98.8%**
     - **93.0%**
     - **97.9%**
     - **+20.8**

MetaWorld 结果
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
有关 MetaWorld 结果，请查看 :doc:`MetaWorld 页面 <metaworld>`。


CALVIN 结果
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
有关 CALVIN 结果，请查看 :doc:`CALVIN 页面 <calvin>`。
