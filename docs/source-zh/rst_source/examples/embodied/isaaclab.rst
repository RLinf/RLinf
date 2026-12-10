基于 IsaacLab 的强化学习训练
========================================

.. |huggingface| image:: /_static/svg/hf-logo.svg
   :width: 16px
   :height: 16px
   :class: inline-icon

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/IsaacLab.png
   :align: center
   :width: 90%

   IsaacLab（图片来源：`IsaacLab <https://isaac-sim.github.io/IsaacLab/develop/source/overview/reinforcement-learning/rl_existing_scripts.html#rlinf>`__）。

`IsaacLab <https://isaac-sim.github.io/IsaacLab/develop/source/overview/reinforcement-learning/rl_existing_scripts.html#rlinf>`__ 是 NVIDIA 的 GPU 加速机器人学习仿真器。
你将使用 RLinf 在自定义 Franka 方块堆叠任务上，通过 PPO 微调 GR00T N1.5 或 OpenPI π₀.₅。

概览
----------------------------------------

先使用 SFT 检查点，再通过 PPO 在 IsaacLab Franka stack-cube 任务上微调 VLA。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      GR00T N1.5 · π₀.₅

   .. grid-item-card:: 算法
      :text-align: center

      PPO

   .. grid-item-card:: 任务
      :text-align: center

      Franka stack-cube

   .. grid-item-card:: 硬件
      :text-align: center

      1 节点 · 8 GPUs

| **你将完成：** 安装 → 下载 Isaac Sim + SFT 模型 → 启动 ``run_embodiment.sh`` → 观察 ``env/success_once``。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · Isaac Sim · SFT 检查点（见下文）。

任务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 任务
     - 描述
   * - ``Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-Rewarded-v0``
     - 将红色方块堆到蓝色方块上，再将绿色方块堆到红色方块上。

观测与动作
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 字段
     - 规格
   * - 观测
     - 第三人称相机和腕部相机 RGB（默认 256×256），以及机器人本体状态。
   * - 动作
     - 7 维连续动作：3D 位置（x, y, z）+ 3D 旋转（roll, pitch, yaw）+ 夹爪。
   * - 奖励
     - 稀疏 0/1 成功奖励。
   * - 提示词
     - ``Stack the red block on the blue block, then stack the green block on the red block.``

安装
----------------------------------------

.. include:: _setup_common.rst

**Docker 镜像**

.. code:: bash

   docker run -it --rm --gpus all \
      --shm-size 32g \
      --network host \
      --name rlinf \
      -v .:/workspace/RLinf \
      rlinf/rlinf:agentic-rlinf0.4-isaaclab

   # 国内用户可使用：
   # infinigence-ai-registry.cn-beijing.cr.aliyuncs.com/rlinf/rlinf:agentic-rlinf0.4-isaaclab

在镜像中切换到对应的虚拟环境：

.. code:: bash

   # GR00T N1.5
   source switch_env gr00t

   # OpenPI π₀.₅
   # source switch_env openpi

**自定义环境**

为你要运行的模型安装环境：

.. code:: bash

   # 国内用户可添加 --use-mirror。

   # GR00T N1.5
   bash requirements/install.sh embodied --model gr00t --env isaaclab
   source .venv/bin/activate

   # OpenPI π₀.₅
   # bash requirements/install.sh embodied --model openpi --env isaaclab
   # source .venv/bin/activate

下载 Isaac Sim
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

下载 Isaac Sim 5.1.0 并初始化其 shell 环境：

.. code-block:: bash

   mkdir -p isaac_sim
   cd isaac_sim
   wget https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone-5.1.0-linux-x86_64.zip
   unzip isaac-sim-standalone-5.1.0-linux-x86_64.zip
   rm isaac-sim-standalone-5.1.0-linux-x86_64.zip
   source ./setup_conda_env.sh

.. warning::

   每次在新终端中启动 IsaacLab 前，都需要运行 ``source ./setup_conda_env.sh``。

下载模型
----------------------------------------

下载你要微调的模型检查点。

**GR00T N1.5**

.. code-block:: bash

   cd /path/to/save/model

   git lfs install
   git clone https://huggingface.co/RLinf/RLinf-Gr00t-SFT-Stack-cube

   # 或使用 huggingface-hub：
   # export HF_ENDPOINT=https://hf-mirror.com
   pip install huggingface-hub
   hf download RLinf/RLinf-Gr00t-SFT-Stack-cube --local-dir RLinf-Gr00t-SFT-Stack-cube

**OpenPI π₀.₅**

.. code-block:: bash

   cd /path/to/save/model

   git lfs install
   git clone https://huggingface.co/YifWRobotics/RLinf-pi05-SFT-Stack-cube

   # 或使用 huggingface-hub：
   # export HF_ENDPOINT=https://hf-mirror.com
   pip install huggingface-hub
   hf download YifWRobotics/RLinf-pi05-SFT-Stack-cube --local-dir RLinf-pi05-SFT-Stack-cube

.. include:: _model_path.rst

这些 SFT 检查点来自 IsaacLab stack-cube 任务的人类演示数据。
数据集已发布在 |huggingface|
`IsaacLab-Stack-Cube-Data <https://huggingface.co/datasets/RLinf/IsaacLab-Stack-Cube-Data>`__。

运行
----------------------------------------

选择一个配置并启动训练：

.. list-table::
   :header-rows: 1
   :widths: 26 46 28

   * - 模型
     - 配置
     - 命令后缀
   * - GR00T N1.5
     - ``examples/embodiment/config/isaaclab_franka_stack_cube_ppo_gr00t.yaml``
     - ``isaaclab_franka_stack_cube_ppo_gr00t``
   * - OpenPI π₀.₅
     - ``examples/embodiment/config/isaaclab_franka_stack_cube_ppo_openpi_pi05.yaml``
     - ``isaaclab_franka_stack_cube_ppo_openpi_pi05``

.. code:: bash

   # GR00T N1.5
   bash examples/embodiment/run_embodiment.sh isaaclab_franka_stack_cube_ppo_gr00t

   # OpenPI π₀.₅
   bash examples/embodiment/run_embodiment.sh isaaclab_franka_stack_cube_ppo_openpi_pi05

这条命令会：

1. 使用选定的 Hydra 配置启动 embodied 训练入口。
2. 为 actor、rollout 和 IsaacLab env 组件创建 Ray worker。
3. 运行 PPO rollout，计算稀疏任务奖励，并更新 VLA 策略。

独立评测请使用统一的 :doc:`Evaluation CLI <../../evaluations/reference/cli>`，
通过配置回退机制复用相同后缀：``isaaclab_franka_stack_cube_ppo_gr00t`` 和
``isaaclab_franka_stack_cube_ppo_openpi_pi05``。

.. note::

   GR00T 默认配置会分离 env、rollout 和 actor placement。OpenPI 默认配置使用
   ``actor,env,rollout: all`` 共置。请根据 GPU 显存预算调整
   ``cluster.component_placement``、``rollout.pipeline_stage_num`` 和
   ``actor.enable_offload``。

.. note::

   如需添加自定义 IsaacLab 任务，请在 ``rlinf/envs/sim/isaaclab/tasks/`` 下实现任务，
   在 ``rlinf/envs/sim/isaaclab/__init__.py`` 中注册任务，然后在
   ``examples/embodiment/config/env/isaaclab_stack_cube.yaml`` 等环境配置中，将
   ``init_params.id`` 指向新的 task id。

可视化与结果
----------------------------------------

在 RLinf 仓库根目录启动 TensorBoard：

.. code:: bash

   tensorboard --logdir ../results --port 6006

关键指标是 ``env/success_once``。完整指标说明见
:doc:`训练指标 <../../reference/metrics>`。

如需保存 rollout 视频，请在环境配置中启用 video：

.. code:: yaml

   video_cfg:
     save_video: True
     info_on_video: True
     video_base_dir: ${runner.logger.log_path}/video/train

如需启用 W&B 或 SwanLab，请添加 logger backend：

.. code:: yaml

   runner:
     logger:
       logger_backends: ["tensorboard", "wandb"]  # or swanlab

.. list-table::
   :header-rows: 1
   :widths: 70 30

   * - 模型阶段
     - 成功率
   * - GR00T N1.5 基础模型（无 SFT）
     - 0.000
   * - GR00T N1.5 SFT 模型
     - 0.654
   * - GR00T N1.5 RL 微调模型（SFT + RL）
     - 0.897
   * - OpenPI π₀.₅ SFT 模型
     - 0.859
   * - OpenPI π₀.₅ RL 微调模型（SFT + RL）
     - 0.953


用 SAPG 训练 MLP
----------------

这个示例用 SAPG 训练以状态向量为输入的 MLP，让 Allegro Hand 调整方块朝向。模型从随机权重开始学习。同步训练包含六个探索块，评估使用最后一个块；仿真运行在 NVIDIA GPU 上。算法背景见 `SAPG 论文 <https://arxiv.org/abs/2407.20230>`__。

先安装仿真依赖，再准备 Isaac Sim 5.1.0。将 `<isaac_sim>` 换成实际安装目录。

.. code:: bash

   bash requirements/install.sh embodied --env isaaclab
   source .venv/bin/activate
   export ISAAC_PATH=<isaac_sim>
   source "$ISAAC_PATH/setup_conda_env.sh"
   export EMBODIED_PATH=$PWD/examples/embodiment

在仓库根目录启动单卡训练：

.. code:: bash

   python examples/embodiment/train_embodied_agent.py \
      --config-dir "$EMBODIED_PATH/config" \
      --config-name isaaclab_allegro_sapg_mlp

默认配置使用 384 个环境，每轮采样八步。观测包含 124 个状态值，动作包含 16 个关节控制量。通过 ``cluster.component_placement`` 选择 GPU。环境数量需满足探索块和 rollout 分片的整除要求。

以下双卡测试覆盖回合结束后的重置、继续采样和评估：

.. code:: bash

   export REPO_PATH=$PWD
   bash tests/e2e_tests/embodied/run.sh isaaclab_sapg_mlp

测试运行三轮，使用 48 个训练环境和 12 个评估环境，回合长度限制为 16 步。短测试用于检查训练流程；学习效果实验应使用前面的训练配置。

通过 ``env/success_once`` 和 ``eval/success_once`` 查看回合内是否达到目标朝向。成功统计依据任务的实际目标判定，稠密奖励为正不代表成功。日志中的回合回报保留原始尺度，训练奖励通过 ``env.train.reward_coef`` 缩放。

若远端 USD 资产检查超时，可以使用本地资产镜像。镜像根目录下须有 ``Isaac/`` 子目录，包含 Allegro Hand、DexCube、Grid 资产及其依赖。在训练命令后添加以下参数：

.. code:: bash

   env.train.init_params.asset_root=<asset_root> \
   env.eval.init_params.asset_root=<asset_root>

示例将 ``ppo_compat`` 设为 true，使用参考 PPO 的共享 ELU actor-critic、观测与价值归一化，以及按 KL 调节学习率。它仍使用 IsaacLab，环境数量更少，奖励缩放也与论文配置不同。当前训练曲线仍低于 PPO 基线，因此还不能说明它复现了论文的收敛表现。

致谢
----------------------------------------

感谢 `许明辉 <https://github.com/smallcracker>`__ 和
`杨楠 <https://github.com/AquaSage18>`__ 对 GR00T N1.5 示例的贡献与支持，也感谢
`Yifan Wu <https://github.com/YifWRobotics>`__ 对 OpenPI π₀.₅ 示例的贡献与支持。
