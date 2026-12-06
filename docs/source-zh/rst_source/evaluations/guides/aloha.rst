ALOHA（gym-aloha）评测
======================

概览
----

通过 RLinf 的 Hugging Face rollout 后端，在 `gym-aloha <https://github.com/huggingface/gym-aloha>`_ 双臂仿真任务（``AlohaTransferCube-v0`` 与 ``AlohaInsertion-v0``）上评测 LeRobot 的 Action Chunking Transformer（ACT）策略。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 评测基准
      :text-align: center

      ``gym-aloha``\ （Transfer Cube 与 Insertion）

   .. grid-item-card:: 支持模型
      :text-align: center

      LeRobot ACT（``lerobot_act``）

   .. grid-item-card:: 配置目录
      :text-align: center

      ``evaluations/aloha/``

   .. grid-item-card:: 支持模式
      :text-align: center

      仅评测（Hugging Face 后端）

.. note::

   **适用范围：** ``lerobot_act`` 当前仅支持评测模式（``mode="eval"``），在训练模式下调用会抛出 ``NotImplementedError``。

安装与运行
----------

在同一虚拟环境中安装 ``gym-aloha`` 与固定版本的 LeRobot。默认配置首次运行时会自动从 Hugging Face Hub 拉取预训练权重（``lerobot/act_aloha_sim_transfer_cube_human`` 与 ``lerobot/act_aloha_sim_insertion_human``）。

中国大陆用户请在 ``install.sh`` 末尾追加 ``--use-mirror``，并在运行评测前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。

.. tab-set::

   .. tab-item:: Transfer Cube

      **1. 安装**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model lerobot_act --env aloha && source .venv/bin/activate

      **2. 启动评测（默认 50 条轨迹）**

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_transfer_cube_lerobot_act_eval

      如需对齐 LeRobot 模型卡片上的 500 条轨迹评测规模，覆盖 ``env.eval.rollout_epoch``：

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_transfer_cube_lerobot_act_eval \
           env.eval.rollout_epoch=50

   .. tab-item:: Insertion

      **1. 安装**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model lerobot_act --env aloha && source .venv/bin/activate

      **2. 启动评测（默认 50 条轨迹）**

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_insertion_lerobot_act_eval

      运行 500 条轨迹评测：

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_insertion_lerobot_act_eval \
           env.eval.rollout_epoch=50

如果只需要 ``gym-aloha`` 仿真环境而不安装 LeRobot ACT（用于搭配其他策略），可执行 ``bash requirements/install.sh embodied --env aloha``。

两份评测配置均默认使用单卡部署（``cluster.component_placement: {env,rollout: 0}``），搭配 ``env.eval.total_num_envs: 10`` 与 ``env.eval.rollout_epoch: 5``\ （共 50 条轨迹），在单卡与多卡机器上均可直接启动。如需扩展到多张卡（例如 ``cluster.component_placement.env,rollout=0-3``），请将 ``env.eval.total_num_envs`` 调整为 env worker 数量的整数倍。

.. dropdown:: 环境与策略细节

   - **支持任务：** ``AlohaTransferCube-v0``\ （环境预设 ``env/aloha_transfer_cube.yaml``）与 ``AlohaInsertion-v0``\ （环境预设 ``env/aloha_insertion.yaml``）。
   - **观测格式：** 以 ``obs_type="pixels_agent_pos"`` 封装 ``gym-aloha``。``main_images`` 为 ``top`` 相机 RGB 图像（``uint8``，形状 ``[N, 480, 640, 3]``），``states`` 为 14 维双臂关节位置。
   - **动作格式：** 14 维目标关节位置。``LeRobotACTPolicy`` 走 ACT 推理路径（零隐变量 + checkpoint 内置归一化），每次推理执行预测动作块的前 ``rollout.model.num_action_chunks`` 步（默认 ``100``）。不支持开启 ``temporal_ensemble_coeff`` 的权重。
   - **奖励与终止：** ``reward_type: success``\ （默认）在任务成功（原始 ``gym-aloha`` 奖励 ``>= 4``）时返回 ``reward_coef``；``reward_type: staged`` 将原始分段奖励缩放为 ``reward_coef / 4``。达成成功即终止当前回合。
   - **随机种子：** 每个回合独立按种子重置。评测模式（``is_eval: true``）或开启 ``use_ordered_reset_state_ids: true`` 时，从 ``env.eval.seed``\ （默认 ``1000``，对齐 LeRobot 评测设置）起按连续种子互不重叠地分配给各个 env worker 进程。当 ``group_size > 1`` 时，同组环境在每个回合序号上共享相同种子，即使部分环境提前触发 auto-reset 也不会覆盖组内其他成员尚未消费的种子。

.. dropdown:: 关键配置

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - 字段
        - 说明
      * - ``env.eval.task_name``
        - ``gym-aloha`` 任务 ID（``AlohaTransferCube-v0`` 或 ``AlohaInsertion-v0``）。
      * - ``env.eval.total_num_envs``
        - 并行环境数量（默认 ``10``），须能被 env worker 数量整除。
      * - ``env.eval.rollout_epoch``
        - 评测轮数（默认 ``5``，对应 50 条轨迹；设为 ``50`` 对应 500 条轨迹）。
      * - ``env.eval.max_episode_steps``
        - 单回合最大步数（默认 ``300``，与 ``gym-aloha`` 一致）。
      * - ``env.eval.seed``
        - 评测起始随机种子（默认 ``1000``，与 LeRobot 评测一致）。
      * - ``env.eval.reward_type``
        - 奖励模式：``success``\ （默认）或 ``staged``。
      * - ``rollout.model.model_path``
        - LeRobot ACT 权重的本地路径或 Hugging Face 仓库 ID。
      * - ``rollout.model.num_action_chunks``
        - 每次策略推理执行的动作步数（默认 ``100``，取值范围为 ``1`` 到权重 ``chunk_size``）。
      * - ``cluster.component_placement``
        - 默认 ``env,rollout: 0``，确保默认的 10 个环境在单卡或多卡主机上都能正常启动。

结果与常见问题
--------------

日志写入 ``logs/<timestamp>-<config>/eval_embodiment.log``。指标说明（``eval/success_once``、``eval/return``）与视频录制（``env.eval.video_cfg.save_video=true``）见 :doc:`../reference/results`。

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 现象
     - 处理
   * - 无头服务器 MuJoCo 渲染报错
     - ``run_eval.sh`` 默认使用 EGL；无 EGL 时先导出 ``MUJOCO_GL=osmesa`` 与 ``PYOPENGL_PLATFORM=osmesa`` 再运行。
   * - 多卡扩展时报 ``total_num_envs`` 校验错误
     - 确保 ``env.eval.total_num_envs`` 是 ``cluster.component_placement`` 中 env worker 数量的整数倍。
   * - 提示不支持 ``Temporal ensembling``
     - 请使用 ``temporal_ensemble_coeff: null`` 的 ACT 权重（按动作块开环执行）。
   * - 使用本地权重而非 Hugging Face Hub
     - 在命令行覆盖 ``rollout.model.model_path=/path/to/local/act_checkpoint``。
