G1 动作数据准备
===============

为 :doc:`G1 动作跟踪环境 <g1_mimic>` 和 :doc:`SuperMimic <supermimic>` 准备参考动作片段，包括 LAFAN1 离线转换、实验性 BONES-SEED 以及自定义 ``clip_*.pt`` 文件格式。

**前置条件：** :doc:`安装 </rst_source/start/installation>` · 按 :doc:`supermimic` 创建的 ``.venv-supermimic`` 虚拟环境。

安装与运行
----------

激活 ``.venv-supermimic`` 并在 RLinf 仓库根目录执行以下命令。

.. tab-set::

   .. tab-item:: 离线转换 LAFAN1

      训练机器无法访问 Hugging Face 时，可在另一台联网机器上完成下载和转换。转换机器需要 RLinf 代码以及装有 ``torch``、``numpy`` 和 ``omegaconf`` 的 Python 环境。由于转换会校验 mjlab G1 的默认关节姿态，需要先在训练机器上导出该姿态：

      **1. 在训练机器上导出默认关节姿态**

      .. code-block:: bash

         python toolkits/supermimic/prepare_lafan1.py --export-q0 ./g1_q0.pt

      **2. 将 ``g1_q0.pt`` 复制到联网机器并转换 40 条片段**

      .. code-block:: bash

         python toolkits/supermimic/prepare_lafan1.py --out ./data/lafan1_g1 \
             --q0-file ./g1_q0.pt --accept-license

      **3. 将 ``./data/lafan1_g1``\ （含 ``manifest.json``）复制回训练机器**

      将 ``SUPERMIMIC_MOTION_PATH`` 指向 ``./data/lafan1_g1``，然后按 :doc:`supermimic` 启动训练。

   .. tab-item:: 自定义动作片段

      按下方格式写出每条自定义 ``clip_*.pt`` 并放入同一目录（加载器按文件名排序读取），将 ``SUPERMIMIC_MOTION_PATH`` 指向该目录，训练时加 ``env.train.num_clips=null``\ （评测加 ``env.eval.num_clips=null``）即可加载目录下全部片段：

      .. code-block:: bash

         export MUJOCO_GL=disabled
         export SUPERMIMIC_MOTION_PATH=./data/my_clips
         bash examples/embodiment/run_embodiment.sh supermimic_lafan1_gencoord \
             env.train.num_clips=null

      评测超过 40 条片段时的容量配置见 :doc:`../../evaluations/guides/supermimic`。如果目录包含 ``manifest.json``，加载器会校验每条片段的 SHA-256 并拒绝未登记文件；不含 ``manifest.json`` 时仅检查张量形状与数值合法性。

   .. tab-item:: BONES-SEED（实验性）

      公开的 G1 重定向数据在 Hugging Face 数据集 `bones-studio/seed <https://huggingface.co/datasets/bones-studio/seed>`_。在网页上接受许可后，下载 ``g1.tar.gz`` 和 ``LICENSE.md``：

      .. code-block:: bash

         hf download bones-studio/seed g1.tar.gz LICENSE.md --repo-type dataset --local-dir ./data/bones-seed
         tar -xzf ./data/bones-seed/g1.tar.gz -C ./data/bones-seed

      数据集要求登录时，先执行 ``hf auth login``。CSV 位于 ``./data/bones-seed/g1/csv``。

      转换脚本把 120 Hz 的 CSV 重采样为 50 Hz 的 ``clip_*.pt``，这一步保留全部片段：

      .. code-block:: bash

         python toolkits/supermimic/convert_bones_seed.py \
             --input ./data/bones-seed/g1/csv \
             --output ./data/bones_g1 \
             --jobs 16

      成功时最后一行是 ``[bones-seed] done: 142220 converted, 0 skipped, 0 failed``。

      加载 ``clip_*.pt``\ 时，名字撞上附录 E 排除词的片段会被丢掉，142,220 条留下 135,798 条。论文的名字过滤留下 129,667 条，完整词表没有公布。

      转换结果写在 ``./data/bones_g1``。同名文件已经存在时，再次转换会跳过。0 号 GPU 上的 40 条试跑，以及打包目录上的全量训练，见 :doc:`supermimic`。

      ``.pt`` 全库不写入磁盘运动学缓存，每个 actor 和每个训练 env worker 大约需要 64 GB 主机内存。

      80,000 次更新的结果用的是已经打好的 ``./data/bones_g1_packed``。转换脚本不生成它。打包前只收名字过滤留下的片段。``body_kinematics/``\ 需要写权限。首次计算的那个 worker 还需要大约 50 GB 主机内存；写完之后，其他 worker 映射这份约 50 GB 的磁盘缓存。每个 worker 仍保留约 14 GB 动作张量。目录内容如下：

      .. list-table::
         :header-rows: 1
         :widths: 46 54

         * - 文件
           - 内容
         * - ``root_pos_w.npy``、``root_quat_w.npy``
           - 根位置、根四元数，一帧一行
         * - ``root_lin_vel_w.npy``、``root_ang_vel_w.npy``
           - 世界系下的根线速度和角速度
         * - ``joint_pos.npy``、``joint_vel.npy``
           - 29 个关节的位置和速度
         * - ``motion_ends.npy``
           - 每条片段结束帧的下标，不含这一帧
         * - ``joint_names.json``
           - 按顺序排列的 29 个 G1 关节名
         * - ``q0.npy``、``motion_names.json``
           - 可选，默认姿态和片段名

      全量训练把 ``SUPERMIMIC_MOTION_PATH``\ 指到这个目录。``root_ang_vel_w``\ 按世界系存放，加载时转回身体系。

      全库评测见 :doc:`../../evaluations/guides/supermimic`。

片段文件格式
------------

每个 ``clip_*.pt`` 都是用 ``torch.save`` 保存的 Python 字典：

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 键
     - 内容
   * - ``fps``
     - ``50`` 或 ``30``。30 Hz 片段会自动重采样到 50 Hz 控制网格并用中心差分重算速度；50 Hz 片段按原样读取，**速度列必须填写准确**。不支持其他帧率。
   * - ``joint_names``
     - 29 个关节名列表，顺序必须与 mjlab Unitree G1 一致（左腿、右腿、腰部、左臂、右臂）。
   * - ``q0``
     - 29 维默认关节姿态（rad），必须与 mjlab 站立默认姿态一致。
   * - ``state``
     - 形状为 ``[T, 71]`` 的浮点张量，列布局见下表；不能包含 NaN/Inf，根四元数必须已归一化。

``state``\ （``[T, 71]``）列布局如下：

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - 列区间
     - 内容
     - 单位
   * - ``0:3``
     - 根节点（骨盆）位置，世界坐标系
     - m
   * - ``3:7``
     - 根节点四元数（``wxyz``）
     - —
   * - ``7:36``
     - 关节角度，顺序同 ``joint_names``
     - rad
   * - ``36:39``
     - 根节点线速度，世界坐标系
     - m/s
   * - ``39:42``
     - 根节点角速度，根节点坐标系
     - rad/s
   * - ``42:71``
     - 关节角速度
     - rad/s

先用 ``python toolkits/supermimic/prepare_lafan1.py --export-q0 ./g1_q0.pt`` 导出默认关节姿态，再用 ``torch.save`` 将每条自定义片段字典保存为 ``clip_000.pt`` 等文件。训练与评测启动时，加载器会自动校验字段、关节顺序、``q0`` 一致性、四元数模长和数值有限性。
