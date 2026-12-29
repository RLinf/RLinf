MPS GPU 共享与自动调优
======================

NVIDIA MPS（Multi-Process Service）可以让仿真和推理在同一张 GPU 上并发执行。请使用单节点环境，确保 ``nvidia-smi`` 和 ``nvidia-cuda-mps-control`` 在 ``PATH`` 中。以下命令均在仓库根目录运行。

启动服务
--------

为 worker 所用的 GPU 启动 MPS。以使用 GPU 0 的 ManiSkill MLP 为例。

.. code-block:: bash

   python rlinf/scheduler/hardware/accelerators/nvidia_mps.py start --gpus 0

记下启动命令输出的管道路径。多卡可写 ``--gpus 0,1``，省略 ``--gpus`` 会使用本机全部 GPU。

配置并训练
----------

编辑 ``examples/embodiment/config/maniskill_ppo_mlp.yaml``。在已有的 ``cluster`` 下添加 ``mps``，把示例路径换成上一步输出的路径。再将 ``rollout`` 下的 ``pipeline_stage_num`` 改为 2。

.. code-block:: yaml

   cluster:
     mps:
       pipe_directory: /tmp/rlinf-mps-1000/default
       worker_groups:
         EnvGroup: 100
         RolloutGroup: 89

   rollout:
     pipeline_stage_num: 2

``worker_groups`` 中的组名要与各组件的 ``group_name`` 一致。每个进程单独限制活跃线程的比例，因此各组的百分比之和可以超过 100%。字段说明见 :doc:`具身智能配置说明 <embodiment_config>`。

保存 YAML 后，照常启动训练。

.. code-block:: bash

   rlinf train maniskill_ppo_mlp

训练结束后可以复用同一个服务。用以下命令查看当前接入的客户端。

.. code-block:: bash

   python rlinf/scheduler/hardware/accelerators/nvidia_mps.py status

所有任务退出后再关闭服务。如果还有客户端连接，``stop`` 会列出进程号并保留服务。

.. code-block:: bash

   python rlinf/scheduler/hardware/accelerators/nvidia_mps.py stop

自动调优（可选）
------------------

可以先调优再启动正式训练的 MPS 服务。调优脚本自行管理临时服务。调优要求使用单环境、同步 Hugging Face rollout 和至少两个流水线阶段。仿真和推理应使用同一组 GPU，型号相同、架构为 Volta 或更新，且未启用 MIG。

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-name maniskill_ppo_mlp \
     rollout.pipeline_stage_num=2

将终端输出的流水线阶段数和配额填入训练 YAML。如果建议启用 MPS，按上文启动服务并补上管道路径。如果建议为 ``enabled: false``，将 ``cluster.mps.enabled`` 设为 ``false``，跳过启动服务这一步。两种情况都用原来的 ``rlinf train`` 命令训练。

调优时模型权重保持不变，实际加速效果请以完整训练步的耗时为准。最近一次调优的报告保存在 ``runner.logger.log_path`` 下的 ``mps_tuning/recommendation.json``。

.. dropdown:: 自动调优参数

   .. list-table::
      :header-rows: 1
      :widths: 32 12 56

      * - 参数
        - 默认值
        - 说明
      * - ``--warmup-windows``
        - 1
        - 每轮短搜索试验中不计入统计的预热窗口数。
      * - ``--measure-windows``
        - 2
        - 每轮短搜索试验中计入统计的测量窗口数（取中位数）。
      * - ``--window-chunks``
        - 4
        - 短搜索试验中每个 epoch 的动作块数，不超过完整 epoch；设为 ``none`` 时使用完整 epoch。
      * - ``--validation-warmup-windows``
        - 1
        - 完整窗口验证阶段的预热 epoch 数。
      * - ``--validation-windows``
        - 1
        - 完整窗口验证阶段的测量 epoch 数，使用耗时中位数。
      * - ``--min-percentage``
        - 10
        - 配额搜索下限，单位为百分比。
      * - ``--max-trials``
        - 24
        - MPS 短测次数上限，包含 100/100 对照；无 MPS 基线与完整窗口验证另计。
      * - ``--trial-timeout-s``
        - 3600
        - 每轮试验的超时秒数，包含初始化和测量。
