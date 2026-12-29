MPS GPU 共享与自动调优
======================

仿真与推理共用一张 GPU 时，可以用 NVIDIA MPS（Multi-Process Service）让两个进程并发执行 CUDA 任务。例如，ManiSkill 模拟一批环境时，rollout worker 可以同时为另一批环境推理。两个进程单独运行时都没有占满 GPU，这种情况下值得尝试 MPS。

在单节点 NVIDIA GPU 环境中使用 MPS。请确认 ``nvidia-smi`` 和 ``nvidia-cuda-mps-control`` 在 ``PATH`` 中。

在命令行指定配额
----------------

每个 worker 组写一次 ``--quota GROUP=PERCENT``。``GROUP`` 填组件的 ``group_name``，``PERCENT`` 填 1 到 100 之间的整数。配额限制每个进程的活跃线程比例，不保证独占相应的 GPU 资源，各组之和也不必等于 100%。

启动器会为指定的组启动私有 MPS 服务，训练退出后自动关闭服务。

.. code-block:: bash

   python toolkits/auto_mps_tuning/launch.py --gpus 0 \
     --quota EnvGroup=100 --quota RolloutGroup=89 \
     -- rlinf train maniskill_ppo_mlp rollout.pipeline_stage_num=2

把训练命令放在 ``--`` 后面。流水线阶段数沿用训练配置，也可以像示例中那样在命令行指定。每次启动时，``--quota`` 和 ``--recommendation`` 只能选一个。

手动指定配额时，服务默认使用节点上的全部 GPU。加上 ``--gpus 0`` 后，服务只使用 GPU 0，worker 的 GPU 布局不变。

让 worker 连接已有服务
-----------------------

下面的例子假设 MPS 服务已在 ``/tmp/rlinf-mps`` 运行，且可以访问 GPU 0。RLinf 在启动首个指定的 worker 前检查服务是否响应，服务的启停由提供方负责。

将 ``pipe_directory`` 设为服务管道目录的绝对路径。``worker_groups`` 中的键要与对应组件的 ``group_name`` 一致。各字段的含义见 :doc:`具身智能配置说明 <embodiment_config>`。

.. code-block:: yaml

   cluster:
     num_nodes: 1
     component_placement:
       actor,env,rollout: 0
     mps:
       pipe_directory: /tmp/rlinf-mps
       worker_groups:
         EnvGroup: 100
         RolloutGroup: 89

服务端可以设置更低的上限。RLinf 保留其他组（如 ``ActorGroup``）原有的环境变量。要让指定组独享这个服务，请使用私有管道，避免在 driver 或 Ray 的全局环境中设置这个管道路径。

ManiSkill MLP 示例默认将两组的配额都设为 100%。用以下命令在 GPU 0 上运行示例，按需替换管道路径。

.. code-block:: bash

   rlinf train maniskill_ppo_mlp_mps --placement 0 cluster.mps.pipe_directory=/tmp/rlinf-mps

在专用的单卡机器上，可以按以下步骤启动临时服务。等 worker 退出后，只关闭本次启动的服务。

.. code-block:: bash

   pipes=$(mktemp -d /tmp/rlinf-mps.XXXXXXXX)
   CUDA_MPS_PIPE_DIRECTORY="$pipes" CUDA_MPS_LOG_DIRECTORY="$pipes" nvidia-cuda-mps-control -d
   rlinf train maniskill_ppo_mlp_mps --placement 0 cluster.mps.pipe_directory="$pipes"
   echo quit | CUDA_MPS_PIPE_DIRECTORY="$pipes" nvidia-cuda-mps-control

训练时可以通过同一管道运行 ``nvidia-cuda-mps-control``。先执行 ``get_server_list``，再将返回的服务进程 PID 填入 ``get_client_list <server_pid>``，核对客户端列表中是否有对应的 worker PID。

离线调优
--------

调优工具会自行启停私有服务。运行前无需启动服务，也无需在训练 YAML 中配置 ``cluster.mps``。

调优要求 env 与 rollout 使用相同的 GPU，且这些 GPU 型号相同、架构为 Volta 或更新、未启用 MIG。请使用单环境、同步 Hugging Face rollout 和至少两个流水线阶段。CPU 模拟器或在独立子进程中运行的模拟器无法提供调优所需的 CUDA 客户端。

下面的命令用两个流水线阶段为 ManiSkill MLP 示例调优。

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-name maniskill_ppo_mlp \
     rollout.pipeline_stage_num=2 runner.logger.log_path=./results

工具先比较 100/100 配额与关闭 MPS 时的耗时。如果 MPS 能加速，就继续搜索配额，再与关闭 MPS 的单阶段流水线比较。推荐结果也可能是 ``enabled: false``。调优时模型权重保持不变，采用推荐配置前，请比较完整训练步的耗时。

按调优建议启动训练
------------------

在调优的节点上运行启动器，把原来的训练命令放在 ``--`` 后面。沿用调优时的训练配置、worker 组名和 GPU 布局。

.. code-block:: bash

   python toolkits/auto_mps_tuning/launch.py \
     --recommendation results/mps_tuning/recommendation.json \
     -- rlinf train maniskill_ppo_mlp

启动器只为本次训练设置 ``rollout.pipeline_stage_num`` 并替换 ``cluster.mps``，不会改写 YAML。

如果建议启用 MPS，启动器会在调优用过的 GPU 上启动私有服务，让指定的 worker 组接入，并在训练退出后关闭服务。启动器会忽略调优结果里的 ``pipe_directory``。如果建议为 ``enabled: false``，训练时就不使用 MPS。

旧版结果没有 ``gpu_indices``，服务默认使用节点上的全部 GPU。可以在 ``--`` 前加 ``--gpus 0,2``，把服务限制在 GPU 0 和 2 上。这个选项不改变训练的 GPU 布局。

自动调优命令行参数
------------------

运行调优脚本时，可以同时传入以下选项和 Hydra 配置覆盖参数。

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

输出文件
--------

调优工具按时间戳为每次运行创建单独的目录。调优成功后，工具才会更新顶层目录中的推荐文件。

.. list-table:: MPS 自动调优输出路径
   :header-rows: 1
   :widths: 48 52

   * - 路径（相对于 ``runner.logger.log_path``）
     - 说明
   * - ``mps_tuning/recommendation.json``
     - 最近一次成功调优的结论及推荐的 ``cluster.mps`` / ``pipeline_stage_num`` 配置。
   * - ``mps_tuning/runs/<run_id>/recommendation.json``
     - 该次调优归档的推荐结论。
   * - ``mps_tuning/runs/<run_id>/resource_probe/resources.json``
     - 实测的 MPS 百分比与 GPU SM 上限映射。
   * - ``mps_tuning/runs/<run_id>/<trial>/run.log``
     - 单轮校准试验的 worker 输出日志。
   * - ``mps_tuning/runs/<run_id>/<trial>/measurement.json``
     - 单轮试验记录的窗口与服务耗时中位数。
   * - ``mps_tuning/runs/<run_id>/<trial>/input.yaml``
     - 单轮试验使用的解析配置。
