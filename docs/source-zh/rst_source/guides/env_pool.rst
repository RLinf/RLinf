预热与隔离环境
==============

将仿真器常驻在独立环境服务中，让训练任务跳过重复初始化；把各环境依赖安装到隔离目录中，避免与训练虚拟环境冲突。

适用场景
--------

每次启动训练脚本，初始化 ManiSkill 等 GPU 并行仿真器都需要十几秒。调参或调试时反复重启训练，每次都要重新等待仿真器冷启动。

把环境服务与训练进程解耦后，每个环境安装到统一根目录下的独立槽位。直接复用现有训练 YAML 启动常驻环境服务，再让一次或多次训练连接同一个 HTTP 地址即可。

准备工作
--------

先安装 RLinf CLI（\ ``pip install rlinf-cli`` 或源码可编辑安装），并准备好训练虚拟环境。基础安装流程见 :doc:`../start/installation`\ 。

安装与检查环境
--------------

每个环境都安装在 ``--dir`` 指定的隔离目录槽位下（默认 ``.rlinf``\ ）。安装、诊断和启动服务时传入相同的 ``--dir`` 路径。

1. 查看内置与已注册环境列表：

   .. code-block:: bash

      rlinf env list --dir .rlinf

2. 指定沙箱后端并将目标环境安装到隔离槽位：

   .. code-block:: bash

      rlinf env install python_sandbox --sandbox venv --dir .rlinf

   通过 ``--sandbox`` 显式指定沙箱后端（支持 venv、nono、bwrap 与 container），加上 ``--dry-run`` 可先预览所选沙箱与目标路径，不改动磁盘文件。

3. 检查宿主机能力（容器引擎、沙箱后端和已安装槽位）：

   .. code-block:: bash

      rlinf env doctor --dir .rlinf

   命令会输出本机可用的沙箱后端，以及 ``.rlinf`` 目录下已安装的环境槽位。

启动预热环境服务
----------------

直接复用现有训练 YAML 启动独立环境服务。服务只读取其中的环境配置段，完成一次初始化后对外暴露标准 HTTP 接口。

1. 在托管仿真器的机器或 GPU 上启动常驻环境服务：

   .. code-block:: bash

      rlinf env serve \
        --config examples/embodiment/config/maniskill_ppo_mlp.yaml \
        --host 127.0.0.1 \
        --port 19190

   环境池初始化完成后，终端会输出监听地址：

   .. code-block:: text

      Serving env=maniskill (num_envs=1024, warm=0) at http://127.0.0.1:19190

2. 启动训练并覆盖 ``env.train.endpoint``\ ，接入已预热的环境服务：

   .. code-block:: bash

      rlinf train maniskill_ppo_mlp \
        +env.train.endpoint=http://127.0.0.1:19190

   也可以在 YAML 中写明服务地址，并在顶层 ``sandboxes:`` 声明具名沙箱，再由 ``env.train.sandbox`` 按名称引用：

   .. code-block:: yaml

      sandboxes:
        sim:
          type: venv

      env:
        train:
          endpoint: "http://127.0.0.1:19190"
          sandbox: sim

   服务端与训练端在同一台机器时，传输层自动升级为共享内存或 GPU 直连通道。跨节点部署时，服务端传入 ``--host 0.0.0.0``\ ，训练端将 ``env.train.endpoint`` 指向服务节点 IP。

3. 可选：跨节点带宽受限时，在服务端添加 ``--compression lz4``\ （或 ``zstd``\ ），并在训练端同步传入 ``+env.train.transport_compression=lz4``\ 。

预热效果对比
------------

在 ``maniskill_ppo_mlp``\ （1024 个并行 ``PickCube-v1`` 环境、20 个 epoch、单张 NVIDIA A100-SXM4-80GB）上的实测耗时如下：

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - 运行方式
     - 启动与退出耗时
     - 稳态单 Epoch 耗时
     - 20 Epoch 总耗时
   * - 嵌入式（无预热）
     - 38.10 s
     - 4.449 s
     - 128.65 s
   * - 预热服务（同机接入）
     - 30.28 s
     - 4.526 s
     - 122.21 s

服务端一次性冷启动耗时 13.58 s。常驻后，每次训练启动省去约 8 s 仿真器初始化时间，50 步 rollout 的稳态跨进程通信开销低于 80 ms。

多 Worker 与多 Stage 配置
-------------------------

配置了多个环境 worker 或 pipeline stage（\ ``world_size * pipeline_stage_num > 1``\ ）时，使用 ``--shard-index``\ （以及可选的 ``--num-shards``\ ）按分片拉起对应的环境服务，使每个服务自动切分单阶段 ``num_envs`` 与随机种子偏移，再将各阶段地址按顺序写入 ``env.train.endpoint`` 列表：

.. code-block:: bash

   rlinf env serve \
     --config examples/embodiment/config/maniskill_ppo_mlp.yaml \
     --shard-index 0 --num-shards 2 --port 19190 \
     rollout.pipeline_stage_num=2

   rlinf env serve \
     --config examples/embodiment/config/maniskill_ppo_mlp.yaml \
     --shard-index 1 --num-shards 2 --port 19191 \
     rollout.pipeline_stage_num=2

.. warning::

   多 stage 场景下传入单个字符串 ``env.train.endpoint`` 会在启动时报错，防止多个 worker 争用同一份仿真状态。

延伸阅读
--------

- 了解统一环境池、强类型沙箱与预热服务的架构设计，见 :doc:`../concepts/env_pool`\ 。
- 了解 HTTP 高性能传输如何自动协商共享内存、TCP 与 GPU 直连通道，见 :doc:`../concepts/http_transport`\ 。
- 在仓库外注册自定义环境或开发自定义沙箱，见 :doc:`../extending/env_pool`\ 。
