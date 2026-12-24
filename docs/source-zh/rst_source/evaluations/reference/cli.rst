评测 CLI
========

在仓库根目录使用 ``rlinf eval`` 启动评测（全部 ``rlinf`` 子命令见 :doc:`../../reference/cli`）。支持以下调用形式：

- **按配方名启动：** ``rlinf eval <config_name> [hydra_overrides...]``
- **显式指定 benchmark：** ``rlinf eval <benchmark>/<config_name> [hydra_overrides...]``\ （或 ``rlinf eval --benchmark <benchmark> <config_name>``）
- **本地 YAML 文件：** ``rlinf eval path/to/config.yaml [hydra_overrides...]``
- **ManiSkill OOD 批量模式：** ``bash evaluations/run_eval.sh mani-ood [config_name]``\ （需先导出 ``EVAL_NAME``、``CKPT_PATH``、``TOTAL_NUM_ENVS`` 与 ``EVAL_ROLLOUT_EPOCH``）

按配方名或 benchmark 启动
-------------------------

传入 ``evaluations/<benchmark>/`` 下任意配置名即可（运行 ``rlinf list --mode eval`` 查看全部评测配方）。``rlinf eval`` 自动识别 ``.venv``\ （或通过 ``--venv <dir>`` 指定目录）：

.. code-block:: bash

   rlinf eval libero_spatial_openpi_pi05_eval
   rlinf eval robotwin_place_empty_cup_openvlaoft_eval
   rlinf eval behavior_openpi_pi05_eval
   rlinf eval robolab_pi05_droid_jointpos
   rlinf eval simple_psi0_eval

跨 benchmark 消歧时可显式写为 ``<benchmark>/<config_name>``\ ：

.. code-block:: bash

   rlinf eval libero/libero_spatial_openpi_pi05_eval

Hydra 参数覆盖与预检
--------------------

在配方名后追加 Hydra 键值覆盖项，无需修改 YAML 即可替换模型路径、权重或并行规模。传入 ``--check`` 可在不启动 Ray 的情况下校验配置，``--dry-run`` 可预览完整启动命令：

.. code-block:: bash

   rlinf eval libero_spatial_openpi_pi05_eval \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT \
     env.eval.total_num_envs=128 \
     env.eval.max_steps_per_rollout_epoch=960 \
     runner.ckpt_path=./checkpoints/full_weights.pt

支持的 benchmark 子组
---------------------

``rlinf eval`` 自动发现 ``evaluations/<benchmark>/`` 下的配置并应用对应 benchmark 的运行环境变量默认值：

.. list-table::
   :header-rows: 1
   :widths: 36 24 40

   * - 配置前缀
     - 推断出的 benchmark
     - 说明
   * - ``behavior_*`` / ``behavior-*``
     - ``behavior``
     - BEHAVIOR-1K
   * - ``bench2dex_*`` / ``bench2dex-*``
     - ``bench2dex``
     - Bench2Dex
   * - ``calvin_*`` / ``calvin-*``
     - ``calvin``
     - CALVIN（配置回退）
   * - ``dexjoco_*`` / ``dexjoco-*``
     - ``dexjoco``
     - DexJoCo
   * - ``geniesim_*`` / ``geniesim-*``
     - ``geniesim``
     - GenieSim
   * - ``libero_*`` / ``libero-*``
     - ``libero``
     - 自动导出 ``ROBOT_PLATFORM`` 与 ``LIBERO_TYPE``
   * - ``maniskill_*`` / ``maniskill-*``
     - ``maniskill``
     - 另支持 ``mani-ood`` 批量模式
   * - ``metaworld_*`` / ``metaworld-*``
     - ``metaworld``
     - MetaWorld（配置回退）
   * - ``polaris_*`` / ``polaris-*``
     - ``polaris``
     - PolaRiS
   * - ``realworld_*`` / ``realworld-*``
     - ``realworld``
     - 跳过仿真环境初始化
   * - ``rmbench_*`` / ``rmbench-*``
     - ``rmbench``
     - RMBench
   * - ``robocasa365_*`` / ``robocasa365-*``
     - ``robocasa365``
     - 默认导出 ``NUMBA_DISABLE_JIT=1``
   * - ``robocasa_*`` / ``robocasa-*``
     - ``robocasa``
     - RoboCasa（配置回退）
   * - ``robodojo_*`` / ``robodojo-*``
     - ``robodojo``
     - RoboDojo
   * - ``robolab_*`` / ``robolab-*``
     - ``robolab``
     - RoboLab
   * - ``robotwin_*`` / ``robotwin-*``
     - ``robotwin``
     - RoboTwin
   * - ``roboverse_*`` / ``roboverse-*``
     - ``roboverse``
     - RoboVerse（配置回退）
   * - ``simple_*`` / ``simple-*``
     - ``simple``
     - SIMPLE
   * - ``supermimic_*`` / ``supermimic-*``
     - ``supermimic``
     - SuperMimic

Benchmark 环境变量
------------------

``rlinf eval`` 会自动读取下列可选环境变量，并按需配置 ``PYTHONPATH``：

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Benchmark
     - 环境变量
     - 说明
   * - Bench2Dex
     - ``BENCH2DEX_PATH``、``BENCH2DEX_ASSETS_PATH``、``BENCH2DEX_ANCHOR_DIR``、``BENCH2DEX_PI05_PATH``
     - 详见 :doc:`../../examples/embodied/bench2dex`
   * - RoboTwin
     - ``ROBOTWIN_PATH=/path/to/RoboTwin``、``ROBOT_PLATFORM=ALOHA``
     - RoboTwin 仓库路径
   * - BEHAVIOR-1K
     - ``OMNIGIBSON_DATA_PATH``
     - 详见 :doc:`../../examples/embodied/behavior`
   * - DreamZero
     - ``DREAMZERO_PATH=/path/to/DreamZero``
     - DreamZero 仓库路径
   * - PolaRiS
     - ``POLARIS_DATA_PATH=/path/to/PolaRiS-Hub``
     - 下载的 PolaRiS-Hub 资产路径

配置回退
--------

若 ``evaluations/<benchmark>/<config>.yaml`` 不存在，``rlinf eval`` 会回退查找 ``examples/embodiment/config/<config>.yaml``，且仅对已定义 ``rollout.model`` 的评测就绪配置生效。

只定义了 ``actor.model`` 的训练配置无法通过校验，须按 :doc:`configuration` 改写。显式 ``<benchmark>/<config_name>``\ （或 ``--benchmark <benchmark> <config_name>``）与直接传入 ``<config_name>`` 均支持该回退。

各 benchmark 的完整启动示例见对应指南：

- :doc:`../guides/behavior`
- :doc:`../guides/libero`
- :doc:`../guides/maniskill_ood`
- :doc:`../guides/polaris`
- :doc:`../guides/realworld`
- :doc:`../guides/rmbench`
- :doc:`../guides/robolab`
- :doc:`../guides/robotwin`
- :doc:`../guides/simple`
- :doc:`../guides/supermimic`
- :doc:`../guides/cosmos3_sglang`
- :doc:`../guides/dreamzero_sglang`

直接调用 Python
---------------

也可直接调用 ``evaluations/eval_embodied_agent.py``\ （``rlinf eval`` 与 ``run_eval.sh`` 在此基础上封装了路径、日志目录与仿真环境变量导出）：

.. code-block:: bash

   python evaluations/eval_embodied_agent.py \
     --config-path evaluations/libero/ \
     --config-name libero_spatial_openpi_pi05_eval \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT
