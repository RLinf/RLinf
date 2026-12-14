CLI 参考
========

``rlinf`` 是统一的命令行工具，用于安装虚拟环境、查找与查看配方、校验 Hydra 配置，以及启动训练、评测和数据采集任务。

先安装一次零依赖的轻量启动器：

.. code-block:: bash

   pip install rlinf-cli          # 或：uv tool install rlinf-cli / pip install ./cli

在 Debian/Ubuntu 24.04+（启用 PEP 668 托管环境）上建议使用 ``uv tool install rlinf-cli``。请将 ``rlinf-cli`` 安装在全局或独立工具环境中，避免装进会被 ``rlinf install`` 重建的 ``.venv``；使用未发版源码时可执行 ``pip install ./cli``。

各子命令按优先级解析目标虚拟环境（显式 ``--venv`` > 当前已激活的 ``VIRTUAL_ENV`` > 仓库根目录 ``.venv``），加载其 ``bin/activate`` 导出变量，并在当前 RLinf 仓库中执行。也可以不全局安装，直接用 ``uvx --from rlinf-cli rlinf <subcommand>`` 临时调用。

子命令一览
----------

``rlinf`` 提供 9 个子命令，覆盖环境管理、配方查找与任务启动；配合可选的 shell hook，``rlinf install`` 与 ``rlinf use`` 可以在当前终端直接激活虚拟环境。

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 命令
     - 作用
   * - ``rlinf install``
     - 调用 ``requirements/install.sh`` 创建 ``uv`` 虚拟环境，并在交互终端中安装 shell hook。
   * - ``rlinf use``
     - 切换当前终端的虚拟环境（``--list`` 列出 ``.venv`` 与 ``.venv-*``）。
   * - ``rlinf shell-init``
     - 安装（默认）、打印（``--print``）或卸载（``--uninstall``）shell hook，支持 bash、zsh、fish 与 pwsh。
   * - ``rlinf doctor``
     - 检查 Python、仓库根目录、加速卡、EGL / Vulkan / OSMesa 渲染库、Ray 与 Hugging Face（追加 ``--network`` 检测 ``HF_ENDPOINT`` 连通性）。
   * - ``rlinf list``
     - 列出精选配方，或用 ``--all``、``--runner``、``--mode``、``--env``、``--model``、``--search`` 筛选全部配方。
   * - ``rlinf show <target>``
     - 查看配方的配置文件路径、入口脚本、节点数、placement、必需环境变量及启动命令（``--raw`` 输出原始 YAML；``--venv`` 指定用于解析 YAML 元数据的虚拟环境）。
   * - ``rlinf train <target>``
     - 启动训练配方或本地 YAML 文件，支持直接追加 Hydra 参数覆盖。
   * - ``rlinf eval <target>``
     - 启动评测配方或本地 YAML 文件，支持直接追加 Hydra 参数覆盖。
   * - ``rlinf collect <target>``
     - 启动数据采集配方或本地 YAML 文件，支持直接追加 Hydra 参数覆盖。

环境安装与切换
--------------

用 ``rlinf install`` 创建独立虚拟环境，再用 ``rlinf use`` 切换当前终端环境，或通过 ``--venv`` 为单条命令指定环境：

.. code-block:: bash

   # 查看全部支持的目标、模型、环境、推理引擎与硬件平台
   rlinf install --list

   # 安装默认 .venv（交互终端下自动安装 shell hook）
   rlinf install embodied --model openpi --env libero

   # 并存另一套环境栈
   rlinf install embodied --model openvla --env maniskill_libero --venv .venv-openvla

   # 手动安装 shell hook（可选；交互终端下 `rlinf install` 会自动安装）
   rlinf shell-init bash

   # 列出并在当前终端切换虚拟环境
   rlinf use --list
   rlinf use .venv-openvla

   # 不切换当前终端，单次指定虚拟环境运行
   rlinf doctor --venv .venv-openvla
   rlinf train maniskill_ppo_mlp --venv .venv-openvla

运行 ``rlinf install --help`` 可查看全部版本覆盖、镜像与加速卡参数（例如 ``--platform``、``--torch``、``--use-mirror`` 与 ``--no-flash-attn``）。

查找与校验配方
--------------

按条件检索内置配方、查看配置摘要，并在正式启动前校验 Hydra 组合结果：

.. code-block:: bash

   # 浏览精选配方或按条件筛选全量目录
   rlinf list
   rlinf list --runner embodied --env libero
   rlinf list --search "openpi pi05" -v

   # 查看元数据、必需环境变量或原始 YAML
   rlinf show libero_spatial_ppo_openpi_pi05
   rlinf show searchr1/train_qwen2.5 --raw

   # 预览解析后的启动命令与环境变量（不实际运行）
   rlinf train libero_spatial_ppo_openpi_pi05 --dry-run

   # 在不启动 Ray 的情况下校验 Hydra 配置组合与覆盖项
   rlinf train libero_spatial_ppo_openpi_pi05 --check \
     actor.model.model_path=./RLinf-Pi05-LIBERO-SFT

启动任务
--------

向启动子命令传入 ``rlinf list`` 中的配方名（可带 ``<scope>/<name>`` 前缀）或本地 YAML 路径。外部 YAML 文件通过配置中的 ``runner.type`` 或命令行 ``--runner <name>`` 指定 Runner。末尾追加的 Hydra 覆盖项会原样透传；透传原生标志时在前面加 ``--``。

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 参数
     - 作用
   * - ``--venv <dir>``
     - 使用 ``<dir>`` 中的 Python 解释器与激活环境启动任务。
   * - ``--placement <spec>``
     - 覆盖 ``cluster.component_placement``：传入 ``--placement 0`` 或 ``--placement 0-3@a800`` 让所有组件共用同一组 GPU，或多次传入 ``--placement actor,rollout=0@4090 --placement env=0@franka`` 按组件与异构/真机 ``node_group`` 分配（支持 ``<ranks>@<node_group>[,...]``，未提及的组件保留原配置）。
   * - ``--log-dir <dir>``
     - 显式指定 ``runner.logger.log_path``，覆盖默认带时间戳的 ``logs/`` 目录。
   * - ``--async``
     - 强制使用 ``embodied/async`` Runner（仅 ``train``；名称含 ``async`` 的内置配方或声明 ``runner.type: embodied/async`` 的 YAML 会自动启用）。
   * - ``--benchmark <name>``
     - 限定评测配方所属 benchmark 目录（仅 ``eval``，等价于 ``<benchmark>/<name>``）。
   * - ``--runner <name>``
     - 指定或覆盖 Runner（外部 YAML 默认读取其中的 ``runner.type``；支持 ``embodied``、``embodied/async``、``sft/vla``、``sft/vlm``、``offline_rl/embodied``、``offline_rl/cfg_rl``、``offline_rl/recap``、``offline_rl/steam``、``diffusion``、``reasoning``、``reward``、``agent/searchr1``、``agent/wideseek_r1``、``agent/rstar2``、``agent/coding_online_rl``、``agent/calc_x`` 等）。
   * - ``--dry-run``
     - 打印解析后的完整命令与关键环境变量，不启动任务。
   * - ``--check``
     - 执行 Hydra ``--cfg job`` 配置校验后退出，不启动 Ray。

.. note::

   多数查询类子命令支持 ``--json`` 输出以便脚本解析（``rlinf install --list --json``、``rlinf list --json``、``rlinf show <target> --json``、``rlinf doctor --json``）。

Shell 脚本兼容说明
------------------

如果未安装 ``rlinf-cli``，仓库原有的 shell 脚本仍然保留并可直接运行：``bash requirements/install.sh ...``、``bash examples/embodiment/run_embodiment.sh <config>`` 与 ``bash evaluations/run_eval.sh <benchmark> <config>``。
