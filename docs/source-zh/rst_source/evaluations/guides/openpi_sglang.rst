OpenPI π₀.₅ 评测
================

概览
----

使用 RLinf 的 SGLang 具身后端，在 LIBERO 上评测 OpenPI π₀.₅。评测脚本在同一个虚拟环境中运行 LIBERO 仿真并启动 SGLang 服务。RLinf 为每个环境单独发送 MessagePack 请求，再用服务返回的动作推进仿真。

.. grid:: 2 2 4 4
   :gutter: 2

   .. grid-item-card:: 评测基准
      :text-align: center

      | LIBERO-10
      | （\ ``libero``\ ）

   .. grid-item-card:: 支持模型
      :text-align: center

      | OpenPI π₀.₅
      | （SGLang 后端）

   .. grid-item-card:: 配置目录
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: 关联训练
      :text-align: center

      :doc:`OpenPI SFT <../../examples/embodied/sft_openpi>`

安装与运行
----------

使用 ``--engine sglang --env libero`` 安装 LIBERO 和 SGLang 0.5.19（含 ``diffusion`` 可选依赖），固定 PyTorch 2.13.0，并按驱动选择 CUDA 12 或 CUDA 13 的 PyTorch wheel。环境要求见 :doc:`安装指南 <../../start/installation>`\ 。

启动前，准备 OpenPI π₀.₅ 在 LIBERO 上训练得到的 checkpoint。评测需要 OpenPI PyTorch 格式的 ``model.safetensors`` 和训练时的归一化统计，默认读取 checkpoint 目录下的 ``physical-intelligence/libero/norm_stats.json``\ 。若权重为 ``full_weights.pt``\ ，按下方 **导出训练权重** 的步骤转换。

RLinf 使用 `PaliGemma 分词器 <https://huggingface.co/google/paligemma-3b-pt-224>`__ 将 LIBERO 的任务指令编码成 OpenPI π₀.₅ 使用的 token ID。在线评测需要 Hugging Face 上的 PaliGemma 访问权限。评测机无法联网时，见下方 **离线加载分词器**\ 。

.. warning::

   默认并行运行 500 个环境，约需 1 TiB 主机内存。内存不足时，减少并行环境数并增加每轮 rollout 的步数，以覆盖全部 500 个初始状态。详见 :ref:`LIBERO 评测配置 <libero-eval-config>`\ 。

.. tab-set::

   .. tab-item:: LIBERO

      **1. 安装**

      在 RLinf 仓库根目录安装 LIBERO 和 SGLang。

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install embodied --engine sglang --env libero

      **2. 启动 LIBERO-10 评测**

      使用仓库提供的 SGLang 配置。下面的命令从仓库根目录下的 ``pi05_libero_checkpoint`` 加载 checkpoint。checkpoint 在其他目录时，修改命令中的 ``rollout.model.model_path``\ 。

      .. code-block:: bash

         export RLINF_SGLANG_PIPELINE_CONFIG="$PWD/evaluations/libero/pi05_sglang_pipeline.json"
         rlinf eval libero_10_openpi_pi05_eval_sglang \
             rollout.model.model_path="$PWD/pi05_libero_checkpoint"

默认评测配置为 ``evaluations/libero/libero_10_openpi_pi05_eval_sglang.yaml``\ 。沿用默认服务设置时，RLinf 在每张分配给 rollout 的 GPU 上启动一个 SGLang 服务。

默认评测覆盖 LIBERO-10 的全部 500 个初始状态，每回合最多执行 520 步。

.. dropdown:: 导出训练权重

   将 RLinf 保存的 ``full_weights.pt`` 导出到 ``pi05_libero_checkpoint``\ 。参考目录须与训练模型架构一致，并包含以 ``paligemma_with_expert.`` 开头的 OpenPI PyTorch 权重键。将命令中的输入路径替换为训练权重、参考目录和训练时使用的 ``norm_stats.json``\ 。

   .. code-block:: bash

      .venv/bin/python -m rlinf.utils.ckpt_convertor.openpi.convert --mode openpi_to_openpi_pytorch \
          --input-model ./rl_checkpoint/actor/model_state_dict/full_weights.pt \
          --reference-model ./pi05_openpi_pytorch_reference \
          --input-norm-stats ./norm_stats.json \
          --output-model "$PWD/pi05_libero_checkpoint" \
          --output-norm-stats "$PWD/pi05_libero_checkpoint/physical-intelligence/libero/norm_stats.json"

.. dropdown:: 离线加载分词器

   在有 Hugging Face 访问权限的机器上下载分词器文件，再将 ``paligemma-3b-pt-224`` 目录复制到评测机上的 RLinf 仓库根目录。

   .. code-block:: bash

      hf download google/paligemma-3b-pt-224 \
          config.json tokenizer.model tokenizer.json tokenizer_config.json \
          special_tokens_map.json added_tokens.json \
          --local-dir ./paligemma-3b-pt-224

   RLinf 和 SGLang 各自加载分词器。复制仓库内的 SGLang 配置文件，将副本中的 ``tokenizer_name`` 改为本地分词器目录的绝对路径。

   .. code-block:: bash

      cp evaluations/libero/pi05_sglang_pipeline.json ./pi05_sglang_pipeline.local.json

   编辑副本后，运行下面的命令。SGLang 读取修改后的 JSON，RLinf 从本地分词器目录读取 ``tokenizer.model``\ 。

   .. code-block:: bash

      export RLINF_SGLANG_PIPELINE_CONFIG="$PWD/pi05_sglang_pipeline.local.json"
      rlinf eval libero_10_openpi_pi05_eval_sglang \
          rollout.model.model_path="$PWD/pi05_libero_checkpoint" \
          rollout.model.openpi_data.tokenizer_path="$PWD/paligemma-3b-pt-224/tokenizer.model"

.. dropdown:: 关键配置与评测覆盖

   .. list-table::
      :header-rows: 1
      :widths: 42 58

      * - 字段
        - 作用
      * - ``RLINF_SGLANG_PIPELINE_CONFIG``
        - SGLang 读取的 JSON 文件。用绝对路径指定仓库自带的配置或离线副本。
      * - ``rollout.model.model_path``
        - 包含 ``model.safetensors`` 的 checkpoint 目录。
      * - ``rollout.model.openpi_data.norm_stats_path``
        - 分位数统计文件的路径。RLinf 用这些统计量归一化观测和反归一化动作，默认从 checkpoint 目录读取。
      * - ``rollout.model.openpi.action_horizon``
        - 每次预测的动作步数，默认 10 步。该值须与 SGLang JSON 中的 ``action_horizon`` 一致。
      * - ``rollout.model.num_action_chunks``
        - 每次请求后，LIBERO 实际执行的动作步数，默认取前 5 步。每轮 rollout 的步数上限须能被该值整除。
      * - ``cluster.component_placement``
        - 指定环境和 rollout worker 使用的 GPU。为 rollout 选择连续的 GPU 编号。
      * - ``rollout.sglang.server.tp_size``
        - 每个服务的张量并行度。其他并行参数取默认值时，该值决定每个服务使用的 GPU 数。
      * - ``rollout.sglang.server.sp_degree``
        - 序列并行度。只使用张量并行时保持为 ``1``\ 。
      * - ``env.eval.total_num_envs``
        - 并行环境数，默认 500。使用默认流水线时，环境总数须是环境 worker 数的倍数。减少并行环境时，调大 ``env.eval.max_steps_per_rollout_epoch``\ ，确保评测覆盖全部初始状态。详见 :ref:`LIBERO 评测配置 <libero-eval-config>`\ 。

结果与常见问题
--------------

评测日志保存在 ``logs/<timestamp>-<config>/eval_embodiment.log``\ ，记录 SGLang 服务启动、端口就绪和逐回合结果。详见 :doc:`日志与结果 <../reference/results>`\ 。

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 现象
     - 处理
   * - 8 卡配置无法通过环境数校验
     - 在 ``cluster.component_placement`` 中将 ``env,rollout`` 设为 ``0-7`` 时，环境总数须能被 8 整除。将 ``env.eval.total_num_envs`` 设为 ``128``\ ，将 ``env.eval.max_steps_per_rollout_epoch`` 设为 ``2080``\ 。沿用默认的自动重置设置，即可评测全部 500 个初始状态。
   * - SGLang 找不到 pipeline 配置
     - 确认 ``RLINF_SGLANG_PIPELINE_CONFIG`` 是评测进程可读取的 JSON 文件的绝对路径。
   * - 加载分词器时报权限或文件错误
     - 在线评测请检查 PaliGemma 访问权限和 Hugging Face 登录状态。离线评测请检查 SGLang 的分词器目录和 RLinf 的分词器文件路径。
   * - 找不到归一化统计
     - 检查模型目录下是否有 ``physical-intelligence/libero/norm_stats.json``\ 。RLinf 默认不随 RL checkpoint 保存归一化统计。评测这类 checkpoint 时，用 ``rollout.model.openpi_data.norm_stats_path`` 指向训练时使用的 ``norm_stats.json``\ 。
   * - 本地 HTTP 请求误走代理
     - 将评测日志中分配给 rollout worker 的 SGLang 服务主机名或 IP 加入 ``NO_PROXY``\ 。
