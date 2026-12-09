DreamZero SGLang 评测
=====================

概览
----

使用 SGLang rollout 后端在 LIBERO-Spatial 上评测 Diffusers 格式的 DreamZero checkpoint（``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``）。RLinf 会按并行度在 rollout GPU 上自动拉起 SGLang server，在 CPU 侧完成观测变换，并将返回的 16 步动作块反归一化后送入 LIBERO。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 评测基准
      :text-align: center

      LIBERO-Spatial（``libero``）

   .. grid-item-card:: 支持模型
      :text-align: center

      DreamZero WAN2.2-5B（SGLang rollout）

   .. grid-item-card:: 配置目录
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: 关联训练
      :text-align: center

      :doc:`DreamZero SFT <../../examples/embodied/sft_dreamzero>`

安装与运行
----------

DreamZero SGLang 评测需要 CUDA 13.0 及以上版本和 1–8 张 NVIDIA 80 GB GPU。国内镜像加速（``--use-mirror``、``HF_ENDPOINT``）与 Docker 镜像见 :doc:`安装 </rst_source/start/installation>`。

.. tab-set::

   .. tab-item:: DreamZero WAN2.2-5B

      **1. 安装环境**

      安装 LIBERO 与 DreamZero 依赖；如果环境中未包含 ``RLinf/dreamzero``，一并克隆并导出 ``DREAMZERO_PATH``：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git ./RLinf-dreamzero && cd ./RLinf-dreamzero
         bash requirements/install.sh embodied --env libero --model dreamzero --venv .venv-dreamzero && source .venv-dreamzero/bin/activate
         git clone https://github.com/RLinf/dreamzero.git ../dreamzero
         export DREAMZERO_PATH="$PWD/../dreamzero"

      拉取支持 DreamZero 推理服务的 SGLang 分支（`sgl-project/sglang#30679 <https://github.com/sgl-project/sglang/pull/30679>`_）并安装 ``diffusion`` extra：

      .. code-block:: bash

         git clone https://github.com/sgl-project/sglang.git ../sglang-dreamzero
         git -C ../sglang-dreamzero fetch origin pull/30679/head:pr-30679
         git -C ../sglang-dreamzero checkout pr-30679
         uv pip install -e "../sglang-dreamzero/python[diffusion]"

      **2. 下载权重**

      下载 `RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers <https://huggingface.co/RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers>`_：

      .. code-block:: bash

         hf download RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers \
           --local-dir ./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

      **3. 启动评测**

      在 ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml`` 中填写权重路径：

      .. code-block:: yaml

         rollout:
           model:
             model_path: ./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

      在仓库根目录启动评测：

      .. code-block:: bash

         bash evaluations/run_eval.sh libero libero_spatial_dreamzero_eval_sglang

.. dropdown:: 生成自定义 ``metadata.json``

   官方权重已包含 ``experiment_cfg/metadata.json``。如果待测权重缺少这个文件，可从 LIBERO 数据集生成并在 ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml`` 中将 ``rollout.model.metadata_json_path`` 设为 ``./assets/metadata.json``：

   .. code-block:: bash

      python toolkits/lerobot/generate_dreamzero_metadata.py \
        --preset libero_sim \
        --dataset-root ./data/libero \
        --output-metadata ./assets/metadata.json

.. dropdown:: 关键配置与并行设置

   ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml`` 常用配置项如下：

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - 配置项
        - 说明
      * - ``rollout.rollout_backend`` / ``rollout.sglang.serving_mode``
        - 保持 ``sglang`` 与 ``embodied``，启用 SGLang rollout 后端。
      * - ``rollout.sglang.server.pipeline_config.default_num_inference_steps``
        - SGLang server 侧 DreamZero 去噪步数（默认 ``16``）。
      * - ``rollout.sglang.server.pipeline_config.cfg_scale``
        - classifier-free guidance 系数（默认 ``5.0``）。
      * - ``rollout.sglang.server.tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
        - 单实例张量并行、序列并行与 CFG 并行度。省略 ``rollout.sglang.server.num_gpus``，RLinf 按 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导每个 server 占用的 GPU 数。
      * - ``rollout.model.model_path``
        - SGLang 加载的 DreamZero Diffusers checkpoint 目录。
      * - ``rollout.model.metadata_json_path``
        - 动作推理前后归一化所用的统计文件。
      * - ``rollout.model.num_action_chunks``
        - 单次请求返回的动作步数（``16``）；``env.eval.max_steps_per_rollout_epoch`` 须能被这个值整除。
      * - ``session_server.generate_timeout_s`` / ``http_max_retries``
        - 单次 HTTP 请求超时秒数（``600``）与评测阶段重试次数（``5``）。

   例如，每个 SGLang server 使用两卡序列并行（TP 与 CFG 保持为 ``1``）时，在 ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml`` 中修改：

   .. code-block:: yaml

      rollout:
        sglang:
          server:
            sp_degree: 2

评测结果
--------

`RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers <https://huggingface.co/RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers>`_\ （由 18,000 步 SFT checkpoint 转换而来，第 3,000–21,000 步完整评测曲线见 :doc:`DreamZero SFT <../../examples/embodied/sft_dreamzero>`）在 LIBERO-Spatial 上的参考评测结果如下：

.. list-table::
   :header-rows: 1
   :widths: 32 32 18 18

   * - Checkpoint
     - 配置
     - 轨迹数
     - ``eval/success_once``
   * - DreamZero WAN2.2-5B（18k LIBERO SFT）
     - ``libero_spatial_dreamzero_eval_sglang``
     - 512（``total_num_envs: 128``）
     - **96.68%**

在 128 个并行环境下，每个 SGLang server 通过编译 DiT 组件（``dreamzero_compile_components: true``）与回合内按环境复用 KV 缓存（``dreamzero_max_sessions: 128``）降低单步推理耗时，并可按 ``tp_size``、``sp_degree`` 或 ``cfg_parallel_degree`` 扩展多卡并行。

默认配置开启 ``auto_reset: True`` 与有序初始状态（``max_steps_per_rollout_epoch: 1920``），可在单个 epoch 内覆盖全部 500 个初始状态。LIBERO 轨迹计数规则见 :ref:`LIBERO 评测配置 <libero-eval-config>`，指标定义见 :doc:`../reference/results`。

常见问题
--------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 现象
     - 处理
   * - SGLang 找不到模型组件
     - 确认 ``rollout.model.model_path`` 指向下载后的 Diffusers checkpoint 目录。
   * - metadata 加载失败
     - 将 ``rollout.model.metadata_json_path`` 设为使用 ``--preset libero_sim`` 生成的 ``metadata.json`` 文件。
   * - 本地 HTTP 请求被代理拦截
     - 启动评测前导出 ``NO_PROXY=127.0.0.1,localhost``。

相关文档
--------

- :doc:`DreamZero SFT </rst_source/examples/embodied/sft_dreamzero>`：在 LIBERO 上训练 DreamZero 并查看各训练步数下的评测结果。
- :doc:`LIBERO 评测指南 </rst_source/evaluations/guides/libero>`：LIBERO 测试集覆盖规则与原生评测配置。
- :doc:`评测结果与日志 </rst_source/evaluations/reference/results>`：评测指标定义与视频输出目录说明。
