DreamZero SGLang 评测
=====================

概览
----

通过 RLinf 的 SGLang embodied 后端，使用 SGLang 原生 Diffusers 格式的 DreamZero checkpoint 在 LIBERO 上评测 DreamZero。

与 :doc:`../../examples/embodied/sft_dreamzero` 中的原生评测相比，SGLang 具身后端在独立的 SGLang Diffusion server 进程中运行 DreamZero 网络。RLinf 按 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导每个 server 的 GPU 数并拉起对应实例，在 CPU 侧运行 DreamZero 观测变换、向 ``/v1/actions/generations`` 发送请求，并将返回的动作块反归一化后送入 LIBERO。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 评测基准
      :text-align: center

      LIBERO-Spatial（``libero``）

   .. grid-item-card:: 支持模型
      :text-align: center

      DreamZero WAN2.2-5B（SGLang 后端）

   .. grid-item-card:: 配置目录
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: 关联训练
      :text-align: center

      :doc:`DreamZero SFT <../../examples/embodied/sft_dreamzero>`

安装与运行
----------

DreamZero SGLang 评测需要 CUDA 13.0 及以上版本，以及 1–8 张 80 GB NVIDIA GPU（至少 1 张 80 GB GPU，可按需通过 TP、SP 或 CFG 并行扩展单实例卡数）。

克隆 RLinf，安装 embodied、LIBERO 与 DreamZero 依赖：

.. tab-set::

   .. tab-item:: 海外源

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git ./RLinf-dreamzero
         cd ./RLinf-dreamzero
         bash requirements/install.sh embodied --env libero --model dreamzero --venv .venv-dreamzero
         source .venv-dreamzero/bin/activate

   .. tab-item:: 国内镜像

      .. code-block:: bash

         git clone https://gh-proxy.com/github.com/RLinf/RLinf.git ./RLinf-dreamzero
         cd ./RLinf-dreamzero
         bash requirements/install.sh embodied --env libero --model dreamzero --venv .venv-dreamzero --use-mirror
         source .venv-dreamzero/bin/activate

如果虚拟环境中未包含 ``RLinf/dreamzero``，克隆仓库并导出 ``DREAMZERO_PATH``：

.. tab-set::

   .. tab-item:: 海外源

      .. code-block:: bash

         git clone https://github.com/RLinf/dreamzero.git ../dreamzero
         export DREAMZERO_PATH="$PWD/../dreamzero"

   .. tab-item:: 国内镜像

      .. code-block:: bash

         git clone https://gh-proxy.com/github.com/RLinf/dreamzero.git ../dreamzero
         export DREAMZERO_PATH="$PWD/../dreamzero"

DreamZero 的 SGLang 服务支持在 `sgl-project/sglang#30679 <https://github.com/sgl-project/sglang/pull/30679>`_ 中维护。拉取对应 PR 分支并安装带 ``diffusion`` extra 的版本：

.. tab-set::

   .. tab-item:: 海外源

      .. code-block:: bash

         git clone https://github.com/sgl-project/sglang.git ../sglang-dreamzero
         git -C ../sglang-dreamzero fetch origin pull/30679/head:pr-30679
         git -C ../sglang-dreamzero checkout pr-30679
         uv pip install -e "../sglang-dreamzero/python[diffusion]"

   .. tab-item:: 国内镜像

      .. code-block:: bash

         git clone https://gh-proxy.com/github.com/sgl-project/sglang.git ../sglang-dreamzero
         git -C ../sglang-dreamzero fetch origin pull/30679/head:pr-30679
         git -C ../sglang-dreamzero checkout pr-30679
         uv pip install -e "../sglang-dreamzero/python[diffusion]"

从 `RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers <https://huggingface.co/RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers>`_ 下载 LIBERO SFT Diffusers checkpoint，并将 ``rollout.model.model_path`` 指向下载目录：

.. tab-set::

   .. tab-item:: 海外源

      .. code-block:: bash

         hf download RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers \
           --local-dir ./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

   .. tab-item:: 国内镜像

      .. code-block:: bash

         export HF_ENDPOINT=https://hf-mirror.com
         hf download RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers \
           --local-dir ./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

checkpoint 中通常包含 ``experiment_cfg/metadata.json``。如缺失，可从 LIBERO 数据集生成并显式设置 ``rollout.model.metadata_json_path``：

.. code-block:: bash

   python toolkits/lerobot/generate_dreamzero_metadata.py \
     --preset libero_sim \
     --dataset-root ./data/libero \
     --output-metadata ./assets/metadata.json

在 ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml`` 中配置 ``rollout.model.model_path``\ （或通过命令行覆盖）后启动评测：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_dreamzero_eval_sglang \
     rollout.model.model_path=./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

如需自定义 metadata 文件，追加 ``rollout.model.metadata_json_path=./assets/metadata.json``。

相关参数说明
------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 字段
     - 作用
   * - ``rollout.rollout_backend: sglang``
     - 选择 SGLang rollout 后端。
   * - ``rollout.sglang.serving_mode: embodied``
     - 启用具身 SGLang rollout。
   * - ``rollout.sglang.server.pipeline_config.default_num_inference_steps``
     - server 侧 DreamZero 去噪步数。
   * - ``rollout.sglang.server.pipeline_config.cfg_scale``
     - 动作推理的 classifier-free guidance 系数。
   * - ``rollout.sglang.server.cfg_parallel_degree``
     - 设为 ``2`` 时将 CFG 正负分支切分到不同 rank。
   * - ``rollout.sglang.server.tp_size``
     - DreamZero DiT 的 tensor 并行度。
   * - ``rollout.sglang.server.sp_degree``
     - DreamZero DiT 注意力序列并行度。
   * - ``rollout.model.model_path``
     - SGLang 加载的 DreamZero Diffusers checkpoint 目录。
   * - ``rollout.model.metadata_json_path``
     - 动作推理前后归一化所用的统计文件。
   * - ``rollout.model.num_action_chunks``
     - 单次请求返回的动作步数；``env.eval.max_steps_per_rollout_epoch`` 须能被这个值整除。

并行覆盖参数
------------

CFG 并行是可选项，保持 ``cfg_parallel_degree: 1`` 即不开启。RLinf 会按 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导每个 server 实例的 GPU 数，并在 rollout GPU 上切分实例。不要传 ``rollout.sglang.server.num_gpus``\ （``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml`` 中不含这个字段）。

例如，每个 server 使用两卡 SP 并行，TP 和 CFG 并行度均保持为 ``1``\ ：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_dreamzero_eval_sglang \
     rollout.sglang.server.sp_degree=2 \
     rollout.model.model_path=./assets/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers

结果与常见问题
--------------

评测日志保存在 ``logs/<timestamp>-<config>/eval_embodiment.log``，记录 SGLang server 启动、端口就绪、逐回合结果与 ``eval/success_once``\ （详见 :doc:`../reference/results`）。该配置开启 ``auto_reset: True`` 与有序初始状态以较少并行环境覆盖完整套件，轨迹计数规则见 :ref:`LIBERO 评测配置 <libero-eval-config>`。

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - 现象
     - 处理
   * - SGLang 找不到模型组件
     - 确认 ``rollout.model.model_path`` 指向下载后的 Diffusers checkpoint 目录。
   * - metadata 加载失败
     - 将 ``rollout.model.metadata_json_path`` 设为针对 ``libero_sim`` 生成的 ``metadata.json`` 文件。
   * - 本地 HTTP 请求误走代理
     - 启动评测前导出 ``NO_PROXY=127.0.0.1,localhost``。
