Cosmos3 SGLang 评测
===================

使用 SGLang Diffusion 作为推理后端，在 LIBERO 上评测 Cosmos3-Nano 或 Cosmos3-Edge。RLinf 会按配置的并行度（支持 DP、TP、SP 与 CFG 并行）在 rollout GPU 上自动拉起 SGLang Diffusion server，并汇总 LIBERO 任务成功率。

**步骤大纲**

1. **安装环境**：配置包含 LIBERO 与 SGLang Diffusion 运行时的 ``.venv-sglang``。
2. **准备权重与转换**：将 RLinf SFT 或 Diffusion-NFT checkpoint 导出为 ``model_diffusers``。
3. **启动评测**：运行 Cosmos3-Edge 或 Cosmos3-Nano 的 LIBERO-Spatial 评测（评测直接调用 LIBERO 模拟器，无需准备训练数据集）。
4. **评测输出与效果**：核对日志关键节点与汇总指标。
5. **相关参数说明**：快速理解模型、SGLang 并行度与 LIBERO 评测配置项。
6. **常见问题与注意事项**：排查常见报错，并查阅相关参考文档。

安装环境
--------

使用 ``--model cosmos3`` 与 ``--engine sglang`` 创建 ``.venv-sglang``，一次性安装 LIBERO、SGLang 0.5.19 Diffusion 运行时（含固定版本 ``FxxxxU/sglang@cf565fa`` 的 Cosmos3 扩展）以及 ``cosmos-framework``：

.. code-block:: bash

   unset PYTHONPATH
   # 国内镜像可添加 --use-mirror
   bash requirements/install.sh embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang
   source .venv-sglang/bin/activate

这个环境同时支持 SGLang 评测与 Cosmos3-Edge Diffusion-NFT 训练，且已自带 LIBERO 归一化统计文件 ``.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json``。

.. note::

   **精简纯评测模式**：如果只做 SGLang 评测、不需要 Cosmos3 训练依赖，可省略 ``--model cosmos3``，执行 ``bash requirements/install.sh embodied --env libero --engine sglang --venv .venv-sglang``。这种模式不会安装 ``cosmos-framework``，需要单独提供 ``libero_native_frame_wise_relative_rot6d.json``\ （将 ``action_stats_path`` 指向已有 SFT 环境中的 ``.venv/cosmos-framework/...``，或手动克隆 ``cosmos-framework``）：

   .. code-block:: bash

      # 国内镜像：https://gh-proxy.com/github.com/NVIDIA/cosmos-framework.git
      git clone https://github.com/NVIDIA/cosmos-framework.git ./cosmos-framework

准备权重与转换
--------------

SGLang 评测读取 Diffusers 组件目录 ``model_diffusers``。如果本地还没有对应版本的 Diffusers 基座模型，先下载作为导出模板：

.. code-block:: bash

   # 国内镜像可先执行：export HF_ENDPOINT=https://hf-mirror.com
   # Cosmos3-Edge 模板：
   hf download nvidia/Cosmos3-Edge \
     --revision 344d602b128d1bbdacb43b08d0a3626f46343e29 \
     --local-dir ./assets/Cosmos3-Edge
   # 或 Cosmos3-Nano 模板：
   # hf download nvidia/Cosmos3-Nano --local-dir ./assets/Cosmos3-Nano

将 RLinf SFT 或 Diffusion-NFT checkpoint 导出为 ``model_diffusers``：

.. code-block:: bash

   python -m toolkits.cosmos3.convert_checkpoint \
     --src ./logs/<时间戳>-libero_sft_cosmos3_edge/libero_sft_cosmos3_edge/checkpoints/global_step_10000/actor/model_state_dict/full_weights.pt \
     --base-model-path ./assets/Cosmos3-Edge \
     --out ./assets/cosmos3-edge-policy-liberoall-10k

``--src`` 按训练阶段选择：

- **SFT checkpoint**：``.../checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt``。默认导出在线权重；传入 ``--use-ema-weights`` 可改为导出 SFT EMA 权重。
- **Diffusion-NFT checkpoint**：``.../checkpoints/global_step_<N>/actor/nft_rollout_state.pt``\ （rollout 使用的滞后 NFT EMA 权重）或 ``.../actor/model_state_dict/full_weights.pt``\ （actor 在线权重）。导出这两个文件都不要加 ``--use-ema-weights``。

输出目录 ``<out>/model_diffusers`` 必须尚不存在且位于 ``--base-model-path`` 之外。导出完成后，tokenizer 与 processor 文件已包含在 ``model_diffusers`` 内，评测可直接离线运行。

启动评测
--------

Cosmos3-Edge（LIBERO-Spatial）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

激活 ``.venv-sglang``，在 ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` 中填写本地路径：

.. code-block:: yaml

   rollout:
     model:
       model_path: ./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers
       action_stats_path: ./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

在仓库根目录启动评测（也可在命令行覆盖这两个路径）：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_cosmos3_edge_eval_sglang

Cosmos3-Nano（LIBERO-Spatial）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在 ``evaluations/libero/libero_spatial_cosmos3_eval_sglang.yaml`` 中填写 ``rollout.model.model_path`` 与 ``rollout.model.action_stats_path`` 后启动：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_cosmos3_eval_sglang

.. note::

   如果不用 SGLang，可激活 ``.venv``，在 ``evaluations/libero/libero_spatial_cosmos3_eval_hf.yaml`` 中填写 ``model_path``、``wan_vae_path`` 与 ``action_stats_path``，运行 ``bash evaluations/run_eval.sh libero libero_spatial_cosmos3_eval_hf`` 启动原生 Hugging Face 评测。

评测输出与效果
--------------

查看 ``logs/<时间戳>-<config>/eval_embodiment.log``，确认依次出现以下四个节点：

1. 启动 server：``Launching sglang server (version=..., server_type=embodied): ...``
2. server 就绪：``sglang server ready at http://...``
3. 逐 episode 输出：``[libero eval] task_id=.., trial_id=.., success=..``
4. 汇总表格：输出 ``eval/success_once``、``eval/success_at_end`` 与 ``eval/num_trajectories``\ （完整 LIBERO-Spatial 评测共 500 条轨迹）

如需保存评测视频，在 YAML 中设置 ``env.eval.video_cfg.save_video: true``，视频会写入 ``<log_path>/video/eval``。LIBERO 轨迹计数规则见 :ref:`libero-eval-config`，日志与指标格式见 :doc:`../reference/results`。

相关参数说明
------------

模型、SGLang 并行度与 LIBERO 评测常用配置项：

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 参数
     - 说明
   * - ``rollout.model.model_path``
     - 导出的 ``model_diffusers`` 目录（须包含 ``model_index.json``）。
   * - ``rollout.model.action_stats_path``
     - 与训练一致的 quantile 归一化统计文件（``*_rot6d.json``）。
   * - ``rollout.model.action_normalization``
     - 动作归一化方式（``quantile_rot``），须与训练一致。
   * - ``rollout.model.num_action_chunks``
     - 单次推理返回的动作步数（16）；``env.eval.max_steps_per_rollout_epoch`` 必须是这个值的整数倍。
   * - ``rollout.model.num_inference_steps`` / ``num_frames`` / ``size``
     - 扩散去噪步数与输入视频尺寸，须与训练一致。
   * - ``rollout.sglang.server.dp_size`` / ``tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
     - 单实例并行度（支持 DP、TP、SP 与 CFG 并行）。省略 ``rollout.sglang.server.num_gpus``，RLinf 会按 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导每个 server 占用的 GPU 数，并在 rollout GPU 上自动切分实例。
   * - ``rollout.sglang.server.attention_backend``
     - 推理注意力后端（示例默认为 ``FA``；机器未装 FlashAttention 时改为 ``TORCH_SDPA``）。
   * - ``rollout.sglang.server.batching_max_size``
     - 单次批量推理中，最多将多少个相同任务指令的并行环境合并为一个请求（示例默认为 8）。
   * - ``rollout.sglang.http_timeout_s``
     - 单次 HTTP 请求超时秒数，建议设为 ``600``。
   * - ``env.eval.total_num_envs``
     - 全部 worker 上的并行 LIBERO 环境总数。

常见问题与注意事项
------------------

Cosmos3 SGLang 评测常见报错与处理方式：

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 现象
     - 处理
   * - SGLang 找不到模型组件
     - 确认 ``rollout.model.model_path`` 指向包含 ``model_index.json`` 的 ``model_diffusers`` 目录。
   * - 动作异常或成功率接近 0
     - 核对 ``action_normalization``、``action_stats_path``、``num_inference_steps``、``num_frames`` 与 ``size`` 是否与训练一致。
   * - 首批请求 HTTP 超时
     - 调大 ``rollout.sglang.http_timeout_s`` 与 ``rollout.sglang.http_max_retries``。
   * - 本地请求被代理拦截
     - 启动前导出 ``NO_PROXY=127.0.0.1,localhost``。
   * - LIBERO 渲染报错
     - ``run_eval.sh`` 默认使用 EGL；无 EGL 的机器请导出 ``MUJOCO_GL=osmesa`` 与 ``PYOPENGL_PLATFORM=osmesa``。
   * - 异常退出后 GPU 未释放
     - 运行 ``ray stop --force``，确认 ``nvidia-smi`` 中无残留 rollout worker 或 server 进程。

相关文档
~~~~~~~~

- :doc:`Cosmos3 监督微调与 NFT 训练 </rst_source/examples/embodied/sft_cosmos3>`：在评测前完成 Cosmos3 SFT 与 Diffusion-NFT 训练。
- :doc:`LIBERO 评测指南 </rst_source/evaluations/guides/libero>`：查看完整测试集覆盖规则以及 LIBERO-PRO / LIBERO-PLUS 评测方式。
- :doc:`评测配置参考 </rst_source/evaluations/reference/configuration>`：查看 ``env.eval`` 与评测通用配置字段。
- :doc:`评测结果与日志 </rst_source/evaluations/reference/results>`：了解日志结构、汇总指标与视频输出。
- :doc:`Worker Placement 策略 </rst_source/concepts/placement>`：配置 env 与 rollout worker 的 GPU 分配方式。
