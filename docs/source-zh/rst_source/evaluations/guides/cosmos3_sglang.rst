Cosmos3 SGLang 评测
===================

概览
----

使用 SGLang rollout 后端在 LIBERO-Spatial 上评测导出的 Cosmos3-Edge 或 Cosmos3-Nano ``model_diffusers`` 目录（``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` 与 ``evaluations/libero/libero_spatial_cosmos3_nano_eval_sglang.yaml``），或使用 Hugging Face rollout 后端评测 Cosmos3-Nano（``evaluations/libero/libero_spatial_cosmos3_nano_eval_hf.yaml``）。使用 SGLang 后端时，RLinf 会按并行度在 rollout GPU 上自动拉起 SGLang server 并合并相同任务指令的并行环境；使用 Hugging Face 后端时直接在 rollout worker 进程内推理，两者均返回 7 维 LIBERO 动作块。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 评测基准
      :text-align: center

      LIBERO-Spatial（``libero``）

   .. grid-item-card:: 支持模型
      :text-align: center

      Cosmos3-Edge · Cosmos3-Nano

   .. grid-item-card:: 配置目录
      :text-align: center

      ``evaluations/libero/``

   .. grid-item-card:: 关联训练
      :text-align: center

      :doc:`Cosmos3 SFT <../../examples/embodied/sft_cosmos3>` · :ref:`Diffusion-NFT <diffusion-nft-cosmos3>` · :ref:`DiffusionART <diffusion-art-cosmos3>`

安装与运行
----------

评测需要 4–8 张 NVIDIA A800 / A100 80 GB GPU 以及导出的 ``model_diffusers`` 目录（见 :ref:`导出 Checkpoint <cosmos3-checkpoint-conversion>`）；Hugging Face Tab 还需准备本地 ``Wan2.2_VAE.pth`` 权重文件。导出时已将 tokenizer 与 processor 复制到该目录内，本地资源就绪后即可离线运行评测。CLI 安装、国内镜像加速（``--use-mirror``、``HF_ENDPOINT``）与 Docker 镜像见 :doc:`安装 </rst_source/start/installation>`。

.. tab-set::

   .. tab-item:: Cosmos3-Edge（SGLang）

      **1. 安装环境**

      创建纯评测 ``.venv-sglang`` 并克隆 ``cosmos-framework`` 获取动作统计文件（如果已在 :ref:`Cosmos3-Edge Diffusion-NFT <cosmos3-sglang-install>` 中建好 ``.venv-sglang``，直接激活即可）：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate
         # 可选：取消下一行注释可跳过下载 Git LFS 演示媒体大文件（assets/、*.mp4、*.png 等，本地仅保留 LFS 指针文件）以加快克隆；评测仅需读取 JSON 动作统计文件，不受影响
         # export GIT_LFS_SKIP_SMUDGE=1
         git clone https://github.com/NVIDIA/cosmos-framework.git ./.venv-sglang/cosmos-framework

      **2. 启动评测**

      在仓库根目录通过 Hydra 命令行参数传入本地路径并启动评测（日志默认写入 ``logs/<timestamp>-libero_spatial_cosmos3_edge_eval_sglang/``）：

      .. code-block:: bash

         rlinf eval libero_spatial_cosmos3_edge_eval_sglang --venv .venv-sglang \
           rollout.model.model_path=./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers \
           rollout.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

   .. tab-item:: Cosmos3-Nano（SGLang）

      **1. 安装环境**

      创建 ``.venv-sglang`` 并克隆 ``cosmos-framework`` 获取动作统计文件（如已建好 ``.venv-sglang``，直接执行 ``source .venv-sglang/bin/activate`` 激活即可）：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate
         # 可选：取消下一行注释可跳过下载 Git LFS 演示媒体大文件（assets/、*.mp4、*.png 等，本地仅保留 LFS 指针文件）以加快克隆；评测仅需读取 JSON 动作统计文件，不受影响
         # export GIT_LFS_SKIP_SMUDGE=1
         git clone https://github.com/NVIDIA/cosmos-framework.git ./.venv-sglang/cosmos-framework

      **2. 启动评测**

      在仓库根目录通过 Hydra 命令行参数传入本地路径并启动评测（日志与视频默认写入 ``logs/<timestamp>-libero_spatial_cosmos3_nano_eval_sglang/``）：

      .. code-block:: bash

         rlinf eval libero_spatial_cosmos3_nano_eval_sglang --venv .venv-sglang \
           rollout.model.model_path=./assets/cosmos3-nano-policy-liberoall-5k/model_diffusers \
           rollout.model.action_stats_path=./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

   .. tab-item:: Cosmos3-Nano（Hugging Face）

      **1. 安装环境**

      安装原生 Hugging Face Cosmos3 环境（如果已在 :doc:`Cosmos3 监督微调 <../../examples/embodied/sft_cosmos3>` 中建好 ``.venv``，直接执行 ``source .venv/bin/activate`` 即可）：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model cosmos3 --env libero && source .venv/bin/activate

      **2. 下载 Wan 2.2 VAE**

      下载 Wan 2.2 VAE 权重文件：

      .. code-block:: bash

         hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
           --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
           --local-dir ./assets/Wan2.2-TI2V-5B

      **3. 启动评测**

      在仓库根目录通过 Hydra 命令行参数传入本地路径并启动评测（日志与视频默认写入 ``logs/<timestamp>-libero_spatial_cosmos3_nano_eval_hf/``）：

      .. code-block:: bash

         rlinf eval libero_spatial_cosmos3_nano_eval_hf \
           rollout.model.model_path=./assets/cosmos3-nano-policy-liberoall-5k/model_diffusers \
           rollout.model.wan_vae_path=./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
           rollout.model.action_stats_path=./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

.. dropdown:: 关键配置

   Cosmos3 LIBERO 评测常用配置项如下：

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - 配置项
        - 说明
      * - ``rollout.model.model_path``
        - 导出的 ``model_diffusers`` 目录（须包含 ``model_index.json``）。
      * - ``rollout.model.action_stats_path``
        - 动作统计文件（``libero_native_frame_wise_relative_rot6d.json``），须与训练一致。
      * - ``rollout.model.action_normalization``
        - 动作归一化方式（``quantile_rot``），须与训练一致。
      * - ``rollout.model.num_action_chunks``
        - 单次请求返回的动作步数（``16``）；``env.eval.max_steps_per_rollout_epoch`` 须能被这个值整除。
      * - ``rollout.model.num_inference_steps`` / ``num_frames`` / ``size``
        - 扩散去噪步数与输入视频尺寸，须与训练一致。
      * - ``rollout.sglang.server.dp_size`` / ``tp_size`` / ``sp_degree`` / ``cfg_parallel_degree``
        - 单实例并行度（SGLang Tab）；RLinf 自动按四者乘积推导每个 server 占用的 GPU 数并在 rollout GPU 上切分实例。
      * - ``rollout.sglang.server.attention_backend``
        - 注意力后端（SGLang Tab；默认为 ``FA``，未安装 FlashAttention 时改为 ``TORCH_SDPA``）。
      * - ``rollout.sglang.server.batching_max_size``
        - 单次请求最多合并多少个相同任务指令的并行环境（SGLang Tab；默认为 ``8``）。
      * - ``rollout.pipeline_stage_num``
        - 重叠环境步进与 rollout 推理的流水线阶段数（Edge SGLang 与 Nano Hugging Face 默认 ``1``，Nano SGLang 默认 ``2``）。
      * - ``session_server.generate_timeout_s``
        - 单次 HTTP 请求超时秒数（SGLang Tab；``600``）。
      * - ``env.eval.total_num_envs``
        - 全部 worker 上的并行环境总数（默认 ``128``）。

评测结果
--------

使用 ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` 在 500 条有序 LIBERO-Spatial 轨迹上实测的独立评测准确率（``eval/success_once``）：

.. list-table::
   :header-rows: 1
   :widths: 34 34 16 16

   * - Checkpoint
     - 配置
     - 轨迹数
     - ``eval/success_once``
   * - Cosmos3-Edge（10k LIBERO-all SFT）
     - ``libero_spatial_cosmos3_edge_eval_sglang``
     - 500
     - 83.4%
   * - Cosmos3-Edge（50 步 Diffusion-NFT EMA）
     - ``libero_spatial_cosmos3_edge_eval_sglang``
     - 500
     - **98.0%**

在 8 张 NVIDIA A800 80 GB GPU 上使用 **Cosmos3-Nano**\ （``libero_spatial_cosmos3_nano_eval_sglang``）运行 500 条 LIBERO-Spatial 轨迹（128 个并行环境）时，SGLang 合批推理与流水线并行的吞吐加速比如下：

.. list-table::
   :header-rows: 1
   :widths: 34 34 32

   * - ``batching_max_size``
     - ``pipeline_stage_num``
     - 相对吞吐
   * - 1
     - 16
     - 1.00×
   * - 2
     - 8
     - 1.73×
   * - 4
     - 4
     - 2.65×
   * - 8
     - 2
     - **3.33×**

将相同任务指令的并行环境合批推理并重叠 CPU 环境步进与 GPU 扩散去噪，评测成功率保持不变；在 32 个并行环境（128 条轨迹）下，``batching_max_size: 8`` 与 ``pipeline_stage_num: 2`` 的相对吞吐为 **1.80×**。

在 YAML 中设置 ``env.eval.video_cfg.save_video: true`` 可将评测视频保存到 ``<log_path>/video/eval``。LIBERO 轨迹计数规则见 :ref:`LIBERO 评测配置 <libero-eval-config>`，指标定义见 :doc:`../reference/results`。

常见问题
--------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - 现象
     - 处理
   * - SGLang 找不到模型组件（SGLang Tab）
     - 确认 ``rollout.model.model_path`` 指向包含 ``model_index.json`` 的 ``model_diffusers`` 目录。
   * - 动作异常或成功率接近 0
     - 核对 ``action_normalization``\ （``quantile_rot``）、``action_stats_path``、``num_inference_steps``、``num_frames`` 与 ``size`` 是否与训练一致（Hugging Face Tab 还需核对 ``wan_vae_path``）。
   * - 首批请求 HTTP 超时（SGLang Tab）
     - 调大 ``session_server.generate_timeout_s`` 与 ``session_server.http_max_retries``。
   * - 本地请求被代理拦截（SGLang Tab）
     - 启动前导出 ``NO_PROXY=127.0.0.1,localhost``。
   * - LIBERO 渲染报错
     - ``rlinf eval`` 默认使用 EGL；无 EGL 时导出 ``MUJOCO_GL=osmesa`` 与 ``PYOPENGL_PLATFORM=osmesa``。
   * - 异常退出后 GPU 未释放
     - 用 ``nvidia-smi`` 检查残留进程；独占机器上执行 ``ray stop`` 清理（共享机器上先执行 ``ray status`` 确认无他人任务，因为 ``ray stop`` 会影响整机）。

相关文档
--------

- :doc:`Cosmos3 监督微调 </rst_source/examples/embodied/sft_cosmos3>`：训练 Cosmos3-Edge 或 Cosmos3-Nano SFT 权重并导出 ``model_diffusers`` 目录。
- :ref:`Cosmos3-Edge Diffusion-NFT 训练 <diffusion-nft-cosmos3>`：使用 SGLang rollout 后端对 Cosmos3-Edge 做 Diffusion-NFT 训练。
- :ref:`Cosmos3-Edge DiffusionART 训练 <diffusion-art-cosmos3>`：使用 SGLang rollout 后端对 Cosmos3-Edge 做 DiffusionART 训练。
- :doc:`LIBERO 评测指南 </rst_source/evaluations/guides/libero>`：LIBERO 测试集覆盖规则以及 LIBERO-PRO / LIBERO-PLUS 评测。
- :doc:`评测配置参考 </rst_source/evaluations/reference/configuration>`：``env.eval`` 字段说明。
- :doc:`评测结果与日志 </rst_source/evaluations/reference/results>`：评测指标定义与视频输出目录说明。
