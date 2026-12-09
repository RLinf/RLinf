具身 Rollout 模型（SGLang）
===========================

将已适配 SGLang Diffusion 的具身 policy 接入 RLinf 的评测与 RL rollout 流程。完成注册后，``SGLangWorker`` 在每个 GPU 组上拉起一个 SGLang server 子进程，``SessionServerWorker`` 在 CPU 侧运行你的 SGLang 适配器，通过 Ray channel 与 env worker 交换观测和动作块，并通过 HTTP 向 SGLang server 转发推理请求，不在 session server 中加载模型权重。

全文分为两部分：

- 第一部分介绍整体架构、接口契约以及接入任意新模型的步骤。
- 第二部分以仓内已实现的 Cosmos3 与 DreamZero 为例，对照说明代码与 YAML 配置。

.. note::

   本文面向 **SGLang rollout 后端**\ （涵盖评测与 RL rollout）。如需接入 FSDP actor 或 SFT 模型，见 :doc:`使用 FSDP 添加新模型 <new_model_fsdp>` 与 :doc:`添加新的 SFT 模型 <new_model_sft>`。

接入速览
--------

.. list-table::
   :header-rows: 1
   :widths: 20 36 44

   * - 步骤
     - 文件或扩展点
     - 修改内容
   * - 1. 确认 server
     - 目标 SGLang 版本
     - 确认 ``sglang serve`` 可加载目标 pipeline 并提供动作 HTTP 路由。
   * - 2. 注册模型
     - ``rlinf/config.py``
     - 注册 ``SupportedModel`` 并加入 ``EMBODIED_MODEL``。
   * - 3. 实现适配器
     - ``rlinf/models/embodiment/your_model/sglang_adapter.py``
     - 继承 ``SGLangEmbodiedAdapter``，实现 ``encode_request`` 与 ``decode_response``。
   * - 4. 注册适配器
     - ``rlinf/models/embodiment/sglang_adapter.py`` 或 ``RLINF_EXT_MODULE``
     - 用 ``register_sglang_adapter`` 注册延迟构建函数。
   * - 5. 编写 YAML
     - ``examples/embodiment/config/model/`` 与 ``evaluations/<benchmark>/``
     - 设置 ``rollout.rollout_backend: sglang``、``serving_mode: embodied``、``backend_type: server`` 与 ``session_server.enable: true``。
   * - 6. 本地验证
     - 本地 CPU 脚本与小规模评测
     - 在 CPU 上检查注册、编码与解码，再运行小规模 GPU 评测。

第一部分：适配新模型
--------------------

整体架构
~~~~~~~~

SGLang rollout 后端将集群调度与模型变换拆分为四层：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 组件
     - 职责
   * - ``EmbodiedComponentPlacement``
     - 按 SGLang server 实例划分 rollout GPU，每个实例对应一个 worker，单实例卡数由 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导。
   * - ``SGLangWorker``
     - 通过 ``SGLangServerBackend`` 在 GPU 组上拉起 SGLang server 子进程，负责 RL 权重同步与显存 offload/reload。
   * - ``SessionServerWorker``
     - 在 CPU 上运行 SGLang 适配器，与 env worker 交换观测和动作，向 SGLang server 池（或 router）发送 HTTP 请求，并将 RL 轨迹发给 actor。
   * - ``SGLangEmbodiedAdapter`` 子类
     - 存放纯模型逻辑：观测编码、响应解码、可选按 prompt 分组，以及可选的 RL 权重映射钩子。

``rollout.sglang.server`` 下的参数直接传给 SGLang server 进程，``rollout.model.model_type`` 决定加载哪个 SGLang 适配器：

.. code-block:: text

   rollout.model.model_type: "your_model"
     -> SessionServerWorker (EmbodiedEntry) -> YourSGLangAdapter(cfg, rank)
        1. encode_request(env_obs, mode, context) -> (payload, state)
        2. POST endpoint_spec(mode).path          -> SGLangRouterWorker / SGLangWorker 池
        3. decode_response(resp, state, mode)     -> (actions [N, H, D], info)

适配步骤
~~~~~~~~

步骤一：确认 SGLang Server 接口
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

编写 RLinf 代码前，先确认所用 SGLang 版本已具备以下能力：

1. ``sglang serve`` 能加载目标模型的 Diffusion pipeline 与 checkpoint 目录。
2. SGLang server 提供动作 HTTP 路由（例如 ``POST /v1/actions/generations``），接收批量观测并返回批量动作。
3. 请求与响应格式固定，覆盖模型所需的图像、文本、状态与可选缓存字段。

.. warning::

   RLinf 侧的 SGLang 适配器只负责编码请求、解码响应与映射权重。模型 pipeline、动作路由与 server 参数须已在所用 SGLang 版本中实现。

步骤二：注册模型类型
^^^^^^^^^^^^^^^^^^^^

在 ``rlinf/config.py`` 中注册小写模型名称，并将其加入 ``EMBODIED_MODEL`` 以通过配置校验：

.. code-block:: python

   SupportedModel.YOUR_MODEL = SupportedModel.register("your_model", force=True)

   EMBODIED_MODEL = {
       # ...
       SupportedModel.YOUR_MODEL,
   }

``SupportedModel.register``、``register_sglang_adapter`` 与 ``rollout.model.model_type`` 须使用完全相同的名称。

步骤三：实现 SGLang 适配器
^^^^^^^^^^^^^^^^^^^^^^^^^^

新建 ``rlinf/models/embodiment/your_model/sglang_adapter.py``，继承 ``rlinf/models/embodiment/sglang_adapter.py`` 中的 ``SGLangEmbodiedAdapter``：

.. code-block:: python

   from typing import Any, Literal, Optional

   import torch
   from omegaconf import DictConfig

   from rlinf.models.embodiment.sglang_adapter import (
       EndpointSpec,
       RequestContext,
       SGLangEmbodiedAdapter,
   )


   class YourSGLangAdapter(SGLangEmbodiedAdapter):
       eval_endpoint = EndpointSpec(
           path="/v1/actions/generations",
           request_msgpack=True,
           response_msgpack=False,
       )
       supports_router = True
       supports_training = False

       def __init__(self, cfg: DictConfig, rank: int):
           self.cfg_rollout = cfg.rollout
           self.model_cfg = cfg.rollout.model
           self.rank = rank
           # 只初始化轻量数据变换，模型权重由 sglang serve 加载。

       def encode_request(
           self,
           env_obs: dict[str, Any],
           mode: Literal["train", "eval"] = "eval",
           context: Optional[RequestContext] = None,
       ) -> tuple[dict[str, Any], Any]:
           payload = {
               "model": self.model_cfg.model_path,
               "input": {
                   "prompt": list(env_obs["task_descriptions"]),
                   "images": env_obs["main_images"],
               },
           }
           state = {"batch_size": len(env_obs["task_descriptions"])}
           return payload, state

       def decode_response(
           self,
           response: Any,
           state: Any,
           mode: Literal["train", "eval"] = "eval",
       ) -> tuple[torch.Tensor, dict[str, Any]]:
           raw_actions = response["data"][0]["action"]["values"]
           actions = torch.as_tensor(raw_actions, dtype=torch.float32)
           return actions, {}

HTTP 收发与重试由 ``SessionServerWorker`` 统一管理。按需实现以下钩子即可：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 钩子或属性
     - 契约说明
   * - ``__init__(cfg, rank)``
     - 只初始化轻量数据变换与动作统计文件；模型权重由 ``sglang serve`` 加载。
   * - ``eval_endpoint`` / ``train_endpoint``
     - ``EndpointSpec``，声明路由路径与 msgpack 编解码（默认：评测 ``/v1/actions/generations`` 使用 ``request_msgpack=True, response_msgpack=False``；训练 ``/rollout/generate`` 使用 ``request_msgpack=False, response_msgpack=True``）。
   * - ``supports_router``
     - 如果 SGLang 适配器依赖单 server 会话缓存，设为 ``False``。
   * - ``request_groups(env_obs)``
     - 可选方法；如果 server 需要按 prompt 或批量上限拆分并行环境，返回分组索引列表。
   * - ``prepare_request_context(env_obs, context)``
     - 可选钩子；在事件循环中填充 ``RequestContext``，再交由工作线程编码请求。
   * - ``encode_request(env_obs, mode, context)``
     - 返回 ``(payload, state)``，其中 ``state`` 原样传给 ``decode_response``。
   * - ``decode_response(response, state, mode)``
     - 返回 ``(actions, info)``，其中 ``actions`` 形状须为 ``[N, num_action_chunks, action_dim]``。
   * - ``supports_training`` / ``validate_training``
     - 支持 RL rollout 时设为 ``True`` 并处理 ``mode="train"``；按需覆写 ``validate_training`` 校验 RL 配置。
   * - ``map_weight_name`` / ``create_weight_target``
     - 映射 actor 参数键名并返回 ``SGLangWeightTarget``，供在线 RL 权重同步或 ``runner.ckpt_path`` 加载。

步骤四：注册适配器
^^^^^^^^^^^^^^^^^^

仓内模型在 ``rlinf/models/embodiment/sglang_adapter.py`` 的 ``_register_builtin_sglang_adapters()`` 中注册延迟构建函数，让重依赖只在命中对应 ``model_type`` 时导入：

.. code-block:: python

   # rlinf/models/embodiment/sglang_adapter.py
   def _register_builtin_sglang_adapters() -> None:
       def _build_your_model():
           from rlinf.models.embodiment.your_model.sglang_adapter import (
               YourSGLangAdapter,
           )

           return YourSGLangAdapter

       register_sglang_adapter(
           SupportedModel.YOUR_MODEL.value,
           _build_your_model,
           force=True,
       )

仓外扩展可在外部模块中提供 ``register()`` 函数，并导出 ``RLINF_EXT_MODULE``，让每个 worker 启动时自动注册模型与 SGLang 适配器：

.. code-block:: python

   # my_embodied_ext.py
   from rlinf.config import EMBODIED_MODEL, SupportedModel
   from rlinf.models.embodiment.sglang_adapter import register_sglang_adapter


   def _build_your_model():
       from my_pkg.sglang_adapter import YourSGLangAdapter

       return YourSGLangAdapter


   def register() -> None:
       SupportedModel.YOUR_MODEL = SupportedModel.register("your_model", force=True)
       EMBODIED_MODEL.add(SupportedModel.YOUR_MODEL)
       register_sglang_adapter("your_model", _build_your_model, force=True)

.. code-block:: bash

   export PYTHONPATH="<ext_dir>:$PYTHONPATH"
   export RLINF_EXT_MODULE=my_embodied_ext

步骤五：添加模型与 Rollout 配置
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

将固定模型参数写入 ``examples/embodiment/config/model/your_model.yaml``，再在评测或 RL 配置中引用：

.. code-block:: yaml

   runner:
     task_type: embodied_eval   # RL 训练使用 embodied
     only_eval: true            # RL 训练设为 false

   rollout:
     rollout_backend: sglang
     pipeline_stage_num: 1
     router:
       enable: false
       group_name: SGLangRouterGroup
       policy: round_robin
       request_timeout_secs: 600
       disable_retries: true
       disable_health_check: true
     sglang:
       serving_mode: embodied
       backend_type: server
       launch_server: true
       seed: 1140
       server:
         model_path: ${rollout.model.model_path}
         backend: sglang
         pipeline_class_name: YourDiffusersPipeline
         tp_size: 1
         dp_size: 1
         sp_degree: 1
         cfg_parallel_degree: 1
         attention_backend: TORCH_SDPA
         pipeline_config:
           default_num_inference_steps: 16
     model:
       model_type: your_model
       model_path: ./assets/your-model-diffusers
       num_action_chunks: 16
       action_dim: 7

   session_server:
     enable: true
     transport: channel
     generate_timeout_s: 600
     http_max_retries: 5        # RL 训练须设为 0
     http_retry_backoff_s: 1.0

必填配置约束如下：

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 配置项
     - 约束说明
   * - ``rollout.sglang.backend_type`` / ``launch_server``
     - 设为 ``backend_type: server`` 与 ``launch_server: true``。
   * - ``rollout.sglang.server.num_gpus``
     - 省略即可；``EmbodiedComponentPlacement`` 按 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导每个 server 的 GPU 数。
   * - ``host``、``port``、``master_port``、``scheduler_port``、``scheduler_ports``
     - 省略这些字段；``SGLangServerBackend`` 为每个 worker 动态分配空闲端口。
   * - ``env.eval.max_steps_per_rollout_epoch``
     - 须能被 ``rollout.model.num_action_chunks`` 整除。
   * - ``rollout.router.enable``
     - 仅在 ``supports_router = True`` 且 router 转发对应端点路径时开启。
   * - ``session_server.http_max_retries``
     - RL 训练保持为 ``0``，避免请求重试时重新采样动作。
   * - Server 与 RL 限制
     - 单个 SGLang server 不跨节点（``nnodes = 1``）。RL 训练要求 ``cfg_parallel_degree: 1``、``rollout.enable_cuda_graph: false`` 与 ``runner.enable_decoupled_mode: false``。
   * - ``weight_syncer/patch_syncer``
     - 要求 ``tp_size: 1``、未量化且常驻显存的权重（关闭 CPU 与逐层 offload）、``init_sync.enabled: true`` 且 ``prefixes: null``。省略 ``weight_syncer`` 即可回退全量同步。

步骤六：本地验证与联调
^^^^^^^^^^^^^^^^^^^^^^

拉起 GPU server 之前，先在 CPU 上用模拟响应验证注册、请求编码与响应解码：

.. code-block:: python

   import numpy as np
   import torch
   from omegaconf import OmegaConf

   from rlinf.models.embodiment.sglang_adapter import (
       SGLangEmbodiedAdapter,
       get_sglang_adapter_cls,
       register_sglang_adapter,
   )


   class DemoAdapter(SGLangEmbodiedAdapter):
       def __init__(self, cfg, rank):
           self.model_cfg = cfg.rollout.model

       def encode_request(self, env_obs, mode="eval", context=None):
           return {"input": {"prompt": list(env_obs["task_descriptions"])}}, None

       def decode_response(self, response, state, mode="eval"):
           actions = torch.as_tensor(
               response["data"][0]["action"]["values"], dtype=torch.float32
           )
           return actions, {}


   register_sglang_adapter("demo_embodied", lambda: DemoAdapter, force=True)
   adapter = get_sglang_adapter_cls("demo_embodied")(
       OmegaConf.create({"rollout": {"model": {"model_type": "demo_embodied"}}}), rank=0
   )
   obs = {"task_descriptions": ["pick up cup", "place cup"]}
   payload, state = adapter.encode_request(obs, mode="eval")
   batch = len(payload["input"]["prompt"])
   stub_response = {
       "data": [{"action": {"values": np.zeros((batch, 16, 7), dtype=np.float32)}}]
   }
   actions, info = adapter.decode_response(stub_response, state, mode="eval")
   assert actions.shape == (2, 16, 7)

通过后，在 ``evaluations/libero/your_model_eval_sglang.yaml`` 中填写本地权重路径：

.. code-block:: yaml

   rollout:
     model:
       model_path: ./assets/your-model-diffusers

再启动评测：

.. code-block:: bash

   bash evaluations/run_eval.sh libero your_model_eval_sglang

第二部分：Cosmos3 与 DreamZero 示例
-----------------------------------

RLinf 内置了两套 SGLang 适配器，覆盖评测与 RL rollout：

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - 文件
     - 作用
   * - ``rlinf/config.py``
     - 在 ``SupportedModel`` 与 ``EMBODIED_MODEL`` 中注册 ``cosmos3`` 和 ``dreamzero``。
   * - ``rlinf/models/embodiment/cosmos3/sglang_adapter.py``
     - ``Cosmos3SGLangAdapter``，覆盖评测与 Diffusion-NFT RL rollout。
   * - ``rlinf/models/embodiment/dreamzero/sglang_adapter.py``
     - ``DreamZeroSGLangAdapter``，覆盖带单实例会话缓存的评测。
   * - ``rlinf/models/embodiment/sglang_adapter.py``
     - 注册表（``register_sglang_adapter`` / ``get_sglang_adapter_cls``），按需注册两套适配器。
   * - ``examples/embodiment/config/model/cosmos3.yaml``\ （及 ``cosmos3_edge.yaml``、``cosmos3_nano.yaml``）
     - Cosmos3 公共默认值与 Edge / Nano 模型配置。
   * - ``examples/embodiment/config/model/dreamzero_5b.yaml``
     - DreamZero WAN2.2-5B 模型配置。
   * - ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` 与 ``evaluations/libero/libero_spatial_cosmos3_nano_eval_sglang.yaml``
     - Cosmos3-Edge 与 Cosmos3-Nano 的 LIBERO-Spatial SGLang 评测配置。
   * - ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml``
     - Cosmos3-Edge 的 SGLang Diffusion-NFT RL 训练配置（含 ``patch_syncer``）。
   * - ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``
     - DreamZero WAN2.2-5B 的 LIBERO-Spatial SGLang 评测配置。

代码适配
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 适配器
     - 评测路径
     - RL Rollout 与权重同步
   * - ``Cosmos3SGLangAdapter``
     - 开启路由（``supports_router = True``），覆写 ``request_groups`` 按 prompt 和 ``batching_max_size`` 合批并行环境，并用动作统计文件将 10 维 rot6d 预测转为 7 维 LIBERO 动作。
     - 开启 RL rollout（``supports_training = True``）经 ``/rollout/generate`` 采样，并通过 ``map_weight_name`` 与 ``create_weight_target`` 返回 ``SGLangWeightTarget`` 支持在线权重同步。
   * - ``DreamZeroSGLangAdapter``
     - 关闭路由（``supports_router = False``），让每个 server 在回合内保持各槽位 KV 缓存，经 msgpack 请求 ``/v1/actions/generations``，并在 CPU 侧按 ``metadata_json_path`` 做归一化。
     - 仅支持评测（``supports_training = False``）。

YAML 配置
~~~~~~~~~

两套模型均遵循步骤五中的 server 与 session server 配置约束，并省略 ``rollout.sglang.server.num_gpus``：

- **Cosmos3 评测与 RL**：将模型路径指向导出的 ``model_diffusers`` 目录，动作统计文件指向 ``libero_native_frame_wise_relative_rot6d.json``。在 ``libero_spatial_nft_cosmos3_edge_sglang.yaml`` 中，``weight_syncer/patch_syncer`` 在第 0 步后按增量同步权重，同时保持 ``session_server.http_max_retries: 0``。
- **DreamZero 评测**：将模型路径指向 ``RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers``\ （内含 ``experiment_cfg/metadata.json``），并按显存与卡数调整 ``tp_size``、``sp_degree`` 或 ``cfg_parallel_degree``。

运行评测与 RL 训练
~~~~~~~~~~~~~~~~~~

完整安装步骤、启动命令与实测结果见：

- Cosmos3 评测：:doc:`../evaluations/guides/cosmos3_sglang`
- Cosmos3 Diffusion-NFT 训练：:ref:`LIBERO-Spatial（Cosmos3-Edge） <diffusion-nft-cosmos3>`
- DreamZero 评测：:doc:`../evaluations/guides/dreamzero_sglang`

常见问题
--------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 现象
     - 处理
   * - Rollout worker 不是 ``SGLangWorker``
     - 确认同时设置了 ``rollout.rollout_backend: sglang`` 与 ``rollout.sglang.serving_mode: embodied``。
   * - 报 ``no sglang adapter registered``
     - 确认 ``SupportedModel.register``、``register_sglang_adapter`` 与 ``rollout.model.model_type`` 名称一致（仓外适配器需导出 ``RLINF_EXT_MODULE``）。
   * - Server 启动失败或 ``/health`` 超时
     - 查看 ``SGLangServerBackend`` 启动日志，确认所用 SGLang 包含目标 pipeline 与路由，确认 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 整除 rollout GPU 数，并预留首次编译时间。
   * - 本地 HTTP 请求误走代理
     - 启动前导出 ``NO_PROXY=127.0.0.1,localhost``。
   * - 动作维度或尺度异常
     - 核对 server 输出维度、``num_action_chunks``、动作统计文件 / ``metadata.json`` 以及图像尺寸是否与训练一致。
   * - Session server 显存占用异常
     - 确认 SGLang 适配器没有导入或加载模型权重，模型只由 ``sglang serve`` 加载。

相关文档
--------

- :doc:`使用 FSDP 添加新模型 <new_model_fsdp>`：为 RL 训练添加 FSDP actor policy。
- :doc:`添加新的 SFT 模型 <new_model_sft>`：添加 SFT 模型与数据加载器。
- :doc:`Worker Placement 策略 <../concepts/placement>`：配置 env、rollout 与 actor worker 的 GPU 分配。
