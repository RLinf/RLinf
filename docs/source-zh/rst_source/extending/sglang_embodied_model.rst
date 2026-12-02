为 SGLang 适配具身模型
======================

将已适配 SGLang Diffusion 的具身 policy 接入 RLinf 的评测与 RL rollout 流程。完成注册后，``SGLangEmbodiedWorker`` 在分配的 GPU 组上拉起并托管对应的 server 子进程，``EmbodiedSessionServerWorker`` 在 CPU 侧加载适配器，通过 HTTP 发送批量观测并返回环境可直接执行的动作块，不在 session server 内加载模型权重。

.. note::

   本文面向 **SGLang 具身 rollout** 路径（涵盖评测与 RL rollout）。如需注册 FSDP actor 或 SFT 模型，见 :doc:`添加新的 FSDP 模型 <new_model_fsdp>` 与 :doc:`添加新的 SFT 模型 <new_model_sft>`。

适配要点一览
------------

接入 SGLang 具身 rollout 涉及的文件与扩展点：

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - 步骤
     - 文件或扩展点
     - 作用
   * - 注册模型类型
     - ``rlinf/config.py``\ （``SupportedModel``、``EMBODIED_MODEL``）
     - 让配置校验识别 ``rollout.model.model_type``。
   * - 实现适配器
     - ``rlinf/models/embodiment/<model>/sglang_adapter.py``
     - 继承 ``SGLangEmbodiedAdapter``，负责请求组装与响应解析。
   * - 注册适配器
     - ``rlinf/models/embodiment/sglang_adapter.py`` 或 ``RLINF_EXT_MODULE``
     - 通过 ``register_sglang_adapter`` 注册延迟构建函数。
   * - 编写配置
     - ``examples/embodiment/config/model/`` 与 ``evaluations/<benchmark>/``
     - 声明模型维度、server 参数与 rollout 参数。
   * - 本地验证
     - 本地 CPU 验证脚本
     - 在 CPU 上验证注册、请求编码与响应解码。

整体架构
--------

SGLang 具身 rollout 将通用调度与模型特定变换拆分为四层：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 组件
     - 职责
   * - ``EmbodiedComponentPlacement``
     - 将 rollout GPU 按 server 实例分组，每个实例对应一个 worker 进程，单实例卡数由 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导。
   * - ``SGLangEmbodiedWorker``
     - 在 GPU 组上拉起并托管专属 server 子进程，负责权重同步与显存 offload/reload 控制。
   * - ``EmbodiedSessionServerWorker``
     - 运行在 CPU 上，加载适配器插件，与 ``EnvWorker`` 交换观测和动作，向 ``SGLangRouterWorker`` 或后端 server 池发 HTTP 请求，并将训练轨迹写入 ``actor_channel``。
   * - ``SGLangEmbodiedAdapter`` 子类
     - 实现模型相关的观测编码、请求组装、动作解码及可选的 RL 权重同步钩子。

``rollout.sglang.server`` 中的参数直接透传给 SGLang server，``rollout.model.model_type`` 决定加载哪个适配器：

.. code-block:: text

   rollout.model.model_type: "<your_model>"
     └─► EmbodiedSessionServerWorker → YourSGLangAdapter(cfg, rank)
           ├── build_request(env_obs, mode)   → (payload, state)
           ├── POST action_path (或 rollout_path) → Router / SGLangEmbodiedWorker 池
           └── parse_response(resp, state)    → (actions [N, H, D], info)

前置条件
--------

编写 RLinf 代码前，先确认所用 SGLang 版本已具备以下能力：

1. ``sglang serve`` 能够加载目标模型的 Diffusion pipeline 与 checkpoint 布局。
2. SGLang Server 提供对应的动作接口（例如 ``POST /v1/actions/generations``），接收批量观测并返回批量动作。
3. 请求与响应格式已固定，能覆盖模型所需的图像、文本、状态和可选缓存字段。

.. warning::

   RLinf 侧适配器只负责组装请求、解析响应与映射权重。模型 pipeline、动作路由和 ``sglang serve`` 参数须已在所用 SGLang 版本中实现。

步骤 1：注册模型类型
--------------------

在 ``rlinf/config.py`` 中注册模型名称并将其加入 ``EMBODIED_MODEL``，使具身配置校验通过：

.. code-block:: python

   SupportedModel.YOUR_MODEL = SupportedModel.register("your_model", force=True)

   EMBODIED_MODEL = {
       # ...
       SupportedModel.YOUR_MODEL,
   }

``SupportedModel.register``、``register_sglang_adapter`` 与 YAML 中的 ``rollout.model.model_type`` 须使用相同的小写名称。

步骤 2：实现 ``SGLangEmbodiedAdapter``
--------------------------------------

在模型目录下新建 ``rlinf/models/embodiment/<your_model>/sglang_adapter.py``，继承 ``rlinf/models/embodiment/sglang_adapter.py`` 中的 ``SGLangEmbodiedAdapter``：

.. code-block:: python

   from typing import Any

   import torch
   from omegaconf import DictConfig

   from rlinf.models.embodiment.sglang_adapter import SGLangEmbodiedAdapter


   class YourSGLangAdapter(SGLangEmbodiedAdapter):
       action_path = "/v1/actions/generations"
       supports_router = True
       supports_training = False

       def __init__(self, cfg: DictConfig, rank: int):
           self.cfg_rollout = cfg.rollout
           self.model_cfg = cfg.rollout.model
           self.rank = rank
           # 仅初始化轻量数据变换，不要在此加载模型权重。

       def build_request(
           self, env_obs: dict[str, Any], mode: str = "eval"
       ) -> tuple[dict[str, Any], Any]:
           # 将图像编码为 action_path 接口期望的传输格式
           # （action_request_msgpack 默认为 True，可直接传 PNG/JPEG 字节或 numpy 数组）。
           payload = {
               "model": self.model_cfg.model_path,
               "input": {
                   "prompt": list(env_obs["task_descriptions"]),
                   "images": env_obs["main_images"],
               },
           }
           state = {"batch_size": len(env_obs["task_descriptions"])}
           return payload, state

       def parse_response(
           self, response: Any, state: Any
       ) -> tuple[torch.Tensor, dict[str, Any]]:
           raw_actions = response["data"][0]["action"]["values"]
           actions = torch.as_tensor(raw_actions, dtype=torch.float32)
           return actions, {}

HTTP 收发由 ``SGLangEmbodiedAdapter`` 基类借助 worker 的客户端统一完成。模型子类只需实现以下钩子：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 钩子或属性
     - 契约说明
   * - ``__init__(cfg, rank)``
     - 仅初始化轻量数据变换与统计量；模型权重只由 ``sglang serve`` 子进程加载。
   * - ``action_path`` / ``rollout_path``
     - 评测动作路由（默认 ``/v1/actions/generations``）与 RL rollout 路由（默认 ``/rollout/generate``）。
   * - ``action_request_msgpack`` / ``action_response_msgpack`` / ``rollout_request_msgpack`` / ``rollout_response_msgpack``
     - 控制各路由使用 msgpack 还是 JSON 序列化（默认：action 请求 ``True``、action 响应 ``False``、rollout 请求 ``False``、rollout 响应 ``True``），避免图像与张量数组展开为大列表。
   * - ``supports_router``
     - 如果适配器依赖单 server 会话缓存（如 ``DreamZeroSGLangAdapter``），设为 ``False``。
   * - ``request_groups(env_obs)``
     - 可选方法；如果 server 需要按 prompt 或批量上限拆分环境，返回分组索引列表。
   * - ``build_request(env_obs, mode)``
     - 将 ``env_obs`` 转为 ``(payload, state)``，其中 ``state`` 原样传给 ``parse_response``。
   * - ``parse_response(response, state)``
     - 返回 ``(actions, info)``，其中 ``actions`` 形状须为 ``[N, num_action_chunks, action_dim]``。
   * - ``prepare_request_context`` / ``build_request_with_context``
     - 可选拆分：在事件循环中生成确定性分组上下文，再在工作线程中编码请求。
   * - ``supports_training`` / ``parse_rollout_response``
     - 设为 ``True``，在 ``build_request`` 中处理 ``mode="train"``，并实现 ``validate_training`` 与训练响应解析（参考 ``Cosmos3SGLangAdapter``）。
   * - ``map_weight_name`` / ``create_weight_target``
     - 映射 actor 权重键并返回 ``SGLangWeightTarget``，供 server 侧在线权重同步或 ``runner.ckpt_path`` 加载。

步骤 3：注册适配器
------------------

仓内注册
~~~~~~~~

在 ``rlinf/models/embodiment/sglang_adapter.py`` 的 ``_register_builtin_sglang_adapters()`` 中注册延迟构建函数，让重依赖仅在命中该 ``model_type`` 时才导入：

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

仓外扩展注册（``RLINF_EXT_MODULE``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

如果将 RLinf 作为第三方依赖使用，可把注册逻辑放进外部模块的 ``register()`` 函数，并通过 ``RLINF_EXT_MODULE`` 注入。每个 worker 启动时会导入该模块并调用 ``register()``，同时把模型导入延迟到构建函数内：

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

步骤 4：编写模型与 Rollout 配置
-------------------------------

将固定模型参数放在 ``examples/embodiment/config/model/<your_model>.yaml``，再在 ``evaluations/<benchmark>/<your_model>_eval_sglang.yaml`` 中组合使用：

.. code-block:: yaml

   runner:
     task_type: embodied_eval   # RL 训练使用 embodied
     only_eval: true            # RL 训练设为 false

   rollout:
     rollout_backend: sglang
     pipeline_stage_num: 1
     sglang:
       serving_mode: embodied
       backend_type: server
       launch_server: true
       launch_router: false
       http_timeout_s: 600
       http_max_retries: 5
       http_retry_backoff_s: 1.0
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

配置约束如下：

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 配置项
     - 约束说明
   * - ``rollout.sglang.backend_type`` / ``launch_server``
     - 具身 SGLang 必须配置 ``backend_type: server`` 与 ``launch_server: true``。
   * - ``rollout.sglang.server.num_gpus``
     - 省略该字段。``EmbodiedComponentPlacement`` 会按 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导每个 server 占用的 GPU 数，并为每个实例分配一个 worker。
   * - ``host``、``port``、``master_port``、``scheduler_port``、``scheduler_ports``
     - 不要在 YAML 中手写。``SGLangServerBackend`` 通过 worker 的端口锁动态分配空闲端口，避免多卡并发冲突。
   * - ``env.eval.max_steps_per_rollout_epoch``
     - 须能被 ``rollout.model.num_action_chunks`` 整除。
   * - ``rollout.sglang.launch_router``
     - 仅在适配器支持路由且 router 转发 ``action_path``\ （以及 RL 时的 ``rollout_path``）时开启；多 rollout worker 下不可与 ``rollout.enable_offload: true`` 同时开启。
   * - ``rollout.sglang.http_max_retries``
     - RL 训练须保持为 ``0``，避免请求重试时重新采样动作。
   * - Server 与 RL 约束
     - 单个 server 实例部署在单节点内（``nnodes = 1``）。RL 训练要求 ``cfg_parallel_degree: 1``、``rollout.enable_cuda_graph: false`` 与 ``runner.enable_decoupled_mode: false``。
   * - 增量权重同步约束
     - 启用 ``weight_syncer/patch_syncer`` 要求 ``tp_size: 1``、未量化且常驻显存的权重（关闭 DiT CPU 与逐层 offload），以及 ``init_sync.enabled: true`` 和 ``prefixes: null``；省略 ``weight_syncer`` 即可回退全量同步。

仓内参考实现
------------

RLinf 内置了两套完整的 SGLang 具身适配器可供对照：

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 模型
     - 适配器与配置
     - 能力与文档
   * - Cosmos3（Nano / Edge）
     - ``rlinf/models/embodiment/cosmos3/sglang_adapter.py`` · ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` · ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml``
     - 覆盖评测与 Diffusion-NFT RL rollout，支持按 prompt 拆分 ``request_groups`` 与在线 patch 权重同步。见 :doc:`../evaluations/guides/cosmos3_sglang` 与 :doc:`../examples/embodied/sft_cosmos3`。
   * - DreamZero
     - ``rlinf/models/embodiment/dreamzero/sglang_adapter.py`` · ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``
     - 仅支持评测（``supports_router = False``），支持按槽位复用会话缓存并通过 msgpack 请求 ``RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers``。见 :doc:`../evaluations/guides/dreamzero_sglang`。

本地 CPU 验证
-------------

启动 GPU server 之前，先在 CPU 上用模拟客户端验证注册、请求编码与响应解析逻辑：

.. code-block:: python

   import asyncio
   import numpy as np
   import torch
   from omegaconf import OmegaConf

   from rlinf.models.embodiment.sglang_adapter import (
       SGLangEmbodiedAdapter,
       get_sglang_adapter_cls,
       register_sglang_adapter,
   )


   class StubClient:
       async def async_post(self, path, payload, **kwargs):
           batch = len(payload["input"]["prompt"])
           return {"data": [{"action": {"values": np.zeros((batch, 16, 7), dtype=np.float32)}}]}


   class DemoAdapter(SGLangEmbodiedAdapter):
       def __init__(self, cfg, rank):
           self.model_cfg = cfg.rollout.model

       def build_request(self, env_obs, mode="eval"):
           return {"input": {"prompt": list(env_obs["task_descriptions"])}}, None

       def parse_response(self, response, state):
           actions = torch.as_tensor(response["data"][0]["action"]["values"], dtype=torch.float32)
           return actions, {}


   register_sglang_adapter("demo_embodied", lambda: DemoAdapter, force=True)
   adapter = get_sglang_adapter_cls("demo_embodied")(
       OmegaConf.create({"rollout": {"model": {"model_type": "demo_embodied"}}}), rank=0
   )
   obs = {"task_descriptions": ["pick up cup", "place cup"]}
   actions, info = asyncio.run(adapter.async_request_actions(StubClient(), obs, mode="eval"))
   assert actions.shape == (2, 16, 7)

通过后，调小 ``env.eval.total_num_envs`` 在 GPU 上跑一次小规模评测：

.. code-block:: bash

   bash evaluations/run_eval.sh libero <your_model>_eval_sglang \
     env.eval.total_num_envs=4 \
     rollout.model.model_path=./assets/your-model-diffusers

常见问题
--------

接入 SGLang 具身模型常见报错与处理方式：

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 现象
     - 处理
   * - Rollout worker 不是 ``SGLangEmbodiedWorker``
     - 确认同时配置了 ``rollout.rollout_backend: sglang`` 与 ``rollout.sglang.serving_mode: embodied``。
   * - 提示 ``no sglang adapter registered``
     - 核对 ``SupportedModel.register``、``register_sglang_adapter`` 与 ``rollout.model.model_type`` 名称完全一致；仓外适配器确认已导出 ``RLINF_EXT_MODULE``。
   * - Server 启动失败或 ``/health`` 超时
     - 查看 worker 日志中的 ``SGLangServerBackend`` 启动输出，确认所用 SGLang 包含目标 pipeline 与路由，确认分配的 GPU 数能被 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 整除，并预留首次编译加载时间。
   * - 本地 HTTP 请求被代理拦截
     - 启动前导出 ``NO_PROXY=127.0.0.1,localhost``。
   * - 动作维度或尺度异常
     - 核对 server 输出维度、``num_action_chunks``、归一化统计文件与图像分辨率是否与训练一致。
   * - Rollout worker 显存占用异常
     - 确认适配器未导入或实例化模型权重，仅由 ``sglang serve`` 子进程加载模型。
