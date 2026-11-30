在 SGLang Server 中适配具身模型
===============================

本文说明如何将已适配 SGLang Diffusion 的具身策略接入 RLinf 的评测与 RL rollout 流程。完成注册后，``SGLangEmbodiedWorker`` 会在分配的 GPU 组上自动启动并管理对应的 server 子进程，通过 HTTP 发送批量观测并返回环境可直接执行的动作块，不在 rollout worker 内加载大模型权重。

.. note::

   本文面向 **SGLang 具身 rollout** 路径（涵盖评测与 RL rollout）。如需注册 FSDP actor 或 SFT 模型，见 :doc:`添加新的 FSDP 模型 <new_model_fsdp>` 与 :doc:`添加新的 SFT 模型 <new_model_sft>`。

适配要点一览
------------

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
     - ``tests/unit_tests/test_models.py``
     - 在 CPU 上验证注册、请求编码与响应解码。

整体架构
--------

SGLang 具身 rollout 将通用调度与模型特定变换拆分为三层：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 组件
     - 职责
   * - ``EmbodiedComponentPlacement``
     - 将 rollout GPU 按 server 实例分组，每个实例对应一个 worker 进程，单实例卡数由 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导。
   * - ``SGLangEmbodiedWorker`` 与 ``SGLangServerBackend``
     - 在 ``init_worker()`` 中按 ``server_type="embodied"`` 拉起专属 server 子进程，维护本地回环 ``InferenceHTTPClient``，按需通过 ``launch_embodied_sglang_router`` 挂载 router，并与 ``EnvWorker`` 交换观测与动作。
   * - ``SGLangEmbodiedAdapter`` 子类
     - 实现模型相关的观测编码、请求组装、动作解码及可选的 RL 权重同步钩子；基类负责在事件循环外组装请求并经由 worker 的客户端发送 HTTP 请求。

接入新模型无需修改 ``rlinf/workers/rollout/sglang/sglang_embodied_worker.py``。YAML 中的 ``rollout.sglang.server`` 直接透传给 ``ServerArgs.from_kwargs``，``rollout.model.model_type`` 决定加载哪个适配器类：

.. code-block:: text

   rollout.model.model_type: "<your_model>"
                 │
                 ▼
   EmbodiedComponentPlacement  （按 dp * tp * sp * cfg 划分每个 server 的 GPU）
                 │
                 ▼
   SGLangEmbodiedWorker.init_worker()
                 ├── get_sglang_adapter_cls("<your_model>") → YourSGLangAdapter(cfg, rank)
                 └── SGLangServerBackend(server_type="embodied").initialize()
                       （rollout.sglang.server → ServerArgs.from_kwargs → dispatch_launch）
                 │
                 ▼ （可选，开启 rollout.sglang.launch_router: true 时）
   launch_embodied_sglang_router() → rollout_group.set_sglang_router_url()

   SGLangEmbodiedWorker.predict(env_obs, mode)
                 └── SGLangEmbodiedAdapter.async_request_actions(client, env_obs, mode)
                       ├── build_request(env_obs, mode) → (payload, state)
                       ├── client.async_post(action_path, payload, msgpack=...)
                       └── parse_response(resp, state) → (actions [N, H, D], info)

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

HTTP 收发由 ``SGLangEmbodiedAdapter`` 基类借助 ``SGLangEmbodiedWorker`` 持有的 ``InferenceHTTPClient`` 统一完成（调用 ``async_request_actions``，或在定义了 ``request_groups`` 时调用 ``async_build_request`` 与 ``async_send_request``）。模型子类不自己建连接，也不加载模型权重，只需实现以下钩子：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 钩子或属性
     - 契约说明
   * - ``__init__(cfg, rank)``
     - 仅初始化轻量数据变换与统计量；模型权重只由 ``sglang serve`` 子进程加载。
   * - ``action_path`` / ``rollout_path``
     - 评测动作路由（默认 ``/v1/actions/generations``）与 RL rollout 路由（默认 ``/rollout/generate``）。
   * - ``action_request_msgpack`` / ``rollout_response_msgpack``
     - 控制对应路由使用 msgpack 还是 JSON 序列化，避免图像数组展开为大列表。
   * - ``supports_router``
     - 若适配器依赖单 server 会话缓存（如 ``DreamZeroSGLangAdapter``），设为 ``False``。
   * - ``request_groups(env_obs)``
     - 可选方法；若 server 需要按 prompt 或批量上限拆分环境，返回分组索引列表。
   * - ``build_request(env_obs, mode)``
     - 将 ``env_obs`` 转为 ``(payload, state)``，其中 ``state`` 原样传给 ``parse_response``。
   * - ``parse_response(response, state)``
     - 返回 ``(actions, info)``，其中 ``actions`` 形状须为 ``[N, num_action_chunks, action_dim]``。
   * - ``supports_training`` 与 RL 钩子
     - 置为 ``True`` 并实现 ``validate_training``、``map_weight_name``、``create_weight_target`` 与 ``parse_rollout_response``，即可接入在线权重同步与 RL rollout（参考 ``Cosmos3SGLangAdapter``）。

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

若将 RLinf 作为第三方依赖使用，可把注册代码放入外部模块并通过 ``RLINF_EXT_MODULE`` 注入，使驱动进程和每个 Ray worker 启动时自动完成注册：

.. code-block:: python

   # my_embodied_ext.py
   from rlinf.config import EMBODIED_MODEL, SupportedModel
   from rlinf.models.embodiment.sglang_adapter import register_sglang_adapter
   from my_pkg.sglang_adapter import YourSGLangAdapter

   SupportedModel.YOUR_MODEL = SupportedModel.register("your_model", force=True)
   EMBODIED_MODEL.add(SupportedModel.YOUR_MODEL)
   register_sglang_adapter("your_model", lambda: YourSGLangAdapter, force=True)

.. code-block:: bash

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

关键配置约束如下：

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 配置项
     - 约束说明
   * - ``rollout.sglang.server.num_gpus``
     - 省略该字段。``EmbodiedComponentPlacement`` 会按 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 自动推导每个 server 占用的 GPU 数，并为每个实例分配一个 worker。
   * - ``host``、``port``、``master_port``
     - 不要在 YAML 中手写。``SGLangServerBackend`` 通过 worker 的端口锁动态分配空闲端口，避免多卡并发冲突。
   * - ``env.eval.max_steps_per_rollout_epoch``
     - 须能被 ``rollout.model.num_action_chunks`` 整除。
   * - ``rollout.sglang.launch_router``
     - 仅在适配器声明 ``supports_router = True`` 且所用 router 支持转发 ``action_path``\ （以及 RL 时的 ``rollout_path``）时开启；多个 rollout worker 时不可与 ``rollout.enable_offload: true`` 同时开启。
   * - ``rollout.sglang.http_max_retries``
     - RL 训练须保持为 ``0``，避免失败重试静默重采样动作。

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
     - 评测路径（``supports_router = False``），支持按槽位复用会话缓存并通过 msgpack 请求 ``RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers``。见 :doc:`../evaluations/guides/dreamzero_sglang`。

本地 CPU 验证
-------------

启动 GPU server 之前，先在 CPU 上用桩客户端验证注册、请求编码与响应解析逻辑：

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

将对应单元测试加入 ``tests/unit_tests/test_models.py`` 并在 CPU 上运行：

.. code-block:: bash

   CUDA_VISIBLE_DEVICES="" pytest tests/unit_tests/test_models.py -k "sglang"

通过后再缩小 ``env.eval.total_num_envs`` 在 GPU 上联调：

.. code-block:: bash

   bash evaluations/run_eval.sh libero <your_model>_eval_sglang \
     env.eval.total_num_envs=4 \
     rollout.model.model_path=./assets/your-model-diffusers

常见问题
--------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 现象
     - 处理
   * - Worker 不是 ``SGLangEmbodiedWorker``
     - 确认同时配置了 ``rollout.rollout_backend: sglang`` 与 ``rollout.sglang.serving_mode: embodied``。
   * - 提示 ``no sglang adapter registered``
     - 核对 ``SupportedModel.register``、``register_sglang_adapter`` 与 ``rollout.model.model_type`` 名称完全一致；仓外适配器确认已导出 ``RLINF_EXT_MODULE``。
   * - Server 启动失败或 ``/health`` 超时
     - 查看 worker 日志中的 ``SGLangServerBackend`` 启动输出，确认所用 SGLang 包含目标 pipeline 与路由，核对 ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` 能整除分配 GPU 数，并预留首次编译加载时间。
   * - 本地 HTTP 请求被代理拦截
     - 启动前导出 ``NO_PROXY=127.0.0.1,localhost``。
   * - 动作维度或尺度异常
     - 核对 server 输出维度、``num_action_chunks``、归一化统计文件与图像分辨率是否与训练一致。
   * - Rollout worker 显存占用异常
     - 确认适配器未导入或实例化模型权重，仅由 ``sglang serve`` 子进程加载模型。
