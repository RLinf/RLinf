Adapting an Embodied Model for SGLang
=====================================

Integrate an embodied policy served by SGLang Diffusion into RLinf's evaluation and RL rollout path. Once registered, ``SGLangEmbodiedWorker`` launches one GPU server subprocess per assigned GPU group, while ``EmbodiedSessionServerWorker`` runs your adapter on CPU to send batched observations over HTTP and return environment-ready action chunks without loading model weights inside the session server.

.. note::

   This guide covers the **SGLang embodied rollout** path for evaluation and RL rollout. For FSDP actor or SFT model registration, see :doc:`Adding a New Model with FSDP <new_model_fsdp>` and :doc:`Adding a New SFT Model <new_model_sft>`.

At a Glance
-----------

Summary of files and extension points for SGLang embodied rollout:

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - Step
     - File or Hook
     - Purpose
   * - Register model type
     - ``rlinf/config.py`` (``SupportedModel``, ``EMBODIED_MODEL``)
     - Let config validation accept ``rollout.model.model_type``.
   * - Implement adapter
     - ``rlinf/models/embodiment/<model>/sglang_adapter.py``
     - Subclass ``SGLangEmbodiedAdapter`` to build payloads and parse actions.
   * - Register adapter
     - ``rlinf/models/embodiment/sglang_adapter.py`` or ``RLINF_EXT_MODULE``
     - Register a lazy builder with ``register_sglang_adapter``.
   * - Add configs
     - ``examples/embodiment/config/model/`` and ``evaluations/<benchmark>/``
     - Define model dimensions, server args, and rollout settings.
   * - Verify locally
     - Standalone CPU script
     - Check registration, request encoding, and response parsing on CPU.

Architecture
------------

The SGLang embodied rollout stack splits orchestration from model-specific transforms across four layers:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Component
     - Responsibility
   * - ``EmbodiedComponentPlacement``
     - Groups rollout GPUs into one worker process per server instance, deriving GPUs per server from ``dp_size * tp_size * sp_degree * cfg_parallel_degree``.
   * - ``SGLangEmbodiedWorker``
     - Hosts one embodied server subprocess per GPU group and handles weight synchronization and offload/reload control.
   * - ``EmbodiedSessionServerWorker``
     - Runs on CPU, loads the adapter plugin, exchanges observations and actions with ``EnvWorker``, forwards HTTP requests to ``SGLangRouterWorker`` or the server pool, and writes training trajectory parts to ``actor_channel``.
   * - ``SGLangEmbodiedAdapter`` subclass
     - Implements model-specific observation encoding, payload assembly, response decoding, and optional RL weight-sync hooks.

Parameters under ``rollout.sglang.server`` pass directly to the SGLang server, and ``rollout.model.model_type`` selects your adapter:

.. code-block:: text

   rollout.model.model_type: "<your_model>"
     └─► EmbodiedSessionServerWorker → YourSGLangAdapter(cfg, rank)
           ├── build_request(env_obs, mode)   → (payload, state)
           ├── POST action_path (or rollout_path) → Router / SGLangEmbodiedWorker pool
           └── parse_response(resp, state)    → (actions [N, H, D], info)

Prerequisites
-------------

Before writing RLinf code, verify that the target SGLang runtime provides:

1. A Diffusion pipeline loadable by ``sglang serve`` for your checkpoint layout.
2. An action HTTP route (such as ``POST /v1/actions/generations``) that accepts batched observations and returns batched actions.
3. Fixed request and response schemas covering the images, prompts, states, and optional cache fields your model expects.

.. warning::

   The RLinf adapter only encodes requests, decodes responses, and maps weights. The SGLang pipeline, action route, and server flags must already exist in the SGLang build you install.

Step 1: Register the Model Type
-------------------------------

Register the model name in ``rlinf/config.py`` and include it in ``EMBODIED_MODEL`` so config validation accepts it:

.. code-block:: python

   SupportedModel.YOUR_MODEL = SupportedModel.register("your_model", force=True)

   EMBODIED_MODEL = {
       # ...
       SupportedModel.YOUR_MODEL,
   }

Use the same lowercase string in ``SupportedModel.register``, ``register_sglang_adapter``, and ``rollout.model.model_type``.

Step 2: Implement ``SGLangEmbodiedAdapter``
-------------------------------------------

Create ``rlinf/models/embodiment/<your_model>/sglang_adapter.py`` beside your model code and subclass ``SGLangEmbodiedAdapter`` from ``rlinf/models/embodiment/sglang_adapter.py``:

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
           # Build lightweight transforms only; never load model weights here.

       def build_request(
           self, env_obs: dict[str, Any], mode: str = "eval"
       ) -> tuple[dict[str, Any], Any]:
           # Encode images into the wire format expected by action_path
           # (action_request_msgpack defaults to True, so PNG/JPEG bytes or numpy arrays work directly).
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

The base class ``SGLangEmbodiedAdapter`` handles HTTP transport over the worker's client. Your subclass implements the model hooks below:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Hook or Attribute
     - Contract
   * - ``__init__(cfg, rank)``
     - Initialize lightweight data transforms and stats only. Keep weights inside the ``sglang serve`` subprocess.
   * - ``action_path`` / ``rollout_path``
     - HTTP paths for evaluation (default ``/v1/actions/generations``) and RL rollout (default ``/rollout/generate``).
   * - ``action_request_msgpack`` / ``action_response_msgpack`` / ``rollout_request_msgpack`` / ``rollout_response_msgpack``
     - Control msgpack vs. JSON serialization per route (defaults: action request ``True``, action response ``False``, rollout request ``False``, rollout response ``True``) so image and tensor arrays avoid JSON list expansion.
   * - ``supports_router``
     - Set ``False`` when the adapter relies on per-server session caches (such as ``DreamZeroSGLangAdapter``).
   * - ``request_groups(env_obs)``
     - Optional method returning index groups when a server batches only envs that share a prompt or batch-size limit.
   * - ``build_request(env_obs, mode)``
     - Convert ``env_obs`` into ``(payload, state)``. ``state`` passes unchanged to ``parse_response``.
   * - ``parse_response(response, state)``
     - Return ``(actions, info)`` where ``actions`` has shape ``[N, num_action_chunks, action_dim]``.
   * - ``prepare_request_context`` / ``build_request_with_context``
     - Optional split for async batching: draw deterministic per-group state on the event loop, then encode payloads off-thread.
   * - ``supports_training`` / ``parse_rollout_response``
     - Set ``True``, handle ``mode="train"`` in ``build_request``, and implement ``validate_training`` alongside response parsing (see ``Cosmos3SGLangAdapter``).
   * - ``map_weight_name`` / ``create_weight_target``
     - Map actor keys and return an ``SGLangWeightTarget`` for server-side RL weight sync or ``runner.ckpt_path`` loading.

Step 3: Register the Adapter
----------------------------

In-Tree Registration
~~~~~~~~~~~~~~~~~~~~

Add a lazy builder to ``_register_builtin_sglang_adapters()`` in ``rlinf/models/embodiment/sglang_adapter.py`` so heavy model dependencies import only when that ``model_type`` is selected:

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

Out-of-Tree Registration (``RLINF_EXT_MODULE``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When RLinf is installed as a dependency, put the registrations inside ``register()`` in an external module and point ``RLINF_EXT_MODULE`` at it. Each worker imports that module and calls ``register()`` on startup while keeping model imports lazy inside the builder:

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

Step 4: Add Model and Rollout Configs
-------------------------------------

Keep fixed model parameters under ``examples/embodiment/config/model/<your_model>.yaml`` and compose them into an evaluation config under ``evaluations/<benchmark>/<your_model>_eval_sglang.yaml``:

.. code-block:: yaml

   runner:
     task_type: embodied_eval   # use embodied for RL training
     only_eval: true            # use false for RL training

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

Configuration rules:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Setting
     - Rule
   * - ``rollout.sglang.backend_type`` / ``launch_server``
     - Embodied SGLang requires ``backend_type: server`` and ``launch_server: true``.
   * - ``rollout.sglang.server.num_gpus``
     - Omit it. ``EmbodiedComponentPlacement`` derives GPUs per server from ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` and assigns one worker per server instance.
   * - ``host``, ``port``, ``master_port``, ``scheduler_port``, ``scheduler_ports``
     - Do not set them in YAML. ``SGLangServerBackend`` allocates free ports under the worker's port lock to avoid collisions across ranks.
   * - ``env.eval.max_steps_per_rollout_epoch``
     - Must be divisible by ``rollout.model.num_action_chunks``.
   * - ``rollout.sglang.launch_router``
     - Keep ``false`` unless the adapter supports routing and the router forwards ``action_path`` (and ``rollout_path`` for RL). Do not combine with ``rollout.enable_offload: true`` across multiple rollout workers.
   * - ``rollout.sglang.http_max_retries``
     - Must be ``0`` during RL training so rollouts never silently resample on retry.
   * - Server and RL constraints
     - Each server instance stays on one node (``nnodes = 1``). RL training requires ``cfg_parallel_degree: 1``, ``rollout.enable_cuda_graph: false``, and ``runner.enable_decoupled_mode: false``.
   * - Incremental weight sync
     - Using ``weight_syncer/patch_syncer`` requires ``tp_size: 1``, unquantized resident weights (CPU and layerwise DiT offload disabled), and ``init_sync.enabled: true`` with ``prefixes: null``; omit ``weight_syncer`` for full sync.

Reference Implementations
-------------------------

RLinf ships two complete embodied SGLang adapters you can inspect as templates:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Model
     - Adapter and Configs
     - Capabilities and Guide
   * - Cosmos3 (Nano / Edge)
     - ``rlinf/models/embodiment/cosmos3/sglang_adapter.py`` · ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` · ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml``
     - Eval + Diffusion-NFT RL rollout, prompt-based ``request_groups``, live patch weight sync. See :doc:`../evaluations/guides/cosmos3_sglang` and :doc:`../examples/embodied/sft_cosmos3`.
   * - DreamZero
     - ``rlinf/models/embodiment/dreamzero/sglang_adapter.py`` · ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``
     - Eval-only (``supports_router = False``), per-slot session caching, msgpack action requests against ``RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers``. See :doc:`../evaluations/guides/dreamzero_sglang`.

Verify Locally on CPU
---------------------

Before launching a GPU server, verify registration, request encoding, and response parsing on CPU with a stub HTTP client:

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

Then run a small GPU evaluation check by reducing ``env.eval.total_num_envs``:

.. code-block:: bash

   bash evaluations/run_eval.sh libero <your_model>_eval_sglang \
     env.eval.total_num_envs=4 \
     rollout.model.model_path=./assets/your-model-diffusers

Troubleshooting
---------------

Common issues when integrating an embodied model with SGLang:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - Fix
   * - Rollout worker is not ``SGLangEmbodiedWorker``
     - Set both ``rollout.rollout_backend: sglang`` and ``rollout.sglang.serving_mode: embodied``.
   * - ``no sglang adapter registered``
     - Confirm the string matches across ``SupportedModel.register``, ``register_sglang_adapter``, and ``rollout.model.model_type`` (and export ``RLINF_EXT_MODULE`` for out-of-tree adapters).
   * - Server fails to start or times out on ``/health``
     - Check worker logs for ``SGLangServerBackend`` launch output, verify the SGLang build includes your pipeline and route, confirm ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` divides the assigned GPUs, and allow enough startup time for first-run compilation.
   * - Local HTTP requests hit a proxy
     - Export ``NO_PROXY=127.0.0.1,localhost`` before launching.
   * - Action shape or scale mismatch
     - Confirm server output width, ``num_action_chunks``, normalization statistics, and camera resolution match training.
   * - Unexpected GPU memory usage in rollout worker
     - Ensure the adapter never imports or instantiates model weights; only the ``sglang serve`` subprocess should load the model.
