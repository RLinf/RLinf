Embodied Rollout Model (SGLang)
===============================

Integrate an embodied policy served by SGLang Diffusion into RLinf's evaluation and RL rollout path. Once registered, ``SGLangWorker`` launches one GPU server subprocess per assigned GPU group, while ``SessionServerWorker`` runs your adapter on CPU to send batched observations over HTTP and return environment-ready action chunks without loading model weights inside the session server.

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
     - Subclass ``SGLangEmbodiedAdapter`` to encode requests and decode actions.
   * - Register adapter
     - ``rlinf/models/embodiment/sglang_adapter.py`` or ``RLINF_EXT_MODULE``
     - Register a lazy builder with ``register_sglang_adapter``.
   * - Add configs
     - ``examples/embodiment/config/model/`` and ``evaluations/<benchmark>/``
     - Define model dimensions, server args, router, and session-server settings.
   * - Verify locally
     - Standalone CPU script
     - Check registration, request encoding, and response decoding on CPU.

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
   * - ``SGLangWorker``
     - Hosts one embodied server subprocess per GPU group and handles weight synchronization and offload/reload control.
   * - ``SessionServerWorker``
     - Runs on CPU, loads the adapter plugin through ``EmbodiedEntry``, exchanges observations and actions with ``EnvWorker`` via ``SessionProxy``, forwards HTTP requests to ``SGLangRouterWorker`` or the server pool, and writes training trajectory parts to ``actor_channel``.
   * - ``SGLangEmbodiedAdapter`` subclass
     - Implements model-specific observation encoding, payload assembly, response decoding, and optional RL weight-sync hooks.

Parameters under ``rollout.sglang.server`` pass directly to the SGLang server, and ``rollout.model.model_type`` selects your adapter:

.. code-block:: text

   rollout.model.model_type: "<your_model>"
     -> SessionServerWorker (EmbodiedEntry) -> YourSGLangAdapter(cfg, rank)
        1. encode_request(env_obs, mode, context) -> (payload, state)
        2. POST endpoint_spec(mode).path          -> Router / SGLangWorker pool
        3. decode_response(resp, state, mode)     -> (actions [N, H, D], info)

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
           # Build lightweight transforms only; never load model weights here.

       def encode_request(
           self,
           env_obs: dict[str, Any],
           mode: Literal["train", "eval"] = "eval",
           context: Optional[RequestContext] = None,
       ) -> tuple[dict[str, Any], Any]:
           # Encode images into the wire format expected by eval_endpoint.path
           # (request_msgpack defaults to True, so PNG/JPEG bytes or numpy arrays work directly).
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

``SessionServerWorker`` handles HTTP transport over its router or backend clients. Your ``SGLangEmbodiedAdapter`` subclass stays a pure data transform implementing the hooks below:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Hook or Attribute
     - Contract
   * - ``__init__(cfg, rank)``
     - Initialize lightweight data transforms and stats only. Keep weights inside the ``sglang serve`` subprocess.
   * - ``eval_endpoint`` / ``train_endpoint`` (``EndpointSpec``)
     - Route path and msgpack framing per mode (defaults: eval ``/v1/actions/generations`` with ``request_msgpack=True, response_msgpack=False``; train ``/rollout/generate`` with ``request_msgpack=False, response_msgpack=True``).
   * - ``supports_router``
     - Set ``False`` when the adapter relies on per-server session caches (such as ``DreamZeroSGLangAdapter``).
   * - ``request_groups(env_obs)``
     - Optional method returning index groups when a server batches only envs that share a prompt or batch-size limit.
   * - ``prepare_request_context(env_obs, context)``
     - Optional hook run on the event loop to attach deterministic per-group state to ``RequestContext`` before off-thread encoding.
   * - ``encode_request(env_obs, mode, context)``
     - Convert ``env_obs`` into ``(payload, state)``. ``state`` passes unchanged to ``decode_response``.
   * - ``decode_response(response, state, mode)``
     - Return ``(actions, info)`` where ``actions`` has shape ``[N, num_action_chunks, action_dim]``.
   * - ``supports_training`` / ``validate_training``
     - Set ``supports_training = True``, handle ``mode="train"`` in ``encode_request`` / ``decode_response``, and override ``validate_training`` when needed (see ``Cosmos3SGLangAdapter``).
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
     http_max_retries: 5        # must be 0 during RL training
     http_retry_backoff_s: 1.0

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
   * - ``rollout.router.enable``
     - Keep ``false`` unless the adapter supports routing (``supports_router = True``) and the router forwards the configured endpoint paths.
   * - ``session_server.http_max_retries``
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

Before launching a GPU server, verify registration, request encoding, and response decoding on CPU with a stub response:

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
   * - Rollout worker is not ``SGLangWorker``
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
