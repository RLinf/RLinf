Embodied Rollout Model (SGLang)
===============================

Integrate an embodied policy served by SGLang Diffusion into RLinf's evaluation and RL rollout path. Once registered, ``SGLangWorker`` runs one SGLang server subprocess per GPU group, and ``SessionServerWorker`` runs your SGLang adapter on CPU, exchanging observations and action chunks with env workers over Ray channels and forwarding inference requests to the SGLang servers over HTTP without loading model weights inside the session server.

This guide has two parts:

- Part One explains the architecture, interfaces, and steps for adding any model.
- Part Two walks through the built-in Cosmos3 and DreamZero adapters and configs.

.. note::

   This page covers the **SGLang rollout backend** for evaluation and RL rollout. For FSDP actor or SFT model registration, see :doc:`Adding a New Model with FSDP <new_model_fsdp>` and :doc:`Adding a New SFT Model <new_model_sft>`.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 20 36 44

   * - Step
     - File or Hook
     - Change
   * - 1. Verify server
     - Target SGLang build
     - Confirm ``sglang serve`` loads the pipeline and serves an action HTTP route.
   * - 2. Register model
     - ``rlinf/config.py``
     - Register ``SupportedModel`` and add it to ``EMBODIED_MODEL``.
   * - 3. Write adapter
     - ``rlinf/models/embodiment/your_model/sglang_adapter.py``
     - Subclass ``SGLangEmbodiedAdapter`` with ``encode_request`` and ``decode_response``.
   * - 4. Register adapter
     - ``rlinf/models/embodiment/sglang_adapter.py`` or ``RLINF_EXT_MODULE``
     - Register a lazy builder with ``register_sglang_adapter``.
   * - 5. Add YAML configs
     - ``examples/embodiment/config/model/`` and ``evaluations/<benchmark>/``
     - Set ``rollout.rollout_backend: sglang``, ``serving_mode: embodied``, ``backend_type: server``, and ``session_server.enable: true``.
   * - 6. Verify locally
     - Standalone CPU script and small eval run
     - Check registration, request encoding, and response decoding on CPU, then run a small GPU evaluation.

Part One: Adapting a New Model
------------------------------

Overall Architecture
~~~~~~~~~~~~~~~~~~~~

The SGLang rollout backend separates cluster orchestration from model-specific transforms across four layers:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Component
     - Responsibility
   * - ``EmbodiedComponentPlacement``
     - Groups rollout GPUs into one worker per SGLang server instance, deriving GPUs per server from ``dp_size * tp_size * sp_degree * cfg_parallel_degree``.
   * - ``SGLangWorker``
     - Launches one SGLang server subprocess per GPU group via ``SGLangServerBackend``, and handles RL weight synchronization plus offload/reload.
   * - ``SessionServerWorker``
     - Runs your SGLang adapter on CPU, exchanges observations and actions with env workers, sends HTTP requests to the SGLang server pool (or router), and forwards RL trajectories to the actor.
   * - ``SGLangEmbodiedAdapter`` subclass
     - Holds pure model-specific logic: observation encoding, response decoding, optional prompt batching, and optional RL weight-mapping hooks.

Settings under ``rollout.sglang.server`` pass directly to the SGLang server process, and ``rollout.model.model_type`` selects the SGLang adapter:

.. code-block:: text

   rollout.model.model_type: "your_model"
     -> SessionServerWorker (EmbodiedEntry) -> YourSGLangAdapter(cfg, rank)
        1. encode_request(env_obs, mode, context) -> (payload, state)
        2. POST endpoint_spec(mode).path          -> SGLangRouterWorker / SGLangWorker pool
        3. decode_response(resp, state, mode)     -> (actions [N, H, D], info)

Adaptation Steps
~~~~~~~~~~~~~~~~

Step 1: Verify the SGLang Server Endpoint
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before editing RLinf, confirm the installed SGLang build provides:

1. A Diffusion pipeline loadable by ``sglang serve`` for your checkpoint directory.
2. An action HTTP route (such as ``POST /v1/actions/generations``) that accepts batched observations and returns batched actions.
3. Fixed request and response schemas for the images, prompts, states, and optional cache fields your model expects.

.. warning::

   The RLinf SGLang adapter only encodes requests, decodes responses, and maps weights. The model pipeline, action route, and server flags must already exist in your SGLang installation.

Step 2: Register the Model Type
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Register the lowercase model name in ``rlinf/config.py`` and add it to ``EMBODIED_MODEL`` so config validation accepts it:

.. code-block:: python

   SupportedModel.YOUR_MODEL = SupportedModel.register("your_model", force=True)

   EMBODIED_MODEL = {
       # ...
       SupportedModel.YOUR_MODEL,
   }

Use the same string in ``SupportedModel.register``, ``register_sglang_adapter``, and ``rollout.model.model_type``.

Step 3: Implement the SGLang Adapter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create ``rlinf/models/embodiment/your_model/sglang_adapter.py`` and subclass ``SGLangEmbodiedAdapter`` from ``rlinf/models/embodiment/sglang_adapter.py``:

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
           # Build lightweight transforms only; keep weights inside sglang serve.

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

``SessionServerWorker`` owns HTTP transport and retries. Implement only the hooks your model needs:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Hook or Attribute
     - Contract
   * - ``__init__(cfg, rank)``
     - Initialize lightweight data transforms and action statistics only; load model weights in ``sglang serve``.
   * - ``eval_endpoint`` / ``train_endpoint``
     - ``EndpointSpec`` declaring route path and msgpack framing (defaults: eval ``/v1/actions/generations`` with ``request_msgpack=True, response_msgpack=False``; train ``/rollout/generate`` with ``request_msgpack=False, response_msgpack=True``).
   * - ``supports_router``
     - Set ``False`` when the SGLang adapter relies on per-server session caches.
   * - ``request_groups(env_obs)``
     - Optional method returning index groups when the server batches parallel environments by prompt or batch cap.
   * - ``prepare_request_context(env_obs, context)``
     - Optional hook run on the event loop to populate ``RequestContext`` before off-thread encoding.
   * - ``encode_request(env_obs, mode, context)``
     - Return ``(payload, state)``; ``state`` passes unchanged to ``decode_response``.
   * - ``decode_response(response, state, mode)``
     - Return ``(actions, info)`` with ``actions`` shaped ``[N, num_action_chunks, action_dim]``.
   * - ``supports_training`` / ``validate_training``
     - Set ``supports_training = True`` and handle ``mode="train"`` for RL rollout; override ``validate_training`` for RL config checks.
   * - ``map_weight_name`` / ``create_weight_target``
     - Map actor parameter names and return an ``SGLangWeightTarget`` for live RL weight sync or ``runner.ckpt_path`` loading.

Step 4: Register the Adapter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For in-tree models, add a lazy builder to ``_register_builtin_sglang_adapters()`` in ``rlinf/models/embodiment/sglang_adapter.py`` so heavy model dependencies import only when that ``model_type`` is selected:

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

For out-of-tree integrations, expose ``register()`` in an external module and export ``RLINF_EXT_MODULE`` so every worker registers your model and SGLang adapter at startup:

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

Step 5: Add Model and Rollout Configs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Place fixed model settings in ``examples/embodiment/config/model/your_model.yaml`` and compose them into an evaluation or RL config:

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
     http_max_retries: 5        # set 0 for RL training
     http_retry_backoff_s: 1.0

Required config rules:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - Rule
   * - ``rollout.sglang.backend_type`` / ``launch_server``
     - Set ``backend_type: server`` and ``launch_server: true``.
   * - ``rollout.sglang.server.num_gpus``
     - Omit it; ``EmbodiedComponentPlacement`` derives GPUs per server from ``dp_size * tp_size * sp_degree * cfg_parallel_degree``.
   * - ``host``, ``port``, ``master_port``, ``scheduler_port``, ``scheduler_ports``
     - Omit them; ``SGLangServerBackend`` allocates free ports dynamically per worker.
   * - ``env.eval.max_steps_per_rollout_epoch``
     - Must be divisible by ``rollout.model.num_action_chunks``.
   * - ``rollout.router.enable``
     - Enable only when ``supports_router = True`` and the router forwards your endpoint paths.
   * - ``session_server.http_max_retries``
     - Keep ``0`` during RL training so rollouts never resample on retry.
   * - Server and RL limits
     - Each SGLang server runs on one node (``nnodes = 1``). RL training requires ``cfg_parallel_degree: 1``, ``rollout.enable_cuda_graph: false``, and ``runner.enable_decoupled_mode: false``.
   * - ``weight_syncer/patch_syncer``
     - Requires ``tp_size: 1``, unquantized resident weights (CPU and layerwise offload disabled), ``init_sync.enabled: true``, and ``prefixes: null``. Omit ``weight_syncer`` to use full weight sync.

Step 6: Verify Locally and Debug
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before launching GPU servers, verify registration, request encoding, and response decoding on CPU with a stub response:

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

Then set your local checkpoint path in ``evaluations/libero/your_model_eval_sglang.yaml``:

.. code-block:: yaml

   rollout:
     model:
       model_path: ./assets/your-model-diffusers

Run evaluation:

.. code-block:: bash

   bash evaluations/run_eval.sh libero your_model_eval_sglang

Part Two: Cosmos3 and DreamZero Examples
----------------------------------------

RLinf ships two built-in SGLang adapters covering both evaluation and RL rollout:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - File
     - Role
   * - ``rlinf/config.py``
     - Registers ``cosmos3`` and ``dreamzero`` in ``SupportedModel`` and ``EMBODIED_MODEL``.
   * - ``rlinf/models/embodiment/cosmos3/sglang_adapter.py``
     - ``Cosmos3SGLangAdapter`` for evaluation and Diffusion-NFT RL rollout.
   * - ``rlinf/models/embodiment/dreamzero/sglang_adapter.py``
     - ``DreamZeroSGLangAdapter`` for evaluation with per-slot session caching.
   * - ``rlinf/models/embodiment/sglang_adapter.py``
     - Registry (``register_sglang_adapter`` / ``get_sglang_adapter_cls``) registering both adapters lazily.
   * - ``examples/embodiment/config/model/cosmos3.yaml`` (and ``cosmos3_edge.yaml``, ``cosmos3_nano.yaml``)
     - Shared Cosmos3 defaults and Edge / Nano model variants.
   * - ``examples/embodiment/config/model/dreamzero_5b.yaml``
     - DreamZero WAN2.2-5B model defaults.
   * - ``evaluations/libero/libero_spatial_cosmos3_edge_eval_sglang.yaml`` and ``evaluations/libero/libero_spatial_cosmos3_nano_eval_sglang.yaml``
     - Cosmos3-Edge and Cosmos3-Nano LIBERO-Spatial SGLang evaluation configs.
   * - ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml``
     - Cosmos3-Edge Diffusion-NFT RL training config with SGLang rollout and ``patch_syncer``.
   * - ``evaluations/libero/libero_spatial_dreamzero_eval_sglang.yaml``
     - DreamZero WAN2.2-5B LIBERO-Spatial SGLang evaluation config.

Code Adaptation
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Adapter
     - Evaluation Path
     - RL Rollout and Weight Sync
   * - ``Cosmos3SGLangAdapter``
     - Enables routing (``supports_router = True``), overrides ``request_groups`` to batch parallel environments by prompt up to ``batching_max_size``, and converts 10-D rot6d predictions to 7-D LIBERO actions using the action statistics file.
     - Enables RL rollout (``supports_training = True``) on ``/rollout/generate``, and implements ``map_weight_name`` and ``create_weight_target`` returning an ``SGLangWeightTarget`` for live weight sync.
   * - ``DreamZeroSGLangAdapter``
     - Disables routing (``supports_router = False``) so each server preserves per-slot KV caches across episode steps, sends msgpack payloads to ``/v1/actions/generations``, and normalizes actions on CPU via ``metadata_json_path``.
     - Evaluation-only (``supports_training = False``).

YAML Configuration
~~~~~~~~~~~~~~~~~~

Both models follow the server and session-server rules from Step 5 and omit ``rollout.sglang.server.num_gpus``:

- **Cosmos3 evaluation and RL**: Point model path to an exported ``model_diffusers`` directory and action stats to ``libero_native_frame_wise_relative_rot6d.json``. In ``libero_spatial_nft_cosmos3_edge_sglang.yaml``, ``weight_syncer/patch_syncer`` syncs actor updates incrementally after step 0 while keeping ``session_server.http_max_retries: 0``.
- **DreamZero evaluation**: Point model path to ``RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Diffusers`` (which bundles ``experiment_cfg/metadata.json``) and adjust ``tp_size``, ``sp_degree``, or ``cfg_parallel_degree`` as needed.

Run Evaluation and RL Training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For complete environment setup, commands, and benchmark results:

- Cosmos3 evaluation: :doc:`../evaluations/guides/cosmos3_sglang`
- Cosmos3 Diffusion-NFT RL training: :ref:`Cosmos3-Edge on LIBERO-Spatial <diffusion-nft-cosmos3>`
- DreamZero evaluation: :doc:`../evaluations/guides/dreamzero_sglang`

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - Fix
   * - Rollout worker is not ``SGLangWorker``
     - Set both ``rollout.rollout_backend: sglang`` and ``rollout.sglang.serving_mode: embodied``.
   * - ``no sglang adapter registered``
     - Match the string across ``SupportedModel.register``, ``register_sglang_adapter``, and ``rollout.model.model_type`` (and export ``RLINF_EXT_MODULE`` for out-of-tree adapters).
   * - Server fails to start or ``/health`` times out
     - Inspect ``SGLangServerBackend`` logs, verify the SGLang build includes your pipeline and route, confirm ``dp_size * tp_size * sp_degree * cfg_parallel_degree`` divides your rollout GPUs, and allow time for first-run compilation.
   * - Local HTTP requests hit a proxy
     - Export ``NO_PROXY=127.0.0.1,localhost`` before launching.
   * - Action shape or scale mismatch
     - Check server output width, ``num_action_chunks``, action statistics file / ``metadata.json``, and input image geometry against training.
   * - High GPU memory usage in the session server
     - Ensure your SGLang adapter never imports or loads model weights; only ``sglang serve`` loads weights.

Related Docs
------------

- :doc:`Adding a New Model with FSDP <new_model_fsdp>` — add an FSDP actor policy for RL training.
- :doc:`Adding a New SFT Model <new_model_sft>` — add a model and dataloader for SFT.
- :doc:`Worker Placement Strategy <../concepts/placement>` — configure GPU allocation across env, rollout, and actor workers.
