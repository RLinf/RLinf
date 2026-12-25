Embodied RL Model (FSDP)
========================

Integrate a PyTorch or Hugging Face Transformers policy into RLinf's FSDP (Fully Sharded Data Parallel) backend for RL rollout and training. By the end, you have a ``BasePolicy`` subclass, a registered model builder, and Hydra and FSDP wrapping configuration.

The work follows three checkpoints. First, implement the policy contract and verify a rollout-to-training round-trip locally on CPU. Next, register the builder and check that ``get_model`` resolves it. Finally, add the Hydra model and FSDP configuration.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Item
     - Details
   * - Files to create/edit
     - ``rlinf/models/embodiment/<name>/`` (or an external package) and ``examples/embodiment/config/<name>.yaml``
   * - Extension point
     - ``register_model`` and ``RLINF_EXT_MODULE`` (see :ref:`out-of-tree-extensions`)
   * - Required methods
     - ``BasePolicy`` subclass implementing ``default_forward`` and ``predict_action_batch``
   * - Verification
     - Direct local CPU round-trip and ``get_model`` check

1. Implement the Policy Contract Locally
----------------------------------------

Create your policy under ``rlinf/models/embodiment/<name>/`` (or in an external package), subclassing ``rlinf.models.embodiment.base_policy.BasePolicy`` and ``torch.nn.Module`` (or a Hugging Face model class). Put ``BasePolicy`` before ``nn.Module`` in the base list if you rely on ``BasePolicy.forward`` directly, because ``nn.Module`` defines its own stub ``forward``.

The minimal Gaussian policy below implements both required methods without external weights:

.. code-block:: python

   from typing import Any

   import torch
   import torch.nn as nn
   from torch.distributions import Normal

   from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType


   class TinyGaussianPolicy(BasePolicy, nn.Module):
       def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64):
           super().__init__()
           self.backbone = nn.Sequential(
               nn.Linear(obs_dim, hidden_dim),
               nn.Tanh(),
               nn.Linear(hidden_dim, hidden_dim),
               nn.Tanh(),
           )
           self.actor_mean = nn.Linear(hidden_dim, action_dim)
           self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))
           self.value_head = nn.Linear(hidden_dim, 1)

       def _distribution(self, states: torch.Tensor) -> tuple[Normal, torch.Tensor]:
           feat = self.backbone(states)
           mean = self.actor_mean(feat)
           std = torch.exp(self.actor_logstd).expand_as(mean)
           return Normal(mean, std), self.value_head(feat)

       def default_forward(
           self,
           forward_inputs: dict[str, Any],
           compute_logprobs: bool = True,
           compute_entropy: bool = True,
           compute_values: bool = True,
           **kwargs,
       ) -> dict[str, torch.Tensor]:
           dist, values = self._distribution(forward_inputs["states"])
           outputs: dict[str, torch.Tensor] = {}
           if compute_logprobs:
               outputs["logprobs"] = dist.log_prob(forward_inputs["action"])
           if compute_entropy:
               outputs["entropy"] = dist.entropy()
           if compute_values:
               outputs["values"] = values
           return outputs

       @torch.inference_mode()
       def predict_action_batch(
           self,
           env_obs: dict[str, Any],
           mode: str = "train",
           calculate_values: bool = True,
           **kwargs,
       ) -> tuple[torch.Tensor, dict[str, Any]]:
           states = env_obs["states"]
           dist, values = self._distribution(states)
           action = dist.sample() if mode == "train" else dist.mean
           prev_logprobs = dist.log_prob(action)
           prev_values = values if calculate_values else torch.zeros_like(values)
           result = {
               "prev_logprobs": prev_logprobs,
               "prev_values": prev_values,
               "forward_inputs": {"states": states, "action": action},
           }
           return action, result

Each public method enters the rollout-training loop in this order:

- ``predict_action_batch(env_obs, mode="train"|"eval", calculate_values=True, **kwargs)`` runs during rollout and evaluation. It receives ``env_obs`` (which for vision-language-action policies such as ``rlinf/models/embodiment/openpi/tasks/rl.py`` also carries ``main_images``, ``wrist_images``, ``extra_view_images``, and ``task_descriptions``) and returns ``(actions, result)``. ``actions`` goes to the environment, while ``result`` carries ``prev_logprobs``, ``prev_values``, and ``forward_inputs`` cached for training.
- ``forward(forward_type=ForwardType.DEFAULT, **kwargs)`` is the dispatch entry point called by training workers. ``BasePolicy.forward`` routes ``ForwardType.DEFAULT`` to ``default_forward`` and ``ForwardType.REFL`` to ``refl_forward``. Override ``forward`` if your policy also handles ``ForwardType.SFT`` or ``ForwardType.SAC``.
- ``default_forward(forward_inputs, **kwargs)`` runs under autograd during PPO or GRPO updates. It reads the tensors cached in ``forward_inputs`` (for iterative or diffusion policies, keys such as ``chains``, ``denoise_inds``, ``tokenized_prompt``, and ``model_action``) and returns ``logprobs``, ``values``, and ``entropy`` for the configured loss.

You can pick any keys inside ``forward_inputs`` as long as ``predict_action_batch`` stores everything ``default_forward`` needs. Perform model-specific action post-processing inside ``predict_action_batch`` so returned actions are directly executable by the environment instead of adding model branches to simulator ``prepare_actions`` methods.

Before registering the model, run a local CPU round-trip check that verifies output shapes, log-probability parity between rollout and training, and gradient flow:

.. code-block:: python

   torch.manual_seed(0)
   policy = TinyGaussianPolicy(obs_dim=8, action_dim=4)
   actions, result = policy.predict_action_batch({"states": torch.randn(2, 8)})
   out = policy(forward_type=ForwardType.DEFAULT, forward_inputs=result["forward_inputs"])

   assert actions.shape == (2, 4)
   assert out["logprobs"].shape == (2, 4)
   assert out["values"].shape == (2, 1)
   assert out["entropy"].shape == (2, 4)
   assert torch.allclose(out["logprobs"], result["prev_logprobs"], atol=1e-6)

   loss = -(out["logprobs"].mean() + 0.01 * out["entropy"].mean()) + out["values"].pow(2).mean()
   loss.backward()
   assert policy.actor_mean.weight.grad is not None
   print("Local check passed:", {k: tuple(v.shape) for k, v in out.items()})

Expected output:

.. code-block:: text

   Local check passed: {'logprobs': (2, 4), 'entropy': (2, 4), 'values': (2, 1)}

.. _out-of-tree-extensions:

2. Register the Model Builder
-----------------------------

Register a builder with ``register_model``. The builder takes ``(cfg, torch_dtype)`` and returns the instantiated model; for Hugging Face checkpoints, call ``from_pretrained(cfg.model_path, torch_dtype=torch_dtype, ...)`` and attach any ``processor`` inside the builder.

Calling ``register_model`` registers the string in ``SupportedModel`` so Hydra validation accepts it, and maps ``model_type`` to your builder in ``get_model``. Pass ``force=True`` to replace a built-in implementation while keeping its ``model_type``. Choose how you want to host your code:

.. tab-set::

   .. tab-item:: In-Tree (Inside RLinf)
      :sync: ext-in-tree

      Register the builder inside ``rlinf/models/__init__.py`` (so every worker imports it automatically), then check locally on CPU with ``load_to_device: False``:

      .. code-block:: python

         from omegaconf import OmegaConf

         from rlinf.config import SupportedModel
         from rlinf.models import get_model, register_model


         def build_my_model(cfg, torch_dtype):
             return TinyGaussianPolicy(
                 obs_dim=cfg.obs_dim,
                 action_dim=cfg.action_dim,
                 hidden_dim=cfg.get("hidden_dim", 64),
             ).to(dtype=torch_dtype)


         register_model("tiny_gaussian", build_my_model, category="embodied")

         assert SupportedModel("tiny_gaussian").value == "tiny_gaussian"
         cfg = OmegaConf.create(
             {
                 "model_type": "tiny_gaussian",
                 "obs_dim": 8,
                 "action_dim": 4,
                 "hidden_dim": 64,
                 "precision": "fp32",
                 "is_lora": False,
                 "load_to_device": False,
             }
         )
         model = get_model(cfg)
         assert isinstance(model, TinyGaussianPolicy)

   .. tab-item:: Out-of-Tree (External Repo)
      :sync: ext-out-of-tree

      You do not need to fork RLinf. Because Ray launches each rollout and actor worker in its own Python process, calling ``register_model`` only in your driver script does not reach workers. Put your registration inside a ``register()`` hook in your own package and export ``RLINF_EXT_MODULE`` before launching (see ``ClusterEnvVar.EXT_MODULE`` in ``rlinf/scheduler/cluster/cluster.py``):

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         from rlinf.models import register_model


         def build_my_model(cfg, torch_dtype):
             from my_pkg.policy import TinyGaussianPolicy

             return TinyGaussianPolicy(
                 obs_dim=cfg.obs_dim,
                 action_dim=cfg.action_dim,
                 hidden_dim=cfg.get("hidden_dim", 64),
             ).to(dtype=torch_dtype)


         def register():
             register_model("tiny_gaussian", build_my_model, category="embodied")

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

      RLinf imports this module and calls ``register()`` automatically in every worker process before loading configs or models.

      .. note::

         Standalone checkpoint tools such as ``python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf`` also load ``RLINF_EXT_MODULE`` before calling ``get_model``. Export it before running them when your ``model_type`` lives in an external package.

3. Add Hydra Model and FSDP Configuration
-----------------------------------------

Create a Hydra config under ``examples/embodiment/config/<name>.yaml`` (or a reusable model fragment under ``examples/embodiment/config/model/``) that selects your registered ``model_type`` and declares its hyperparameters:

.. code-block:: yaml

   actor:
     model:
       model_type: "tiny_gaussian"
       obs_dim: 8
       action_dim: 4
       hidden_dim: 64
       precision: "bf16"
       is_lora: False

When your architecture needs explicit FSDP sharding boundaries, set ``fsdp_config.wrap_policy``. RLinf applies custom rules first and otherwise falls back to ``_no_split_modules`` and ``_no_split_names``.

Built-in fallback rules live in ``get_fsdp_wrap_policy`` for FSDP1 and ``apply_fsdp2_to_model`` for FSDP2 (both in ``rlinf/hybrid_engines/fsdp/utils.py``):

.. code-block:: yaml

   actor:
     fsdp_config:
       wrap_policy:
         transformer_layer_cls_to_wrap:
           - "MyDecoderLayer"
         module_classes_to_wrap:
           - "MyVisionTower"
           - "MyProjector"
         no_split_names:
           - "value_head"

- ``transformer_layer_cls_to_wrap``: class names of main transformer blocks such as decoder or attention layers.
- ``module_classes_to_wrap``: class names of extra modules outside the main backbone such as vision encoders, projectors, or adapters.
- ``no_split_names``: fine-grained wrapping matched against each module's ``_fsdp_wrap_name`` attribute.

.. _refl-model-interface:

Train from Differentiable Rewards
---------------------------------

ReFL connects a model that generates differentiable samples to a scorer that rewards each sample. Reward gradients pass through the samples to the model's trainable parameters.

Implement ``refl_forward(forward_inputs, xt_source="rollout", **kwargs)`` and return a dict containing ``samples``, a tensor with the batch dimension first. The model handles state sampling, time units, noising, and decoding; its sample layout must match the scorer. ``BasePolicy.forward`` calls this method for ``ForwardType.REFL``. A custom ``forward`` must support the same dispatch.

The actor reads ``xt_source`` from ``algorithm.refl_xt_source``. Return ``forward_inputs`` alongside ``samples`` to set the scorer context; the default is the original input. ``scorer(samples, forward_inputs)`` returns rewards of shape ``[B]``, with higher values preferred. Freeze the scorer's parameters and preserve gradients through its input samples.

SD3 takes ``forward_inputs={"prompts": prompts}``, where ``prompts`` is a list of strings. It samples with its current weights and passes the raw prompts to the ImageReward scorer for tokenization. To supply an existing state, pass ``x_t`` and ``timesteps`` in ``refl_inputs``, and ``prompt_embeds`` and ``pooled_prompt_embeds`` in ``forward_inputs``. SD3 uses times in ``[0, 1]``, with 0 for data and 1 for noise.

Register a scorer builder with ``register_refl_scorer`` and select it through ``actor.refl_reward_model.type``. The builder receives the full ``actor.refl_reward_model`` config and the actor device, and returns a scorer. Save this extension module as ``my_refl_ext.py`` to register ImageReward:

.. code-block:: python

   # my_refl_ext.py
   from rlinf.algorithms.refl_scorers import register_refl_scorer


   def build_image_scorer(cfg, device):
       from rlinf.envs.sim.diffusion.rewards.visual.image_reward import ImageRewardScorer

       return ImageRewardScorer.from_config(cfg, device)


   def register():
       register_refl_scorer("custom_image_reward", build_image_scorer)

Prepare the models, data, and launch-argument array from the :doc:`SD3 recipe </rst_source/examples/embodied/refl>`. Replace ``<ext_dir>`` with the directory containing ``my_refl_ext.py`` and launch training:

.. code-block:: bash

   export PYTHONPATH="<ext_dir>:$PYTHONPATH"
   export RLINF_EXT_MODULE=my_refl_ext
   rlinf train sd3_refl_imagereward \
     "${REFL_ARGS[@]}" \
     actor.refl_reward_model.type=custom_image_reward

Each worker imports ``RLINF_EXT_MODULE`` and calls ``register()``. To use your own scorer, change how the builder constructs it.

Per-Wrapper Mixed Precision
---------------------------

Both FSDP1 and FSDP2 use ``mixed_precision`` as the global default policy. Define wrapper groups in ``wrappers``, precision policies in ``mixed_precision_policies``, and bind them in ``mixed_precision_rules`` to override the default for selected modules.

Using ``mixed_precision_rules`` requires ``amp_autocast.enabled: false`` and ``disable: false``.

.. tab-set::

   .. tab-item:: FSDP1
      :sync: fsdp-mp-fsdp1

      This Pi05 example keeps precision-sensitive modules in FP32 while running the rest of the model in BF16. For OpenPI, set ``actor.model.precision: fp32`` for original parameters and ``actor.model.openpi.embed_dtype: bf16`` for backbone activations and residuals.

      .. code-block:: yaml

         actor:
           fsdp_config:
             strategy: fsdp
             sharding_strategy: no_shard
             use_orig_params: true
             mixed_precision:
               param_dtype: bf16
               reduce_dtype: fp32
               buffer_dtype: fp32
               cast_forward_inputs: false
               cast_root_forward_inputs: false
             wrappers:
               projections:
                 wrap_names: [action_in_proj, action_out_proj, time_mlp_in, time_mlp_out]
               norms:
                 module_classes: [RMSNorm]
               vision_embedding:
                 module_names: [img, img.stem]
               vision_mlps:
                 module_names: ["img.encoder.layers.*.mlp"]
                 wrap_mode: subtree
             mixed_precision_policies:
               fp32:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 buffer_dtype: fp32
                 cast_forward_inputs: true
               fp32_preserve_inputs:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 buffer_dtype: fp32
                 cast_forward_inputs: false
             mixed_precision_rules:
               projections: fp32
               norms: fp32_preserve_inputs
               vision_embedding: fp32_preserve_inputs
               vision_mlps: fp32
             amp_autocast:
               enabled: false

   .. tab-item:: FSDP2
      :sync: fsdp-mp-fsdp2

      Under FSDP2, each named policy maps directly to PyTorch's ``MixedPrecisionPolicy``. Set optional ``output_dtype`` to cast a unit's forward outputs, or omit it to keep the module's native output dtype. Models implementing a custom ``apply_fsdp2`` hook bypass ``apply_fsdp2_to_model`` and named wrappers.

      .. code-block:: yaml

         actor:
           fsdp_config:
             strategy: fsdp2
             mixed_precision:
               param_dtype: bf16
               reduce_dtype: fp32
               cast_forward_inputs: true
             wrappers:
               norms:
                 module_classes: [RMSNorm]
               head_group:
                 module_names: [head]
                 wrap_mode: subtree
             mixed_precision_policies:
               fp32:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 output_dtype: fp32
                 cast_forward_inputs: true
               fp32_preserve_inputs:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 cast_forward_inputs: false
             mixed_precision_rules:
               norms: fp32_preserve_inputs
               head_group: fp32
             amp_autocast:
               enabled: false

Choose one selector per wrapper:

- ``module_names``: matches exact module paths or globs such as ``img.encoder.layers.*.mlp``.
- ``module_classes``: accepts short or qualified Python class names, using the same resolver as ``wrap_policy.module_classes_to_wrap``.
- ``wrap_names``: matches existing ``_fsdp_wrap_name`` tags (Pi05 sets these on its projection modules during initialization).

Set ``wrap_mode`` to control wrapper boundaries:

- ``individual`` (default): wrap each match and retain automatic child wrapping.
- ``subtree``: wrap each match's complete subtree with no inner wrappers.
- ``combined``: wrap all matches under their existing common parent with no inner wrappers; all parameters and buffers under that parent must be covered.

Wrappers without a binding—including automatically wrapped children under ``individual``—inherit the global policy instead of an enclosing wrapper's override. Subtree and combined boundaries must not overlap other explicit wrappers. Both global and named policies default to ``cast_forward_inputs: true``; set it to ``false`` when the module casts inputs itself, such as OpenPI ``RMSNorm``.

Under FSDP2 (PyTorch >= 2.7), configure ``ignored_module_classes`` under ``fsdp_config`` or ``fsdp_config.wrap_policy``; PyTorch < 2.7 warns and ignores it. An individual wrapper may enclose an ignored submodule by forwarding ``ignored_params``, whereas targeting one directly or enclosing it in a subtree or combined wrapper is rejected.

FSDP1 and FSDP2 differ in policy fields and parameter constraints:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Aspect
     - FSDP1 (``strategy: fsdp``)
     - FSDP2 (``strategy: fsdp2``)
   * - Named policy dtypes
     - Requires ``param_dtype``, ``reduce_dtype``, and ``buffer_dtype``.
     - Requires ``param_dtype`` and ``reduce_dtype``; optional ``output_dtype``.
   * - Original parameter dtypes
     - Every parameter in a wrapper must share the same original dtype.
     - Every parameter in a wrapper must share one original dtype on PyTorch < 2.8; on PyTorch >= 2.8, only trainable parameters must match, so mixed-dtype frozen parameters and all-frozen mixed-dtype wrappers are allowed.
   * - Mixed ``requires_grad``
     - Requires ``use_orig_params: true``.
     - Supported natively.
   * - Root input casting
     - Set both global ``cast_forward_inputs: false`` and ``cast_root_forward_inputs: false`` to keep FP32 model inputs uncast (for example, Pi05 actions and timesteps).
     - Set global ``cast_forward_inputs: false`` instead; ``cast_root_forward_inputs`` is rejected.
   * - Buffers
     - ``buffer_dtype`` sets floating-point compute precision. Full and sharded checkpoints restore original buffer dtypes, whereas ``LOCAL_STATE_DICT`` and ``summon_full_params()`` do not.
     - No ``buffer_dtype`` option in ``MixedPrecisionPolicy``; rejected in named policies and ignored in global ``mixed_precision`` (for compatibility with shared templates).
   * - Low-precision gradients
     - Supports ``keep_low_precision_grads`` (defaults to ``false``).
     - Unsupported; rejected in both global and named policies.

Retaining Low-Precision Gradients (FSDP1)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under FSDP1, ``keep_low_precision_grads`` defaults to ``false`` in both global and named policies, converting gradients back to original parameter dtypes for the optimizer. Setting it to ``true`` reduces gradient storage: sharded strategies and CPU parameter offload keep gradients in the compute dtype (``param_dtype``, or original dtype when unset), while ``no_shard`` without CPU offload keeps the effective reduction dtype.

Pair ``no_shard`` with ``FP32MasterAdamW`` (``actor.optim.use_fp32_master_params: true``) to update parameters from lower-precision gradients across the whole actor:

.. code-block:: yaml

   actor:
     model:
       precision: fp32
     optim:
       use_fp32_master_params: true
     fsdp_config:
       strategy: fsdp
       sharding_strategy: no_shard
       mixed_precision:
         param_dtype: bf16
         reduce_dtype: bf16
         buffer_dtype: fp32
         keep_low_precision_grads: true

You can also set ``keep_low_precision_grads: true`` on specific entries in ``mixed_precision_policies``. ``FP32MasterAdamW`` preserves parameter groups and optimizer settings, casts gradients to FP32 during updates, maintains FP32 optimizer states, and keeps an FP32 master copy for BF16/FP16 original parameters. With native ``AdamW``, leave ``keep_low_precision_grads: false``.

Mirroring Policies onto Unsharded Models (FSDP1)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Unsharded rollout replicas and off-policy NFT reference models do not run inside FSDP1 wrappers, so they need the FSDP1 actor's exact wrapper parameter dtypes, buffer dtypes, and input-cast pre-hooks before weight synchronization. Build the unsharded model with the actor's original parameter dtypes and call ``apply_mixed_precision(model, actor_cfg)`` in ``rlinf/hybrid_engines/fsdp/mixed_precision.py`` before syncing weights.

Because rollout workers call policy task methods rather than ``model.forward``, root input casting cannot run on the unsharded model; global ``mixed_precision.cast_forward_inputs`` and ``mixed_precision.cast_root_forward_inputs`` must stay ``false`` whenever a root ``param_dtype`` is set.

To opt another FSDP1 model into ``rollout.match_actor_precision``, register it with ``supports_rollout_precision_match=True`` (and an optional ``validate_rollout_precision_cfg`` hook for extra activation dtypes) via ``register_model`` in ``rlinf/models/__init__.py``, and satisfy the validation contract below (see :ref:`Align rollout and actor FSDP mixed precision <openpi-rollout-precision>`):

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Requirement
     - Contract
   * - Task and mode
     - ``runner.task_type`` in ``embodied`` or ``offline``, with ``runner.only_eval=False`` (not ``embodied_eval``).
   * - Backends
     - ``rollout.rollout_backend='huggingface'``, ``actor.training_backend='fsdp'``, and ``actor.fsdp_config.strategy='fsdp'``.
   * - AMP and root input casts
     - ``actor.fsdp_config.amp_autocast.enabled=False``; when a root ``param_dtype`` is set, both global ``mixed_precision.cast_forward_inputs`` and ``mixed_precision.cast_root_forward_inputs`` must be ``False``.
   * - Model and weight-sync dtypes
     - ``rollout.model.precision`` (if set) matches ``actor.model.precision``, any model-specific activation dtype (such as OpenPI ``embed_dtype``) matches the actor's effective dtype, and ``weight_syncer.bucket.bucket_dtype`` is ``null`` or ``fp32`` for bucket sync.

In off-policy NFT (``tau < 1.0``), ``EmbodiedNFTFSDPPolicy`` automatically applies ``apply_mixed_precision`` to its cached reference model for models registered with ``supports_rollout_precision_match=True`` whenever the actor uses FSDP1 mixed precision or wrapper rules with AMP and root input casting disabled, independent of ``rollout.match_actor_precision``.
