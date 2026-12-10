Model-Based Reward
==================

Train and deploy learned reward models for embodied RL in RLinf, or plug in a custom reward model class. Choose the path that fits your task:

- **Path A: Implement and register a custom reward model** — subclass ``BaseRewardModel`` and register it via ``register_reward_model``, or register custom VLM input builders and output parsers on top of the built-in VLM reward models.
- **Path B: Train and use built-in reward models** — collect trajectories, preprocess them, train a ResNet binary image classifier or fine-tune a VLM reward model (single-frame, history-window VLM Trend, or Success + Potential shaped VLM), and wire it into simulation or real-world RL.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Workflow
     - What It Covers
     - Jump To
   * - Custom reward model
     - Subclassing ``BaseRewardModel``, registering with ``register_reward_model``, or adding VLM input builder and parser plugins
     - :ref:`1. Custom Reward Model <custom-reward-model>`
   * - Built-in simulation workflow
     - Episode collection, preprocessing, ResNet / VLM Trend / Success + Potential training, and online RL inference (local Hugging Face or SGLang API)
     - :ref:`2. Built-In Simulation Workflow <sim-reward-model>`
   * - Built-in real-world workflow
     - Franka keyboard-labeled or fixed-pose data collection, dataset conversion, training, and live teleop reward inference
     - :ref:`3. Built-In Real-World Workflow <realworld-reward-model>`
   * - Rule-based text rewards
     - Deterministic rewards for reasoning and agentic tasks via ``register_reward``
     - :doc:`Rule-Based Reward <rule_reward>`

.. _custom-reward-model:

1. Custom Reward Model
----------------------

To add a new learned reward model architecture, subclass ``BaseRewardModel`` and register the class or a lazy loader with ``register_reward_model``. Lookup via ``get_reward_model_class`` loads ``RLINF_EXT_MODULE`` automatically.

Implement the Reward Model Class
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create a module in your own package (or under ``rlinf/models/embodiment/reward/`` for in-tree models) and implement two methods: ``forward`` (returning a dict with loss, accuracy, and probabilities) and ``compute_reward`` (no-gradient inference returning a ``[B]`` or ``[B, 1]`` tensor).

When training with ``FSDPRewardWorker`` and ``RewardBinaryDataset``, ``forward`` receives image batches of shape (B, C, H, W) as ``input_data``; the compact vector example below uses ``state_dim`` inputs so you can test the interface on CPU without image assets:

.. code-block:: python

   # my_pkg/my_reward_model.py
   from typing import Any, Optional

   import torch
   import torch.nn as nn
   import torch.nn.functional as F
   from omegaconf import DictConfig

   from rlinf.models.embodiment.reward import BaseRewardModel


   class MyRewardModel(BaseRewardModel):
       def __init__(self, cfg: DictConfig):
           super().__init__(cfg)
           self.head = nn.Linear(cfg.state_dim, 1)

       def forward(
           self,
           input_data: torch.Tensor,
           labels: Optional[torch.Tensor] = None,
       ) -> dict[str, Any]:
           logits = self.head(input_data).squeeze(-1)
           probs = torch.sigmoid(logits)
           loss = F.binary_cross_entropy_with_logits(logits, labels.float())
           preds = (probs >= 0.5).long()
           acc = (preds == labels.long()).float().mean()
           return {"loss": loss, "accuracy": acc, "probabilities": probs}

       @torch.no_grad()
       def compute_reward(self, observations: dict[str, Any]) -> torch.Tensor:
           logits = self.head(observations["states"]).squeeze(-1)
           return torch.sigmoid(logits)

Register the Reward Model
^^^^^^^^^^^^^^^^^^^^^^^^^

.. tab-set::

   .. tab-item:: In-Tree (Inside RLinf)
      :sync: ext-in-tree

      Add a lazy import entry to ``_REWARD_MODEL_IMPORTS`` in ``rlinf/models/embodiment/reward/__init__.py`` so it is registered automatically at import time:

      .. code-block:: python

         _REWARD_MODEL_IMPORTS = {
             # ...
             "my_reward": (
                 "rlinf.models.embodiment.reward.my_reward_model",
                 "MyRewardModel",
             ),
         }

   .. tab-item:: Out-of-Tree (External Repo)
      :sync: ext-out-of-tree

      Call ``register_reward_model`` inside your package's ``register()`` hook and export ``RLINF_EXT_MODULE`` before launching (see :ref:`out-of-tree-extensions`). Pass either the class directly or a zero-argument lazy loader callable, and pass ``force=True`` if you need to override an existing entry:

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         from rlinf.models.embodiment.reward import register_reward_model


         def _load_my_reward():
             from my_pkg.my_reward_model import MyRewardModel

             return MyRewardModel


         def register():
             register_reward_model("my_reward", _load_my_reward)

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

Select in YAML and Verify
^^^^^^^^^^^^^^^^^^^^^^^^^

Select the registered name under ``reward.model.model_type`` for online RL (``EmbodiedRewardWorker``) or under ``actor.model.model_type`` for reward training (``FSDPRewardWorker`` via ``bash examples/reward/run_reward_training.sh``):

.. code-block:: yaml

   # Online RL inference (EmbodiedRewardWorker)
   reward:
     use_reward_model: True
     model:
       model_type: "my_reward"
       state_dim: 16

   # Reward model training (FSDPRewardWorker)
   actor:
     model:
       model_type: "my_reward"
       state_dim: 16

Verify class lookup, training ``forward``, and ``compute_reward`` locally on CPU:

.. code-block:: bash

   python -c '
   import torch
   from omegaconf import OmegaConf
   from rlinf.models.embodiment.reward import get_reward_model_class

   cls = get_reward_model_class("my_reward")
   model = cls(OmegaConf.create({"state_dim": 16}))
   out = model(torch.zeros(4, 16), labels=torch.ones(4))
   assert {"loss", "accuracy", "probabilities"} <= set(out)
   rewards = model.compute_reward({"states": torch.zeros(4, 16)})
   assert rewards.shape == (4,)
   print("Reward model check passed:", tuple(rewards.shape))
   '

Expected output:

.. code-block:: text

   Reward model check passed: (4,)

Custom VLM Input Builders and Parsers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If your custom reward uses a VLM backbone and only changes prompt formatting or output parsing, keep ``model_type`` set to ``"vlm"``, ``"buffered_vlm"``, or ``"shaped_vlm"`` (or use the API reward worker) and register plugins instead of writing a new model class.

Both plugin registries load ``RLINF_EXT_MODULE`` automatically on lookup and support ``force=True`` overrides:

- Subclass ``BaseInputBuilder`` from ``rlinf.models.embodiment.reward.vlm_reward_utils.input_builder``, decorate it with ``@register_input_builder("<name>")``, and set ``reward.model.input_builder_name``.
- Subclass ``BaseRewardParser`` from ``rlinf.models.embodiment.reward.vlm_reward_utils.reward_parser``, decorate it with ``@register_reward_parser("<name>")``, and set ``reward.model.reward_parser_name``.
- For out-of-tree plugins, import the plugin module inside your ``RLINF_EXT_MODULE`` ``register()`` hook so the decorators run:

.. code-block:: python

   # my_pkg/rlinf_ext.py
   def register():
       import my_pkg.vlm_plugins  # runs @register_input_builder / @register_reward_parser


.. _sim-reward-model:

2. Built-In Simulation Workflow
-------------------------------

The full workflow has four stages:

1. Data collection: collect raw episode data during RL runs.
2. Dataset conversion: convert raw episodes into either image classification data or VLM SFT data.
3. Reward model training: train a ResNet reward model or fine-tune a VLM reward model.
4. Reward model inference in RL: plug the trained model into online rollout and use it in final reward computation.

1. Data Collection
^^^^^^^^^^^^^^^^^^

Reward model training data is typically built from episode-level data collection. RLinf provides
a unified collection wrapper, and the related usage is documented in :doc:`the data collection tutorial <../guides/data_collection>`.

For reward model use cases, we recommend saving raw episodes in ``pickle`` format first, then converting
them into processed training splits with the preprocessing script.

1.1 Enable Data Collection
""""""""""""""""""""""""""

Enable ``data_collection`` under ``env.eval`` in your YAML config (use ``env.train`` for training episodes):

.. code-block:: yaml

   env:
     eval:
       data_collection:
         enabled: True
         save_dir: ${runner.logger.log_path}
         export_format: pickle_episode
         only_success: False

After training or evaluation starts, each ``export_format: pickle_episode`` episode is written as an individual ``.pkl`` file under ``{save_dir}/pickle_episode/`` for later offline preprocessing.

For ResNet rewards, ``maniskill_ppo_mlp_collect`` is a ready-to-run collection config. It
trains a state-based MLP PPO policy on ManiSkill PickCube and, during the periodic evaluation
(every ``runner.val_check_interval`` steps), collects RGB episodes in ``pickle`` format, keeping
only successful ones (``only_success: True``):

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh maniskill_ppo_mlp_collect

For VLM Trend rewards, RLinf also provides a ready-to-run collection config:

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh maniskill_ppo_mlp_vlm_trend_reward_collect

This config keeps ``reward.use_reward_model: false`` and enables data collection on the
evaluation environment. The saved episodes include the dual-view image observations
used later by the VLM pipeline, such as ``main_images`` and ``extra_view_images``.

1.2 Preprocess into a ResNet Reward Dataset
"""""""""""""""""""""""""""""""""""""""""""

Raw ``pickle`` files cannot be consumed by reward model training directly. Use
``examples/reward/preprocess_reward_dataset.py`` to convert collected ``.pkl`` episodes into
``.pt`` files that can be loaded by ``RewardBinaryDataset``. The script extracts
``main_images`` from observations and builds binary labels from per-step
``info["success"]``.

Example:

.. code-block:: bash

   python -m examples.reward.preprocess_reward_dataset \
       --raw-data-path logs/xxx/pickle_episode \
       --output-dir logs/xxx/processed_reward_data

By default, this produces:

.. code-block:: text

   logs/xxx/processed_reward_data/
   ├── train.pt
   └── val.pt

The generated ``.pt`` files follow the canonical ``RewardDatasetPayload`` schema:

.. code-block:: python

   {
       "images": list[torch.Tensor],
       "labels": list[int],
       "metadata": dict[str, Any],
   }

Where:

- ``images`` stores the training images.
- ``labels`` stores the binary labels.
- ``metadata`` stores source path, sampling arguments, split ratio, and related preprocessing info.

``RewardBinaryDataset`` then loads these ``train.pt`` / ``val.pt`` files directly.

1.3 Convert into a VLM Trend Reward Dataset
""""""""""""""""""""""""""""""""""""""""""""""""

VLM Trend reward uses short dual-view history windows rather than single images. Use
``examples/reward/vlm_trend/preprocess_reward_dataset.py`` to slice collected
episodes into 5-frame windows, extract ``main_images`` and ``extra_view_images``,
and assign each window one of ``positive``, ``negative``, or ``unclear``.

Example:

.. code-block:: bash

   python -m examples.reward.vlm_trend.preprocess_reward_dataset \
       --raw-data-path logs/xxx/pickle_episode \
       --output-dir logs/xxx/processed_vlm_trend_reward_data \
       --window-size 5 \
       --stride 1 \
       --delta-threshold 0.05

By default, this produces JSONL manifests and per-sample pickle files:

.. code-block:: text

   logs/xxx/processed_vlm_trend_reward_data/
   ├── dataset_info.json
   ├── train/
   │   ├── segments.jsonl
   │   └── pkl/
   └── eval/
       ├── segments.jsonl
       └── pkl/

The train/eval split is done by episode, so windows from the same episode are not
mixed across splits.

2. Reward Model Training
^^^^^^^^^^^^^^^^^^^^^^^^

RLinf supports two reward training paths. ``examples/reward/run_reward_training.sh``
trains the ResNet image reward model, while ``examples/sft/run_vlm_sft.sh``
fine-tunes a VLM reward model such as the VLM Trend reward model.

2.1 Online Reward Model Types
"""""""""""""""""""""""""""""

The embodied reward worker selects an implementation via ``reward.model.model_type``. Custom models can be registered via ``register_reward_model``; built-in types in ``rlinf/models/embodiment/reward/__init__.py`` are:

- ``resnet``: single-frame binary classifier; outputs sigmoid probabilities.
- ``robotwin_t5``: single-frame success classifier conditioned on the task
  instruction (T5 encoding); used by the :doc:`BWM example <../examples/embodied/bwm>`.
- ``vlm``: runs a VLM on the current observation (step/terminal timing depends on ``reward_mode``).
- ``buffered_vlm``: runs a VLM on history windows from the env worker; prompt, video
  layout, and scalar mapping come from ``input_builder_name`` / ``reward_parser_name``.
  Standard VLM Trend reward is ``buffered_vlm`` plus the
  ``vlm_trend_reward_*`` plugins.
- ``shaped_vlm``: loads separate Potential and Success LoRA adapters, applies the
  scalar potential head, and keeps episode-local shaping state.

2.2 Fine-Tune the ResNet Reward Model
"""""""""""""""""""""""""""""""""""""

2.2.1 Configure ResNet Dataset Paths
........................................

Before training, edit ``examples/reward/config/reward_training.yaml`` so it points to your processed splits:

.. code-block:: yaml

   data:
     train_data_paths: "logs/processed_reward_data/train.pt"
     val_data_paths: "logs/processed_reward_data/val.pt"

.. note::

   ``run_reward_training.sh`` prepares the launch command and log directory;
   dataset paths come from ``data.train_data_paths`` and ``data.val_data_paths``
   in ``reward_training.yaml``.

2.2.2 Configure the ResNet Model
....................................

For the ResNet path, set ``actor.model.model_type`` to ``"resnet"``:

.. code-block:: yaml

   actor:
     model:
       model_type: "resnet"
       arch: "resnet18"
       pretrained: False
       image_size: [3, 224, 224]

If you want to continue training from existing weights, set ``model_path`` to a checkpoint.
If you want to train from scratch, keep ``model_path: null``.

2.2.3 Launch ResNet Training
................................

Launch ResNet reward model training:

.. code-block:: bash

   bash examples/reward/run_reward_training.sh

Training logs are written to a newly created ``logs/<timestamp>-reward_training`` directory.

Checkpoints are saved under ``<runner.logger.log_path>/<runner.logger.experiment_name>/checkpoints/``:
``global_step_<N>/`` every ``runner.save_interval`` steps, and ``best_model/`` whenever the
validation accuracy improves (this requires ``runner.early_stop``). To use the trained model in
RL, set ``reward.model.model_path`` to the weights file, for example:

.. code-block:: text

   logs/<timestamp>-reward_training/reward_training/checkpoints/best_model/actor/model_state_dict/full_weights.pt

2.3 Fine-Tune the VLM Trend Reward Model
""""""""""""""""""""""""""""""""""""""""""""""""

After converting collected episodes with ``examples/reward/vlm_trend/preprocess_reward_dataset.py``,
point ``VLM_TREND_REWARD_DATA_ROOT`` to the processed output root and launch VLM SFT:

.. code-block:: bash

   export VLM_TREND_REWARD_DATA_ROOT=/path/to/processed_vlm_trend_reward_data
   bash examples/sft/run_vlm_sft.sh qwen3vl_sft_vlm_trend_reward

The corresponding config reads the JSONL manifests and per-sample pickle files:

.. code-block:: yaml

   data:
     type: vlm
     dataset_name: "vlm_trend_reward_sft"
     train_data_paths: "${oc.env:VLM_TREND_REWARD_DATA_ROOT}/train/segments.jsonl"
     val_data_paths: "${oc.env:VLM_TREND_REWARD_DATA_ROOT}/eval/segments.jsonl"
     video_root: "${oc.env:VLM_TREND_REWARD_DATA_ROOT}"
     video_nframes: 5

   actor:
     model:
       model_type: qwen3_vl
       model_path: /path/to/Qwen3-VL-4B-Instruct
       attn_implementation: flash_attention_2
       is_lora: true
       lora_rank: 16

The trained LoRA checkpoint can then be passed to the online reward config through
``reward.model.lora_path``.

2.3.1 Train the Success + Potential Branch
.............................................

Train this branch when you need a sparse terminal bonus and dense progress
shaping from the same VLM. Keep the four stages in order:

#. Train a state-success teacher from rollout states.
#. Train separate Success and Potential LoRA adapters.
#. Freeze the Potential adapter, extract its prompt features, and train a scalar head.
#. Combine one-shot Success bonus with potential-difference shaping online.

Configure the pipeline paths in YAML before running the stages:

.. list-table::
   :header-rows: 1
   :widths: 34 32 34

   * - Config
     - Fields to set
     - Notes
   * - ``examples/reward/vlm_trend/config/pipeline.yaml``
     - ``paths.raw_data_root``, ``paths.pipeline_root``, ``paths.model_path``, ``paths.potential_checkpoint`` (after Potential SFT), ``auxiliary.teacher.raw_data_paths``
     - Teacher, feature, and scalar-head paths reuse these via YAML references; replace ``raw_data_paths`` with your collected checkpoint directories.
   * - ``examples/sft/config/vlm_trend_success_sft.yaml``
     - ``paths.pipeline_root``, ``paths.model_path``
     - Data and output paths are derived in YAML.
   * - ``examples/sft/config/vlm_trend_potential_sft.yaml``
     - ``paths.pipeline_root``, ``paths.model_path``
     - Data and output paths are derived in YAML.

Train the teacher from the checkpoint directories listed under
``auxiliary.teacher.raw_data_paths`` in ``pipeline.yaml``:

.. code-block:: bash

   python -m examples.reward.vlm_trend.train_auxiliary auxiliary.stage=teacher

Build the two datasets. Repeat ``--raw-data-path`` for every collected
checkpoint directory; the abbreviated example below shows the argument shape:

.. code-block:: bash

   python -m examples.reward.vlm_trend.preprocess_terminal_success \
     --raw-data-path /path/to/vlm_trend_uniform_collection/step0 \
     --raw-data-path /path/to/vlm_trend_uniform_collection/step20 \
     --output-dir /path/to/vlm_trend_success_potential/success_data

   python -m examples.reward.vlm_trend.preprocess_potential \
     --raw-data-path /path/to/vlm_trend_uniform_collection/step0 \
     --raw-data-path /path/to/vlm_trend_uniform_collection/step20 \
     --value-checkpoint /path/to/vlm_trend_success_potential/teacher/best.pt \
     --output-dir /path/to/vlm_trend_success_potential/potential_data

Terminal-success preprocessing keeps online-matched ``0``/``1`` windows without
balanced sampling. Both branches stop at the first successful transition, matching
the online environment termination boundary. Potential preprocessing uses the
teacher to emit absolute potential digits and ``up``/``same``/``down`` progress
pairs.

Train the two adapters with the Success and Potential SFT configs:

.. code-block:: bash

   bash examples/sft/run_vlm_sft.sh vlm_trend_success_sft
   bash examples/sft/run_vlm_sft.sh vlm_trend_potential_sft

Set ``paths.potential_checkpoint`` in ``pipeline.yaml`` to the selected Potential
VLM SFT weights file (typically
``.../global_step_*/actor/model_state_dict/full_weights.pt``). A PEFT adapter
directory containing ``adapter_config.json`` is also accepted.

Feature extraction uses RLinf placement. To restrict it to one GPU, set:

.. code-block:: yaml

   cluster:
     component_placement:
       feature_extractor: 0  # use all for every available accelerator

RLinf derives each shard's rank and world size from this placement. The Python
entrypoint processes both splits and both sample types:

.. code-block:: bash

   python -m examples.reward.vlm_trend.extract_potential_features
   python -m examples.reward.vlm_trend.train_auxiliary auxiliary.stage=scalar_head

Use the existing ``eval/eval_accuracy`` to select the Success adapter and
``model_potential`` from ``scalar_head/metrics.jsonl`` to select the scalar head.

3. Reward Model Inference in RL
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Example configs for integrating a reward model into RL (keeping the policy on state observations and the reward model on image or VLM observations):

.. list-table::
   :header-rows: 1
   :widths: 34 14 52

   * - Reward model / Backend
     - Algorithm
     - Config
   * - ResNet (local)
     - PPO
     - ``examples/embodiment/config/maniskill_ppo_mlp_resnet_reward.yaml``
   * - ResNet (local)
     - Async SAC
     - ``examples/embodiment/config/maniskill_sac_mlp_resnet_reward_async.yaml``
   * - VLM Trend (local Hugging Face)
     - PPO
     - ``examples/embodiment/config/maniskill_ppo_mlp_vlm_trend_reward.yaml``
   * - VLM Trend (SGLang API)
     - PPO
     - ``examples/embodiment/config/maniskill_ppo_mlp_vlm_trend_reward_sglang.yaml``
   * - Success + Potential VLM (local Hugging Face)
     - PPO
     - ``examples/embodiment/config/maniskill_ppo_mlp_shaped_vlm.yaml``

3.1 Key Config Fields
"""""""""""""""""""""

Reward-model-related settings live under the ``reward`` section:

.. code-block:: yaml

   reward:
     use_reward_model: True
     group_name: "RewardGroup"
     reward_mode: "terminal"   # or "per_step" / "history_buffer"
     reward_threshold: 0.5
     reward_weight: 1.0
     env_reward_weight: 0.0

     model:
       model_path: /path/to/reward_model_checkpoint
       model_type: "resnet"    # or "vlm" / "buffered_vlm" / "shaped_vlm"

Where:

- ``reward_mode`` accepts ``"per_step"``, ``"terminal"``, or ``"history_buffer"``: run inference every step, only on terminal frames, or on history windows.
- ``reward_weight`` and ``env_reward_weight`` control how learned reward and environment reward are combined.
- ``reward_threshold`` applies only to ``model_type: resnet``: sigmoid probabilities below the threshold are set to ``0``.
  For ``buffered_vlm`` / VLM Trend reward, scalar rewards come from ``reward_parser_params``.
  For ``shaped_vlm``, they come from potential differences and the one-shot success bonus.
  The top-level ``reward_threshold`` is not read by either VLM path.
- ``model_path`` points to the reward model checkpoint used for online inference.
  For ``model_type: resnet``, it is the weights file itself, such as
  ``checkpoints/best_model/actor/model_state_dict/full_weights.pt`` from section 2.2.3.
  With ``model_path: null``, as shipped in ``maniskill_ppo_mlp_resnet_reward.yaml``,
  no trained weights are loaded.

3.2 Worker Interaction During Rollout
"""""""""""""""""""""""""""""""""""""

During online RL, the ``env``, ``rollout``, and ``reward`` workers collaborate as follows:

.. code-block:: text

   Env worker
      | 1. Interacts with the environment and gets obs / env reward / done
      | 2. Sends obs to the Rollout worker to produce actions
      | 3. When reward model is enabled, sends a reward input dict to the Reward worker
      v
   Reward worker
      | 4. Runs compute_reward(...) and returns reward model output
      v
   Env worker
      | 5. Receives bootstrap values from the Rollout worker
      | 6. Combines env reward with reward model output
      v
   Final reward -> stored in rollout results and used by later RL updates

In the implementation, ``EnvWorker`` requests reward model outputs during rollout and then computes the final reward centrally.

3.3 Final Reward Computation
""""""""""""""""""""""""""""

When the reward channel is enabled, ``EnvWorker`` first fetches ``reward_model_output``,
then merges it with the original environment reward inside ``compute_bootstrap_rewards``:

.. code-block:: python

   reward = env_reward_weight * env_reward + reward_weight * reward_model_output

If bootstrap is enabled by the algorithm config, RLinf may also add bootstrap values to the last step reward.

From a system perspective, the reward model does not replace the original bootstrap reward. Instead, it is
an additional reward source inside the env worker and participates in final reward construction.

3.4 Deploy VLM Trend Reward for MLP RL
""""""""""""""""""""""""""""""""""""""""""""""""

For VLM reward inference, install embodied dependencies with VLM reward support:

.. code-block:: bash

   bash requirements/install.sh embodied --env maniskill_libero --model qwen3_vl \
     --torch 2.8.0 --sglang 0.5.4 --transformers 4.57.1

Before deploying any of the reward methods below, warm up the MLP policy with
ManiSkill's dense environment reward using ``maniskill_ppo_mlp`` with
``reward.use_reward_model: false``. This is a shared prerequisite for local
VLM Trend, local Success + Potential, and SGLang API inference. Evaluate saved
checkpoints on the same 1,024 fixed reset states over 50-step episodes, and
select one with ``eval/success_at_end`` around 50% before starting reward-model
PPO:

.. code-block:: bash

   export EMBODIED_PATH="$(pwd)/examples/embodiment"
   python -m examples.embodiment.train_embodied_agent \
     --config-path config \
     --config-name maniskill_ppo_mlp \
     runner.max_steps=60 runner.save_interval=5 runner.val_check_interval=5 \
     env.eval.total_num_envs=1024

This command saves and evaluates checkpoints every 5 PPO steps. Extend
``runner.max_steps`` if needed to reach the target; select the checkpoint by
its measured success rate rather than its training step. Set the selected
policy weights for the deployment commands below:

.. code-block:: bash

   export POLICY_CHECKPOINT="/path/to/evaluated_approximately_50pct/actor/model_state_dict/full_weights.pt"

The Trend launch commands pass this path through ``runner.ckpt_path``. For
Success + Potential, set ``vlm_trend_paths.policy_checkpoint`` to the same path.

Standard VLM Trend reward uses ``model_type: buffered_vlm`` with
``vlm_trend_reward_input_builder`` and ``vlm_trend_reward_parser``. The Success +
Potential recipe uses ``model_type: shaped_vlm`` for local inference. API inference
continues to support only ``buffered_vlm``.

Both local VLM Trend paths use history-window reward inputs. The standard path uses:

- ``input_builder_name: vlm_trend_reward_input_builder``
- ``reward_parser_name: vlm_trend_reward_parser``
- ``reward_mode: history_buffer`` and ``history_buffers`` (dual-view 5-frame windows)
- ``interval_reward``: default scalar when the history window is not yet valid (usually ``0.0``)

.. note::

   With ``reward_mode: history_buffer``, the env worker sends ``history_input`` to the
   reward worker **every step**. When ``min_history_size`` is not met,
   the reward worker returns ``interval_reward`` instead of skipping the RPC.

Set ``gt_success_bonus`` to add a fixed amount to the VLM reward whenever the
environment reports task success. This provides a reward signal from the
simulator alongside the VLM's prediction. On a step that ends with an automatic
reset, the bonus uses the success status of the episode that just ended.

Set ``env.eval.use_fixed_reset_state_ids: true`` to reuse initial states across
evaluation rounds. Compare ``eval/success_at_end`` (success at the end of an
episode) with ``eval/success_once`` (success at any point in the episode).

Match the checkpoint's SFT and inference settings for frame order, frame
sampling, ``video_fps``, system prompt, and chat template. Match
``data.video_do_sample_frames`` with
``reward.model.subprocessor_kwargs.video_processor.do_sample_frames``. Set FPS
and prompt options under ``data`` for SFT and
``reward.model.input_builder_params`` for inference. For a separate success
head, use ``reward.model.success_input_builder_params``.

3.4.1 Local Hugging Face Inference
.....................................

Leave ``reward.worker_type`` unset (default ``model``, ``EmbodiedRewardWorker``).
See ``examples/embodiment/config/maniskill_ppo_mlp_vlm_trend_reward.yaml``:

.. dropdown:: Full reward config (maniskill_ppo_mlp_vlm_trend_reward.yaml)

   .. code-block:: yaml

      reward:
        use_reward_model: true
        group_name: "RewardGroup"
        reward_mode: history_buffer
        history_reward_assign: true
        reward_weight: 1.0
        env_reward_weight: 0.0
        model:
          model_path: "/path/to/Qwen3-VL-4B-Instruct"
          model_type: "buffered_vlm"
          lora_path: "/path/to/qwen3-vl-lora-checkpoint"
          gt_success_bonus: 20.0
          precision: "bf16"
          input_builder_name: vlm_trend_reward_input_builder
          input_builder_params:
            default_task_description: "Pick up the red cube and place it on the green spot on the table."
          reward_parser_name: vlm_trend_reward_parser
          reward_parser_params:
            positive_reward: 1.0
            negative_reward: -0.2
            unclear_reward: 0.0
            invalid_reward: 0.0
          history_buffers:
            history_window:
              history_size: 5
              min_history_size: 5
              input_interval: 1
              history_keys:
                - main_images
                - extra_view_images
              input_on_done: false
          interval_reward: 0.0
          infer_micro_batch_size: 64
          max_new_tokens: 16
          do_sample: false
          temperature: 0.0

Launch:

.. code-block:: bash

   python -m examples.embodiment.train_embodied_agent \
     --config-path config \
     --config-name maniskill_ppo_mlp_vlm_trend_reward \
     runner.ckpt_path="${POLICY_CHECKPOINT}"

For Success + Potential, use the warmup checkpoint selected above and the three
reward artifacts. This recipe extends the VLM Trend recipe, uses
1,024 environments, evaluates every 5 PPO steps, disables environment reward,
and runs 160 steps by default.

Set the five artifact fields under ``vlm_trend_paths`` in
``examples/embodiment/config/maniskill_ppo_mlp_shaped_vlm.yaml``.
The runtime fields reference this YAML section directly:

.. code-block:: yaml

   vlm_trend_paths:
     policy_checkpoint: /path/to/evaluated_approximately_50pct/actor/model_state_dict/full_weights.pt
     model_path: /path/to/Qwen3-VL-4B-Instruct
     success_checkpoint: /path/to/success/selected_global_step/actor/model_state_dict/full_weights.pt
     potential_checkpoint: /path/to/potential/selected_global_step/actor/model_state_dict/full_weights.pt
     scalar_head: /path/to/scalar_head/best.pt

Then launch the configured recipe:

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh \
     maniskill_ppo_mlp_shaped_vlm

``ShapedVLMRewardModel`` computes
``scale * (gamma * potential_t - potential_{t-1})`` and adds
``success_bonus`` once per episode after the configured confirmation windows.
Both state machines reset on ``done``.

.. warning::

   ``reward.model.lora_path`` and ``reward.model.success_lora_path`` must be
   the full path to ``full_weights.pt`` (typically
   ``.../actor/model_state_dict/full_weights.pt`` from VLM SFT). A PEFT
   adapter directory that contains ``adapter_config.json`` is also accepted
   if you exported one. Do not pass a checkpoint root.

3.4.2 SGLang API Inference
............................

Set ``reward.worker_type: api`` (``EmbodiedAPIRewardWorker``) and leave
``reward.api.api_base`` empty to launch a Ray-managed SGLang server/router via
:doc:`../guides/sglang_server`.

For Qwen3-VL video rewards, the worker sends the shared processor's unpadded token
IDs and video tensors losslessly to ``/generate``. The managed server
preserves video grouping, sampled frames, pixels, grids, and temporal positions
instead of converting videos to JPEG image lists or resampling them. An external
video endpoint must use the same RLinf SGLang integration; a generic
OpenAI-compatible chat endpoint is not sufficient. Image builders continue to
use the chat API. Equal inputs do not guarantee identical floating-point
inference outputs across backends.

See ``examples/embodiment/config/maniskill_ppo_mlp_vlm_trend_reward_sglang.yaml``:

.. dropdown:: Full reward config (maniskill_ppo_mlp_vlm_trend_reward_sglang.yaml)

   .. code-block:: yaml

      reward:
        use_reward_model: true
        worker_type: api
        group_name: "RewardGroup"
        reward_mode: history_buffer
        history_reward_assign: true
        reward_weight: 1.0
        env_reward_weight: 0.0
        api:
          api_base: null
          model: Qwen3-VL-4B-Instruct
          sampling_params:
            max_tokens: 16
            temperature: 0.0
        model:
          model_path: "/path/to/Qwen3-VL-4B-Instruct"
          model_type: "buffered_vlm"
          gt_success_bonus: 20.0
          precision: "bf16"
          input_builder_name: vlm_trend_reward_input_builder
          input_builder_params:
            default_task_description: "Pick up the red cube and place it on the green spot on the table."
          reward_parser_name: vlm_trend_reward_parser
          reward_parser_params:
            positive_reward: 1.0
            negative_reward: -0.2
            unclear_reward: 0.0
            invalid_reward: 0.0
          history_buffers:
            history_window:
              history_size: 5
              min_history_size: 5
              input_interval: 1
              history_keys:
                - main_images
                - extra_view_images
              input_on_done: false
          interval_reward: 0.0

Additional notes for the SGLang path:

- ``router_server_args`` follows the standard SGLang server/router config.
- ``cluster.component_placement.reward_server`` places the SGLang server workers.
- When ``reward.api.api_base`` is empty and ``router_server_args`` is set,
  ``train_embodied_agent.py`` resolves the endpoint and writes it to
  ``reward.api.api_base`` before creating the reward worker.

Launch:

.. code-block:: bash

   python -m examples.embodiment.train_embodied_agent \
     --config-path config \
     --config-name maniskill_ppo_mlp_vlm_trend_reward_sglang \
     runner.ckpt_path="${POLICY_CHECKPOINT}"

3.4.3 ManiSkill Training and Validation Results
...............................................

Training on ManiSkill PickCube3View started from a policy checkpoint with a
58.89% success rate in independent evaluation.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pickcube3view_vlm_trend_ppo_success_rate.png
   :alt: ManiSkill PickCube3View success rate by PPO update

   Independent success rate reached 80.76% at PPO update 18. Each point uses
   1,024 complete 50-step episodes evaluated in a fresh process.

At update 21, both the managed SGLang run and the custom SGLang reference
reached 81.25%. In-training validation matched the independent
``success_at_end`` at each evaluated checkpoint.

4. Summary
^^^^^^^^^^

The full workflow is:

1. Enable ``data_collection`` in the environment config and save raw data in ``pickle`` format.
2. For ResNet rewards, use ``preprocess_reward_dataset.py`` to build ``train.pt`` / ``val.pt`` and train with ``run_reward_training.sh``.
3. For VLM Trend rewards, use ``examples/reward/vlm_trend/preprocess_reward_dataset.py`` to build dual-view history-window data and fine-tune with ``run_vlm_sft.sh``.
4. Enable ``reward.use_reward_model=True`` in your RL YAML and plug the trained reward worker into online RL inference.


.. _realworld-reward-model:

3. Built-In Real-World Workflow
-------------------------------

Collect and preprocess a reward model training dataset directly on a real-world
Franka robot. Two data collection approaches are supported:
a **general-purpose keyboard-labeling** approach and a **fixed-pose** approach that
uses a predetermined target pose to drive episode success/failure.

Before getting started, read the following documents:

1. :doc:`../examples/embodied/franka` — to familiarize yourself with the end-to-end real-world Franka training pipeline.
2. :ref:`Simulation Reward Model <sim-reward-model>` — to understand the canonical reward model workflow in RLinf (data collection via ``pickle``, offline preprocessing, training, RL inference).
3. :doc:`../examples/embodied/franka_reward_model` — to understand the full real-world RL pipeline that follows after you have a trained reward model.

Workflow Overview
^^^^^^^^^^^^^^^^^

The collection script combines data collection, labeling, and dataset generation into one end-to-end run (Approach 1) or a streamlined two-step pipeline (Approach 2).

.. code-block:: text

   RealWorld dataset collection (this guide)
   ├── Approach 1: Keyboard labeling (general-purpose)
   │   1. Launch a single RealWorld episode with SpaceMouse/keyboard teleop.
   │   2. Press 'c' (success) or 'a' (fail) to label each frame.
   │   3. Stop when thresholds are reached, or max_steps is exhausted.
   │   4. Apply fail:success ratio sampling and train/val split.
   │   5. Save train.pt / val.pt directly (no .pkl intermediate).
   │
   └── Approach 2: Fixed-pose (target-driven)
       1. Configure a target end-effector pose (no keyboard labeling needed).
       2. Episode auto-terminates on reaching the pose.
       3. Save collected episodes as .pkl files.
       4. Automatically extract success/fail frames from episode trajectories.
       5. Run preprocess_reward_dataset.py to generate train.pt / val.pt.

Prerequisites
^^^^^^^^^^^^^

Follow the **Prerequisites** and **Hardware Setup** sections in :doc:`../examples/embodied/franka`
up to and including the robot connection and environment validation steps.

Data Collection
^^^^^^^^^^^^^^^

Approach 1: Keyboard Labeling (General-Purpose)
"""""""""""""""""""""""""""""""""""""""""""""""

This approach uses keyboard keys to manually label each frame during a live episode.
It is task-agnostic and works for any manipulation task.

**Configuration file** — ``examples/reward/config/realworld_collect_dataset.yaml``,
inheriting environment parameters from ``env/realworld_bin_relocation.yaml``:

.. dropdown:: Full config (examples/reward/config/realworld_collect_dataset.yaml)

   .. code-block:: yaml

      defaults:
        - env/realworld_bin_relocation@env.eval
        - override hydra/job_logging: stdout

      cluster:
        num_nodes: 1
        component_placement:
          env:
            node_group: franka
            placement: 0
        node_groups:
          - label: franka
            node_ranks: 0
            hardware:
              type: Franka
              configs:
                - robot_ip: ROBOT_IP
                  node_rank: 0

      runner:
        task_type: embodied
        logger:
          log_path: null
          project_name: rlinf
          experiment_name: "collect-dataset"
          logger_backends: ["tensorboard"]
        num_success_frames: 50    # target number of success frames to collect
        num_fail_frames: 150      # target number of fail frames to collect
        val_split: 0.2            # fraction of frames reserved for validation
        fail_success_ratio: 2.0   # downsample fail frames to 2x success frames
        random_seed: 42

      env:
        group_name: "EnvGroup"
        eval:
          no_gripper: False
          teleop: spacemouse
          max_episode_steps: 10000
          keyboard_reward_wrapper: single_stage
          override_cfg:
            target_ee_pose: TARGET_EE_POSE

**Key configuration fields:**

- ``runner.num_success_frames`` / ``runner.num_fail_frames`` — target numbers of labeled
  frames to collect. Collection stops when both thresholds are reached.
- ``runner.val_split`` — fraction of all labeled frames held out as validation data.
- ``runner.fail_success_ratio`` — during training-set post-processing, fail frames are
  downsampled so that ``num_fail = num_success * fail_success_ratio``. Set to ``0`` to
  disable downsampling.
- ``env.eval.keyboard_reward_wrapper`` — set to ``single_stage`` (or the appropriate
  stage key for your task) to enable the keyboard labeling interface.
- ``env.eval.teleop`` — which device takes over from the policy (the
  ``intervene_action`` in step info overrides the zero dummy action).
- ``env.eval.override_cfg.target_ee_pose`` — the target end-effector pose for the task.

**Launching**

Start collection (optionally pass a custom config name as the first argument):

.. code-block:: bash

   bash examples/reward/realworld_collect_process_dataset.sh
   # or with an explicit config name:
   bash examples/reward/realworld_collect_process_dataset.sh realworld_collect_dataset

A progress bar prints live to the terminal:

.. code-block:: text

   success: 12/50 [############----------------]  fail: 28/150 [#####################-----------]

Use the following keys during the episode:

- ``c`` — label the current frame as **success**.
- ``a`` — label the current frame as **fail**.
- Keyboard actions from the ``keyboard_reward_wrapper`` also control whether the episode
  continues or resets.

When both ``num_success_frames`` and ``num_fail_frames`` are reached, the script
automatically stops, splits the data, and saves the ``.pt`` files.


Approach 2: Fixed-Pose (Target-Driven)
""""""""""""""""""""""""""""""""""""""

This approach is specifically designed for tasks with a **fixed target pose** (e.g., reaching a
predetermined bin location). Instead of manual keyboard labeling, the episode automatically
drives success/failure based on whether the robot reaches the configured ``target_ee_pose``.
``success_hold_steps`` can be set to require the robot to maintain the pose for a certain
number of steps before declaring success, which helps collect more diverse successful samples.

This approach follows the same data collection pipeline as described in
:doc:`../examples/embodied/franka_reward_model`, but with a simplified preprocessing step
that uses the same script as Approach 1 (``realworld_collect_process_dataset.py``).


Step 1: Fixed-Pose Reward Data Collection
.........................................

To obtain a high-quality reward model, additional data needs to be collected for training
and evaluation. On top of the expert trajectory collection above, make the following
modifications to the collection script:

Increase the ``success_hold_steps`` field so that, within a limited number of collection
episodes, more diverse successful data can be obtained. The robot arm end-effector will not
be immediately marked as successful upon reaching the target pose — it must maintain the
target pose for a certain number of steps (``success_hold_steps``) before being marked as
successful. If the arm exits the target zone mid-hold, the counter resets.

.. code-block:: yaml

   env:
     eval:
       override_cfg:
         success_hold_steps: 20

Collection tips:

- Move the robot arm slowly to obtain more diverse failure samples.
- When reaching the target pose, make small-range movements while maintaining the pose
  to obtain more diverse successful samples.

Step 2: Preprocessing into a Reward Dataset
...........................................

The collected ``.pkl`` episodes are converted into ``train.pt`` / ``val.pt`` using
``preprocess_reward_dataset.py``. Increase ``fail-success-ratio`` to ``3``:

.. code-block:: bash

   python -m examples.reward.preprocess_reward_dataset \
       --raw-data-path logs/xxx/pickle_episode \
       --output-dir logs/xxx/processed_reward_data \
       --fail-success-ratio 3

This produces:

.. code-block:: text

   logs/xxx/processed_reward_data/
   ├── train.pt
   └── val.pt

The generated ``.pt`` files follow the ``RewardDatasetPayload`` schema:

.. code-block:: python

   {
       "images": list[torch.Tensor],
       "labels": list[int],
       "metadata": dict[str, Any],
   }

Where:

- ``images`` — training images.
- ``labels`` — binary labels (1 = success, 0 = fail).
- ``metadata`` — source path, sampling arguments, split ratio, etc.


Output
""""""

After collection (both approaches), the output consists of two ``.pt`` files saved to
``runner.logger.log_path`` (defaults to the Hydra run dir):

.. code-block:: text

   logs/<timestamp>-collect-dataset/
   ├── train.pt
   └── val.pt
   └── run_collect_process.log   # (Approach 1 only)

Each ``.pt`` file follows the ``RewardDatasetPayload`` schema:

.. code-block:: python

   {
       "images": list[torch.Tensor],
       "labels": list[int],             # 1 = success, 0 = fail
       "metadata": dict,                # collection stats and config
   }

The ``metadata`` dict includes:

- ``num_success_frames`` / ``num_fail_frames`` — raw counts before ratio sampling.
- ``fail_success_ratio`` / ``val_split`` / ``random_seed`` — sampling parameters.
- ``num_train_samples`` / ``num_val_samples`` — final dataset sizes.

These ``.pt`` files can be fed directly into ``RewardBinaryDataset`` for training,
exactly as described in the Simulation Reward Model Section 2.

Comparison of Data Collection Approaches
""""""""""""""""""""""""""""""""""""""""

.. list-table::
   :header-rows: 1

   * -
     - Keyboard labeling
     - Fixed-pose (target-driven)
   * - **Labeling**
     - Manual per-frame (``c`` / ``a``)
     - Automatic (episode success/fail signal)
   * - **Episode termination**
     - Driven by keyboard wrapper
     - Driven by reaching ``target_ee_pose``
   * - **Success hold**
     - N/A
     - ``success_hold_steps`` to capture diverse successes
   * - **Output pipeline**
     - Direct .pt (one script)
     - ``.pkl`` episodes → ``preprocess_reward_dataset.py`` → .pt
   * - **Use case**
     - Any manipulation task
     - Tasks with a fixed target pose

Reward Model Training
^^^^^^^^^^^^^^^^^^^^^

After completing the above steps, continue with Section 2
(**Reward Model Training**) in the Simulation Reward Model section above using the generated
``train.pt`` / ``val.pt`` files.

After training, you can use the trained reward model in two real-world ways:

- **Real-world teleoperation with live inference** (see below) — teleoperate the robot with
  SpaceMouse while the reward model runs on a GPU node, streaming real-time success
  probabilities to the terminal. No RL training loop is needed.
- **Real-world RL training** (see :doc:`../examples/embodied/franka_reward_model`) —
  integrate the reward model into the full RL training loop on the physical Franka.

Real-World Teleoperation with Live Reward Inference
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Once a reward model checkpoint is available, ``examples/reward/eval_realworld_teleop.py``
provides a teleoperation mode where SpaceMouse drives the robot while the reward model
runs on a GPU node, printing per-step success probabilities in real time.

This is useful for:

- Sanity-checking the reward model's accuracy on live robot observations.
- Collecting human-aligned success/fail data for further dataset expansion.
- Qualitatively evaluating whether the reward model generalizes to the current scene.

Cluster Configuration
"""""""""""""""""""""

The teleop script requires **two nodes**: one for the Franka robot and one for the GPU
that runs the reward model inference:

.. code-block:: yaml

   cluster:
     num_nodes: 2
     component_placement:
       env:
         node_group: franka
         placement: 0
       reward:
         node_group: "4090"
         placement: 0
     node_groups:
       - label: "4090"
         node_ranks: 0
       - label: franka
         node_ranks: 1
         hardware:
           type: Franka
           configs:
             - robot_ip: ROBOT_IP
               node_rank: 1

The reward worker is launched on the GPU node (``"4090"``) alongside the teleop worker
on the robot node (``franka``). This is a disaggregated placement — the reward model does
not share a node with the robot.

Configuration File
""""""""""""""""""

The default config is ``examples/reward/config/realworld_teleop.yaml``,
which inherits environment parameters from ``env/realworld_bin_relocation.yaml``:

.. dropdown:: Full config (examples/reward/config/realworld_teleop.yaml)

   .. code-block:: yaml

      defaults:
        - env/realworld_bin_relocation@env.eval
        - override hydra/job_logging: stdout

      cluster:
        num_nodes: 2
        component_placement:
          env:
            node_group: franka
            placement: 0
          reward:
            node_group: "4090"
            placement: 0
        node_groups:
          - label: "4090"
            node_ranks: 0
          - label: franka
            node_ranks: 1
            hardware:
              type: Franka
              configs:
                - robot_ip: ROBOT_IP
                  node_rank: 1

      env:
        group_name: "EnvGroup"
        eval:
          no_gripper: True
          teleop: spacemouse
          max_episode_steps: 10000
          override_cfg:
            target_ee_pose: TARGET_EE_POSE
            camera_serials: ["0123456789"]

      reward:
        use_reward_model: True
        use_reward_prob: True    # log raw sigmoid probs to terminal
        standalone_realworld: True
        reward_mode: "per_step"
        reward_threshold: 0.2
        model:
          model_path: path/to/reward_model_checkpoint
          model_type: "resnet"
          arch: "resnet18"
          image_size: [3, 128, 128]

Key fields for the reward model in teleop mode:

- ``reward.use_reward_model: True`` — enable reward model inference.
- ``reward.use_reward_prob: True`` — print raw sigmoid probabilities to the terminal each step.
- ``reward.standalone_realworld: True`` — use the reward model to directly drive success/failure and resets.
- ``reward.reward_threshold`` — probability below which success is suppressed. Adjust based on model calibration.
- ``reward.model.model_path`` — path to the trained reward model checkpoint.

Launching
"""""""""

Set environment variables and launch teleoperation (optionally pass a custom config name):

.. code-block:: bash

   bash examples/reward/run_realworld_teleop.sh
   # or with an explicit config name:
   bash examples/reward/run_realworld_teleop.sh realworld_teleop

The terminal prints per-step output:

.. code-block:: text

   [TeleopWorker] Starting teleoperation loop.
   [TeleopWorker] EmbodiedRewardWorker ready: type=EmbodiedRewardWorker | reward_threshold=0.200
   Step 0      | rm_reward: 0 | success: False
   Step 1      | rm_reward: 0 | success: False
   Step 10     | rm_reward: 0 | success: False
   Step 123    | rm_reward: 1 | success: True
   Step 124    | rm_reward: 1 | success: True

SpaceMouse controls:

- **Move** — teleoperate the robot arm.
- **Left button** — close gripper.
- **Right button** — open gripper.
- **Ctrl+C** — stop.

How It Works
""""""""""""

Inside ``TeleopWorker``:

1. ``RealWorldEnv`` is initialized with ``teleop: spacemouse``, wrapping the gym env with
   a SpaceMouse teleop intervention. Non-zero SpaceMouse input (or a button press) overrides the
   zero dummy action for 0.5 seconds.
2. ``EmbodiedRewardWorker`` is launched on the GPU node via
   ``EmbodiedRewardWorker.launch_for_realworld(...)`` and initialized once at startup.
3. Each teleop step, the wrist camera image (``obs["main_images"]``) is extracted and sent
   to the reward worker for inference.
4. The raw sigmoid probability is printed to the terminal. When ``standalone_realworld=True``,
   the reward model also directly drives success/failure and triggers environment resets.

Compared with the full RL pipeline in :doc:`../examples/embodied/franka_reward_model`,
the teleop script runs no policy, no actor, and no rollout worker — it is purely
human-in-the-loop evaluation of the reward model.
