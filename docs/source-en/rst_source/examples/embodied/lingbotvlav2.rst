LingbotVLA 2.0 RL
=================

.. figure:: https://raw.githubusercontent.com/robbyant/lingbot-vla-v2/ecca77bb259b9592d5fc0eb2b4972d4a236ed2c8/assets/lingbot_vla2_framework.png
   :align: center
   :width: 90%

   LingbotVLA 2.0 framework (image: `Robbyant <https://github.com/robbyant/lingbot-vla-v2>`__).

Fine-tune the action expert of
`LingbotVLA 2.0 <https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin>`__
with PPO or GRPO on RoboTwin 2.0. RLinf loads the released RoboTwin checkpoint
**natively** and starts training from it. LingbotVLA 2.0 is a
vision-language-action model built on a Qwen3-VL backbone. Its mixture-of-experts
action expert generates 50-step action chunks by flow matching in a 55-dimensional
latent action space, which the robot configuration maps to RoboTwin's 14 joint
commands. Both algorithms update only the action expert; the Qwen3-VL backbone and the
action expert's MoE routers stay frozen.

For supervised fine-tuning from the Foundation Base, follow :doc:`LingbotVLA 2.0 SFT <sft_lingbotvlav2>`.

Overview
--------

Train LingbotVLA 2.0 with PPO or GRPO on the RoboTwin 2.0 ``click_bell`` task,
and with GRPO on the ``hanging_mug`` task.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Environments
      :text-align: center

      RoboTwin 2.0

   .. grid-item-card:: Algorithms
      :text-align: center

      PPO / GRPO

   .. grid-item-card:: Tasks
      :text-align: center

      Click Bell · Hanging Mug

   .. grid-item-card:: Hardware
      :text-align: center

      1 node · 4 GPUs (48 GB)

| **You'll do:** install (native) → clone RoboTwin + assets → download checkpoints → fill in the model paths → PPO / GRPO → watch ``env/success_once``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · the RoboTwin repo and assets · the LingbotVLA 2.0 and Qwen3-VL checkpoints (steps below).

Tasks
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 24 30 24

   * - Environment
     - Task / Suite
     - Config / Weights
     - Focus
   * - RoboTwin
     - Click Bell
     - ``robotwin_click_bell_ppo_lingbotvlav2``
     - PPO training of the action expert from the released RoboTwin checkpoint.
   * - RoboTwin
     - Click Bell
     - ``robotwin_click_bell_grpo_lingbotvlav2``
     - GRPO training with groups of eight rollouts and no value head.
   * - RoboTwin
     - Hanging Mug
     - ``robotwin_hanging_mug_grpo_lingbotvlav2``
     - GRPO training with random seeds and up to 900 steps per episode.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38

   * - Field
     - Description
   * - Observation
     - Head camera, both wrist cameras, and the 14-dimensional joint state.
   * - Action
     - 14 joint commands per step, decoded from a 50-step chunk of 55-dimensional latent actions.
   * - Reward
     - RoboTwin task success.
   * - Prompt
     - Natural-language task instruction for the RoboTwin episode.

Setup and Run
-------------

.. include:: _setup_common.rst

LingbotVLA 1.0 and 2.0 both install a Python package named ``lingbotvla``, so each needs its own virtual environment. Set ``LINGBOT_VLA_V2_PATH`` before installing if you want the `RLinf LingbotVLA 2.0 fork <https://github.com/RLinf/lingbot-vla-v2/tree/rlinf>`__ cloned outside ``.venv/lingbot-vla-v2``.

.. tab-set::

   .. tab-item:: RoboTwin

      **1. Install**

      Install LingbotVLA 2.0, clone RoboTwin, and download the RoboTwin scene assets:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model lingbotvlav2 --env robotwin && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RoboTwin.git -b RLinf_support
         (cd RoboTwin && bash script/_download_assets.sh)

      **2. Download**

      Download the LingbotVLA 2.0 RoboTwin checkpoint and the Qwen3-VL backbone:

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b-robotwin --local-dir ./lingbot-vla-v2-6b-robotwin
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct

      **3. Launch**

      Shipped LingbotVLA 2.0 configs:

      .. list-table::
         :header-rows: 1
         :widths: 32 68

         * - Purpose
           - Config
         * - PPO (Click Bell)
           - ``examples/embodiment/config/robotwin_click_bell_ppo_lingbotvlav2.yaml``
         * - GRPO (Click Bell)
           - ``examples/embodiment/config/robotwin_click_bell_grpo_lingbotvlav2.yaml``
         * - GRPO (Hanging Mug)
           - ``examples/embodiment/config/robotwin_hanging_mug_grpo_lingbotvlav2.yaml``
         * - Model defaults (shared with eval)
           - ``examples/embodiment/config/model/lingbotvlav2.yaml``

      Set the model paths and RoboTwin asset directory in the PPO or GRPO
      experiment config:

      .. code-block:: yaml

         env:
           train:
             assets_path: ./RoboTwin
           eval:
             assets_path: ./RoboTwin

         actor:
           model:
             model_path: ./lingbot-vla-v2-6b-robotwin/checkpoints/global_step_50000/hf_ckpt
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               training_config_path: ./lingbot-vla-v2-6b-robotwin/lingbotvla_cli.yaml
               robot_config_path: ./.venv/lingbot-vla-v2/configs/robot_configs/robotwin.yaml
               stats_path: ./.venv/lingbot-vla-v2/assets/norm_stats/robotwin.json

      Export the RoboTwin path and launch PPO training:

      .. code-block:: bash

         export ROBOTWIN_PATH=$PWD/RoboTwin
         rlinf train robotwin_click_bell_ppo_lingbotvlav2

      For GRPO, use the same YAML edits and run:

      .. code-block:: bash

         rlinf train robotwin_click_bell_grpo_lingbotvlav2

      For Hanging Mug, set the same paths in the GRPO config. Each episode
      lasts up to 900 steps (``max_episode_steps: 900``). At each training step,
      64 environments (``total_num_envs: 64``) collect 256 trajectories over
      four rollout epochs (``rollout_epoch: 4``).

      Each actor optimizer update uses a global batch of 256 action-chunk
      samples (``actor.global_batch_size: 256``).

      RLinf bundles seed lists for 22 RoboTwin tasks. Since ``hanging_mug``
      has no bundled list, the config sets ``seeds_path: null`` to use random seeds.

      .. code-block:: bash

         rlinf train robotwin_hanging_mug_grpo_lingbotvlav2

      .. dropdown:: Advanced configuration (optional)

         - **Resume training**: set ``runner.resume_dir`` in the training config to a saved checkpoint directory.
         - **Attention backend**: PPO rollouts and evaluation use ``eager`` because the cached prefix makes the key sequence longer than the query sequence. The :doc:`SFT recipe <sft_lingbotvlav2>` uses ``flex_cached`` for the full sequence.
         - **Flow-SDE PPO & critic warmup**: rollout samples one random denoising step per chunk from the flow-SDE and integrates the rest with the ODE. PPO scores that step over the 14 decoded latent coordinates with ``logprob_type: token_level``, dual-clip ``clip_ratio_c: 3.0``, chunk-level rewards, and ``actor.optim.critic_warmup_steps: 20``.
         - **Mixed precision**: the actor stores trainable action-expert weights in ``fp32`` so small updates do not round away, while FSDP2 computes in ``bf16`` and rollout keeps a ``bf16`` copy.
         - **Gradient checkpointing**: the configs keep ``actor.fsdp_config.gradient_checkpointing`` enabled to lower the fp32 6B actor's activation memory; on GPUs with spare memory, set it to ``false`` to trade memory for throughput.
         - **Log-prob drift guard**: before each update, the actor re-scores every sampled SDE step. ``algorithm.max_recompute_logprob_gap: 1.0e-3`` halts training if the summed log-probability differs between rollout and actor by more than the threshold (logged under ``actor/rollout_train_joint_logprob_gap_max``).
         - **Standalone evaluation for Click Bell**: follow the LingbotVLA 2.0 tab in the
           :doc:`RoboTwin evaluation guide <../../evaluations/guides/robotwin>` to evaluate a PPO or GRPO checkpoint.

Visualization and Results
-------------------------

Launch TensorBoard with ``tensorboard --logdir ./logs --port 6006`` and watch ``env/success_once``. Pass ``env.eval.video_cfg.save_video=True`` to record evaluation videos; see :doc:`Training metrics <../../reference/metrics>` for all logged metrics and logger backends.

Training Curves
~~~~~~~~~~~~~~~

On RoboTwin ``click_bell``, PPO and GRPO each ran for 100 training steps on four H20 GPUs.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/lingbotvlav2_robotwin_click_bell_ppo_grpo_success_once.png
   :align: center

   Training success rate (``env/success_once``) by TensorBoard step for GRPO (green)
   and PPO (blue). Light lines show the recorded values and dark lines show the smoothed curves.

Checkpoint Evaluation
~~~~~~~~~~~~~~~~~~~~~

The Click Bell results below use the same 64 fixed environment seeds for all
checkpoints, a limit of 400 steps per trajectory, and ``rollout.model.eval_seed=0``.

.. list-table:: LingbotVLA 2.0 Evaluation Results on RoboTwin (n=64)
   :header-rows: 1

   * - Task
     - Released Weights
     - RLinf-GRPO (Step 100)
     - RLinf-PPO (Step 100)
   * - ``click_bell``
     - **100.00%**
     - **100.00%**
     - **100.00%**

The released checkpoint reaches 100.00% (64/64) with the default 0.01 m camera near plane. At ``env.eval.camera_near=0.1`` the same checkpoint scores 78.13% (50/64): the wrist views lose the gripper fingers, so the lower score comes from the camera setting.

To compare checkpoints, keep environment seeds, worker placement, batch sizes, and
``rollout.model.eval_seed`` identical. ``eval_seed`` sets the initial evaluation
noise independently of model initialization.

Train on LIBERO with FP8
---------------------------

FP8 is off unless enabled in the actor configuration. The LIBERO example enables it explicitly.

Run LIBERO-10 task 0 on two Ascend 950 devices. The actor uses rowwise FP8 for dense projections and grouped routed experts. Rollout runs in BF16. Start in the RLinf repository root on a host with CANN compatible with PyTorch and torch-npu 2.11.0.

.. tab-set::

   .. tab-item:: LIBERO

      .. code-block:: bash

         pip install rlinf-cli
         git clone -b rlinf https://github.com/RLinf/lingbot-vla-v2.git
         export LINGBOT_VLA_V2_PATH="$PWD/lingbot-vla-v2"
         git -C "$LINGBOT_VLA_V2_PATH" checkout c1a56c5968d3d7e3856ec081ff6f16c506c3f430
         rlinf install --platform ascend --torch 2.11.0 embodied --model lingbotvlav2 --env libero
         uv pip install --python .venv/bin/python torchao==0.18.0 \
           'torchao-ascend @ git+https://gitcode.com/Ascend/torchao-ascend.git@bd6ae003c35c1c7f2aa429129796dc6e222b0a49'
         .venv/bin/python -c "import torch_npu, torchao_ascend"

      Download the policy, its training configuration and statistics, and the Qwen processor files.

      .. code-block:: bash

         hf download Fisher-Wang/lingbot-vla-v2-6b-libero-full-step6000 \
           --revision 71fa33f3ddd5789ec271df24f9fa8509276eb7b5 --local-dir ./lingbot-vla-v2-6b-libero
         hf download Qwen/Qwen3-VL-4B-Instruct \
           --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --exclude '*.safetensors*' \
           --local-dir ./Qwen3-VL-4B-Instruct

The loader unpacks the fused experts one shard at a time in memory. The example uses the supplied robot mapping for seven relative controls (``raw_delta``). Each 50-step chunk has 350 log probabilities.

For an absolute-pose checkpoint, set ``actor.model.lingbotvlav2.libero_action_mode=abs_pose`` and ``actor.model.decoded_action_dim=8``. Use that checkpoint's training configuration, robot mapping and statistics. The policy scores eight coordinates per step, including the quaternion, then sends seven controls to LIBERO.

Compare two training steps with the same checkpoint and seed. The FP8 run enables grouped experts with ``actor.fp8.moe.enable=true``, which requires the ``rowwise`` recipe.

.. code-block:: bash

   export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
   config=examples/embodiment/config/libero_10_grpo_lingbotvlav2_fp8.yaml
   rlinf train "$config" --check
   rlinf train "$config" actor.fp8.enable=false runner.max_steps=2 runner.logger.experiment_name=libero_bf16
   rlinf train "$config" actor.fp8.enable=true runner.max_steps=2 runner.logger.experiment_name=libero_fp8

Check for finite loss and gradient norms. Monitor the mean absolute difference in log probabilities (``actor/rollout_train_logprob_gap``) and the largest absolute joint difference (``actor/rollout_train_joint_logprob_gap_max``). The example stops if the latter exceeds 100. To assess training quality, remove the two-step limit and compare the reward and success-rate curves.
