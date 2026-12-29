RoboTwin Evaluation
===================

Overview
--------

RoboTwin is a bimanual manipulation simulation platform covering tabletop tasks such as placing cups, adjusting bottles, placing shoes, and clicking bells across 22 bundled seed tasks. RLinf runs parallel VLA policy evaluation on RoboTwin and reports task-level metrics such as ``eval/success_once``.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Benchmark
      :text-align: center

      RoboTwin (22 seed tasks, bimanual ALOHA / Piper)

   .. grid-item-card:: Models
      :text-align: center

      OpenVLA-OFT · OpenPI π₀ / π₀.₅ · LingbotVLA 1.0 / 2.0

   .. grid-item-card:: Config Dir
      :text-align: center

      ``evaluations/robotwin/``

   .. grid-item-card:: Related Training
      :text-align: center

      :doc:`RoboTwin <../../examples/embodied/robotwin>` · :doc:`LingbotVLA 1.0 <../../examples/embodied/lingbotvla>` · :doc:`LingbotVLA 2.0 <../../examples/embodied/lingbotvlav2>`

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``.

.. tab-set::

   .. tab-item:: OpenVLA-OFT (place_empty_cup)

      **1. Install and Download RoboTwin Assets**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openvla-oft --env robotwin && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RoboTwin.git -b RLinf_support ../RoboTwin && (cd ../RoboTwin && bash script/_download_assets.sh)

      **2. Download Model**

      .. code-block:: bash

         hf download RLinf/RLinf-OpenVLAOFT-RoboTwin-SFT-place_empty_cup --local-dir ./RLinf-OpenVLAOFT-RoboTwin-SFT-place_empty_cup

      **3. Evaluate**

      .. code-block:: bash

         export ROBOTWIN_PATH="$(cd ../RoboTwin && pwd)"
         export ROBOT_PLATFORM=ALOHA
         rlinf eval robotwin_place_empty_cup_openvlaoft_eval \
           rollout.model.model_path=./RLinf-OpenVLAOFT-RoboTwin-SFT-place_empty_cup \
           env.eval.assets_path="${ROBOTWIN_PATH}"

   .. tab-item:: OpenPI π₀.₅ (adjust_bottle)

      **1. Install and Download RoboTwin Assets**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env robotwin && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RoboTwin.git -b RLinf_support ../RoboTwin && (cd ../RoboTwin && bash script/_download_assets.sh)

      **2. Download Model**

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-RoboTwin-SFT-adjust_bottle --local-dir ./RLinf-Pi05-RoboTwin-SFT-adjust_bottle

      **3. Evaluate**

      .. code-block:: bash

         export ROBOTWIN_PATH="$(cd ../RoboTwin && pwd)"
         rlinf eval robotwin_adjust_bottle_openpi_pi05_eval \
           rollout.model.model_path=./RLinf-Pi05-RoboTwin-SFT-adjust_bottle \
           env.eval.assets_path="${ROBOTWIN_PATH}"

   .. tab-item:: OpenPI π₀ (adjust_bottle)

      **1. Install and Download RoboTwin Assets**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env robotwin && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RoboTwin.git -b RLinf_support ../RoboTwin && (cd ../RoboTwin && bash script/_download_assets.sh)

      **2. Download Model**

      .. code-block:: bash

         hf download RLinf/RLinf-Pi0-RoboTwin-SFT-adjust_bottle --local-dir ./RLinf-Pi0-RoboTwin-SFT-adjust_bottle

      **3. Evaluate**

      .. code-block:: bash

         export ROBOTWIN_PATH="$(cd ../RoboTwin && pwd)"
         rlinf eval robotwin_adjust_bottle_openpi_eval \
           rollout.model.model_path=./RLinf-Pi0-RoboTwin-SFT-adjust_bottle \
           env.eval.assets_path="${ROBOTWIN_PATH}"

   .. tab-item:: LingbotVLA 1.0 (click_bell)

      **1. Install and Download RoboTwin Assets**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model lingbotvla --env robotwin && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RoboTwin.git -b RLinf_support ../RoboTwin && (cd ../RoboTwin && bash script/_download_assets.sh)

      **2. Download Weights and Qwen2.5-VL Backbone**

      .. code-block:: bash

         hf download robbyant/lingbot-vla-4b --local-dir ./lingbot-vla-4b
         hf download robbyant/lingbot-vla-4b-posttrain-robotwin \
           --revision 3e0c7c476bde3daaac00f79f3741a292a299f60a \
           --local-dir ./lingbot-vla-4b-posttrain-robotwin
         hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ./Qwen2.5-VL-3B-Instruct

      **3. Evaluate**

      .. code-block:: bash

         export ROBOTWIN_PATH="$(cd ../RoboTwin && pwd)"
         export LINGBOT_VLA_PATH="$(python -c "import lingbotvla, os; print(os.path.dirname(lingbotvla.__path__[0]))")"
         rlinf eval robotwin_click_bell_lingbotvla_eval \
           rollout.model.model_path=./lingbot-vla-4b-posttrain-robotwin \
           rollout.model.tokenizer_path=./Qwen2.5-VL-3B-Instruct \
           rollout.model.lingbotvla.config_path=./lingbot-vla-4b \
           env.eval.assets_path="${ROBOTWIN_PATH}"

      Swap the config name for ``robotwin_place_shoe_lingbotvla_eval`` to evaluate ``place_shoe`` with the same checkpoint (see :doc:`../../examples/embodied/lingbotvla`).

   .. tab-item:: LingbotVLA 2.0 (click_bell)

      **1. Install and Download RoboTwin Assets**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model lingbotvlav2 --env robotwin && source .venv/bin/activate
         git clone https://github.com/RoboTwin-Platform/RoboTwin.git -b RLinf_support RoboTwin && (cd RoboTwin && bash script/_download_assets.sh)

      **2. Download Checkpoint and Qwen3-VL Backbone**

      .. code-block:: bash

         hf download robbyant/lingbot-vla-v2-6b-robotwin --local-dir ./lingbot-vla-v2-6b-robotwin
         hf download Qwen/Qwen3-VL-4B-Instruct --local-dir ./Qwen3-VL-4B-Instruct

      **3. Evaluate**

      Fill in the RoboTwin asset directory and model paths in
      ``evaluations/robotwin/robotwin_click_bell_lingbotvlav2_eval.yaml``:

      .. code-block:: yaml

         env:
           eval:
             assets_path: ./RoboTwin

         rollout:
           model:
             model_path: ./lingbot-vla-v2-6b-robotwin/checkpoints/global_step_50000/hf_ckpt
             tokenizer_path: ./Qwen3-VL-4B-Instruct
             lingbotvlav2:
               training_config_path: ./lingbot-vla-v2-6b-robotwin/lingbotvla_cli.yaml
               robot_config_path: ./.venv/lingbot-vla-v2/configs/robot_configs/robotwin.yaml
               stats_path: ./.venv/lingbot-vla-v2/assets/norm_stats/robotwin.json

      By default, GPUs ``0-7`` each run one rollout worker and one env worker.
      Set ``cluster.component_placement.rollout`` and ``cluster.component_placement.env``
      to the GPUs you have available. With ``env.eval.total_num_envs: 64``, choose
      an env worker count that divides 64 evenly. With four GPUs (``0-3``),
      each GPU runs 16 environments.

      To evaluate a trained Click Bell checkpoint, set ``runner.ckpt_path`` in
      the same YAML. For GRPO, also set ``rollout.model.add_value_head: false``.
      The example below uses a PPO checkpoint on four GPUs.

      .. code-block:: yaml

         cluster:
           component_placement:
             rollout: 0-3
             env: 0-3

         runner:
           ckpt_path: ./logs/<timestamp>-robotwin_click_bell_ppo_lingbotvlav2/robotwin_ppo_lingbotvlav2/checkpoints/global_step_100/actor/model_state_dict/full_weights.pt

         rollout:
           model:
             add_value_head: true  # set false for a GRPO checkpoint

      Export ``ROBOTWIN_PATH`` and launch evaluation:

      .. code-block:: bash

         export ROBOTWIN_PATH=$PWD/RoboTwin
         rlinf eval robotwin_click_bell_lingbotvlav2_eval

      Keep LingbotVLA 1.0 and 2.0 in separate virtual environments because both install a ``lingbotvla`` package.

      For an SFT checkpoint, follow :doc:`LingbotVLA 2.0 SFT <../../examples/embodied/sft_lingbotvlav2>`.

.. note::

   **Memory & full-seed coverage:** Most default configs run ``total_num_envs: 128`` (``64`` for LingbotVLA 2.0), and ``use_fixed_reset_state_ids: True`` evaluates that many of the 150–320 task seeds.

   - **Tight memory:** lower ``env.eval.total_num_envs``, or enable ``env.eval.enable_offload`` and ``rollout.enable_offload``.
   - **Full seed coverage:** set ``use_fixed_reset_state_ids: False`` with ``auto_reset: True`` and a larger ``max_steps_per_rollout_epoch`` (see :ref:`Evaluation Configuration <robotwin-eval-config>`).

On AMD ROCm, install with ``--platform amd`` and set ``planner_backend: mplib`` in the task config (see :ref:`Run on Different Hardware Backends <robotwin-hardware>`).

``rlinf eval`` adds ``ROBOTWIN_PATH`` to ``PYTHONPATH``, and ``env.eval.assets_path`` points to the parent folder of the assets directory.

RLinf uses a 0.01 m camera near plane so SAPIEN 3.0.1 keeps gripper fingers visible in wrist views (override ``env.eval.camera_near`` or set ``null`` for RoboTwin's default 0.1 m).

.. dropdown:: Example Configs

   Available under ``evaluations/robotwin/`` (for prebuilt container images, see `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__):

   .. list-table::
      :header-rows: 1
      :widths: 44 28 28

      * - Config file
        - Task
        - Model
      * - ``robotwin_place_empty_cup_openvlaoft_eval.yaml``
        - ``place_empty_cup``
        - OpenVLA-OFT
      * - ``robotwin_place_empty_cup_openpi_eval.yaml``
        - ``place_empty_cup``
        - π₀
      * - ``robotwin_adjust_bottle_openpi_pi05_eval.yaml``
        - ``adjust_bottle``
        - π₀.₅
      * - ``robotwin_adjust_bottle_openpi_eval.yaml``
        - ``adjust_bottle``
        - π₀
      * - ``robotwin_place_shoe_lingbotvla_eval.yaml``
        - ``place_shoe``
        - LingbotVLA 1.0
      * - ``robotwin_click_bell_lingbotvla_eval.yaml``
        - ``click_bell``
        - LingbotVLA 1.0
      * - ``robotwin_click_bell_lingbotvlav2_eval.yaml``
        - ``click_bell``
        - LingbotVLA 2.0 (released / PPO / GRPO)
      * - ``robotwin_click_bell_lingbotvlav2_sft_eval.yaml``
        - ``click_bell``
        - LingbotVLA 2.0 (SFT)

   If ``evaluations/robotwin/<config>.yaml`` does not exist, ``rlinf eval`` falls back to ``examples/embodiment/config/`` only for eval-ready configs defining ``rollout.model``. The bundled ``eval_seeds.json`` covers **22 tasks**; to evaluate a training-only config, adapt it per :doc:`../reference/configuration`.

.. _robotwin-eval-config:

.. dropdown:: Evaluation Configuration

   RoboTwin evaluation runs one trajectory per pre-filtered **success seed** in ``eval_seeds.json`` (150–320 seeds per task across 22 tasks) and reports ``eval/success_once``. On startup, ``success_seeds`` are shuffled and partitioned across env workers without overlap. With the default ``total_num_envs`` (``128``, or ``64`` for LingbotVLA 2.0), ``rollout_epoch: 1``, and ``use_fixed_reset_state_ids: True``, one epoch covers that many trajectories; set ``use_fixed_reset_state_ids: False`` so ``auto_reset`` rotates to subsequent seeds.

   **Seed counts and step limits**

   .. list-table::
      :header-rows: 1
      :widths: 26 18 22 34

      * - Task
        - Total seeds
        - Example ``max_episode_steps``
        - Example config
      * - ``adjust_bottle``
        - 150
        - 200
        - ``robotwin_adjust_bottle_openpi_eval``
      * - ``place_empty_cup``
        - 260
        - 200
        - ``robotwin_place_empty_cup_openvlaoft_eval``
      * - ``click_bell``
        - 150
        - 400
        - ``robotwin_click_bell_lingbotvla_eval``
      * - ``place_shoe``
        - 320
        - 400
        - ``robotwin_place_shoe_lingbotvla_eval``

   Keep ``max_episode_steps`` aligned with training and ``task_config.step_lim``. See :ref:`env-eval-fields` in :doc:`../reference/configuration` for generic ``env.eval`` fields.

   **Model-specific settings**

   Match each model's training protocol for comparable results:

   - **OpenVLA-OFT (``demo_randomized``):** ``task_config.embodiment: [piper, piper, 0.6]``, ``center_crop: True`` (and ``rollout.model.center_crop: True``), domain randomization enabled, ``num_action_chunks: 25``, matching ``unnorm_key`` (such as ``place_empty_cup_1k``), ``implement_version: "official"``.
   - **OpenPI π₀ / π₀.₅ (``demo_clean``):** ``task_config.embodiment: [aloha-agilex]``, ``center_crop: False``, ``collect_wrist_camera: true``, all ``task_config.domain_randomization`` fields ``false``, ``num_action_chunks: 50``, ``openpi.config_name: pi0_aloha_robotwin`` or ``pi05_aloha_robotwin``; set ``env.eval.enable_offload: True`` and ``rollout.enable_offload: True`` to save GPU memory.
   - **LingbotVLA 1.0:** set ``model_path``, ``tokenizer_path``, and ``rollout.model.lingbotvla.config_path``; ``num_action_chunks: 50``, ``max_episode_steps: 400``, ``use_custom_reward: False``.
   - **LingbotVLA 2.0:** fill in the model paths under ``rollout.model`` in the evaluation config; use bf16 precision, the aloha-agilex embodiment, wrist cameras, 50-step action chunks, and 400 steps per episode. For a GRPO checkpoint, set ``rollout.model.add_value_head: false`` in the YAML.

   **Covering the full test set**

   Let ``S`` = total seeds, ``E`` = ``total_num_envs``, and ``T`` = ``max_episode_steps``.

   Choose ``E`` so that it divides ``S``. Each env worker drops the seeds that do not fill a whole batch, so other values skip part of the test set however long the evaluation runs. ``E`` must also be divisible by the number of env workers. The bundled ``place_empty_cup`` configs use eight, which does not divide 260, so both ``place_empty_cup`` examples below use four.

   *Option 1 — High parallelism:*

   .. code-block:: yaml

      cluster:
        component_placement:
          env, rollout: 0-3
      env:
        eval:
          total_num_envs: 260                # S, e.g. place_empty_cup
          max_episode_steps: 200
          max_steps_per_rollout_epoch: 200
          use_fixed_reset_state_ids: True
          rollout_epoch: 1

   *Option 2 — Dynamic seeds with auto-reset (recommended when GPU memory is limited):*

   .. code-block:: yaml

      cluster:
        component_placement:
          env, rollout: 0-3
      env:
        eval:
          total_num_envs: 52                 # divides S = 260
          max_episode_steps: 200
          # N = S / E; place_empty_cup: 260 / 52 = 5
          max_steps_per_rollout_epoch: 1000  # N * max_episode_steps = 5 * 200
          auto_reset: True
          ignore_terminations: True
          use_fixed_reset_state_ids: False   # allow seed rotation on auto_reset
          is_eval: True
          rollout_epoch: 1

   For multi-epoch averaging (``rollout_epoch > 1``), keep ``use_fixed_reset_state_ids: False``. Keep ``max_steps_per_rollout_epoch`` divisible by ``rollout.model.num_action_chunks``. Unsupported tasks: ``place_fan``, ``open_laptop``, ``place_object_scale``, ``put_object_cabinet``.

.. dropdown:: Advanced Usage

   **Adjust parallelism or load an RL checkpoint**

   .. code-block:: bash

      rlinf eval robotwin_adjust_bottle_openpi_eval \
        env.eval.total_num_envs=64 \
        rollout.model.model_path=./RLinf-Pi0-RoboTwin-SFT-adjust_bottle \
        env.eval.assets_path="${ROBOTWIN_PATH}"

      rlinf eval robotwin_place_empty_cup_openvlaoft_eval \
        rollout.model.model_path=./RLinf-OpenVLAOFT-RoboTwin-SFT-place_empty_cup \
        runner.ckpt_path=./logs/checkpoints/global_step_100/actor/model_state_dict/full_weights.pt \
        env.eval.assets_path="${ROBOTWIN_PATH}"

   **Derive configs for other tasks**

   ``eval_seeds.json`` also includes ``beat_block_hammer``, ``handover_block``, ``lift_pot``, and more. Copy a matching YAML under ``evaluations/robotwin/``, update ``defaults`` to ``env/robotwin_<task>@env.eval``, and adjust ``unnorm_key`` or ``openpi.config_name``.

Results and Troubleshooting
---------------------------

The terminal prints ``eval/success_once``; logs and videos go to ``logs/<timestamp>-<config>/`` (see :doc:`../reference/results`).

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Symptom
     - Fix
   * - ``ROBOTWIN_PATH`` not found on import
     - Export ``ROBOTWIN_PATH`` to your RoboTwin checkout (``RLinf_support`` branch); ``rlinf eval`` adds it to ``PYTHONPATH`` when set.
   * - Startup failure or missing scenes
     - Set ``env.eval.assets_path`` to the parent directory of ``assets/``; for OpenVLA-OFT, also export ``ROBOT_PLATFORM=ALOHA``.
   * - GPU out of memory
     - Set ``env.eval.enable_offload: True`` and ``rollout.enable_offload: True``, or lower ``env.eval.total_num_envs``.
   * - Incomplete seed coverage
     - Fixed reset states cover a subset of seeds. See :ref:`Evaluation Configuration <robotwin-eval-config>`.
   * - EGL rendering errors
     - ``rlinf eval`` uses EGL by default; on hosts without EGL, export ``MUJOCO_GL=osmesa`` and ``PYOPENGL_PLATFORM=osmesa``.
