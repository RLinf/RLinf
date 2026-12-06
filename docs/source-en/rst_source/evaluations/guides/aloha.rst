ALOHA (gym-aloha) Evaluation
============================

Overview
--------

Evaluate LeRobot's Action Chunking Transformer (ACT) policies on the bimanual ALOHA simulation tasks from `gym-aloha <https://github.com/huggingface/gym-aloha>`_ (``AlohaTransferCube-v0`` and ``AlohaInsertion-v0``) through RLinf's Hugging Face rollout backend.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Benchmark
      :text-align: center

      ``gym-aloha`` (Transfer Cube & Insertion)

   .. grid-item-card:: Model
      :text-align: center

      LeRobot ACT (``lerobot_act``)

   .. grid-item-card:: Config Dir
      :text-align: center

      ``evaluations/aloha/``

   .. grid-item-card:: Mode
      :text-align: center

      Evaluation only (Hugging Face backend)

.. note::

   **Scope:** ``lerobot_act`` currently supports evaluation (``mode="eval"``) only. Calling it in training mode raises ``NotImplementedError``.

Setup and Run
-------------

Install ``gym-aloha`` and the pinned LeRobot package in one environment. The default configs load the pretrained Hugging Face Hub checkpoints (``lerobot/act_aloha_sim_transfer_cube_human`` and ``lerobot/act_aloha_sim_insertion_human``) automatically on first run.

In mainland China, append ``--use-mirror`` to ``install.sh`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before running evaluation.

.. tab-set::

   .. tab-item:: Transfer Cube

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model lerobot_act --env aloha && source .venv/bin/activate

      **2. Evaluate (50 episodes by default)**

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_transfer_cube_lerobot_act_eval

      To match the 500-episode evaluation horizon reported on the LeRobot model card, override ``env.eval.rollout_epoch``:

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_transfer_cube_lerobot_act_eval \
           env.eval.rollout_epoch=50

   .. tab-item:: Insertion

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model lerobot_act --env aloha && source .venv/bin/activate

      **2. Evaluate (50 episodes by default)**

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_insertion_lerobot_act_eval

      For a 500-episode evaluation:

      .. code-block:: bash

         bash evaluations/run_eval.sh aloha_insertion_lerobot_act_eval \
           env.eval.rollout_epoch=50

To install only the ``gym-aloha`` environment without LeRobot ACT (for use with another policy), run ``bash requirements/install.sh embodied --env aloha``.

Both evaluation configs default to single-accelerator placement (``cluster.component_placement: {env,rollout: 0}``) with ``env.eval.total_num_envs: 10`` and ``env.eval.rollout_epoch: 5`` (50 episodes total), so they run out of the box on both 1-GPU and multi-GPU hosts. If you scale out across multiple env workers (for example, ``cluster.component_placement.env,rollout=0-3``), set ``env.eval.total_num_envs`` to a multiple of the env worker count.

.. dropdown:: Environment and Policy Details

   - **Supported tasks:** ``AlohaTransferCube-v0`` (preset ``env/aloha_transfer_cube.yaml``) and ``AlohaInsertion-v0`` (preset ``env/aloha_insertion.yaml``).
   - **Observations:** Wraps ``gym-aloha`` with ``obs_type="pixels_agent_pos"``. ``main_images`` contains the ``top`` camera RGB frames as ``uint8`` tensors of shape ``[N, 480, 640, 3]`` and ``states`` contains the 14-D bimanual joint positions.
   - **Actions:** 14-D joint position targets. ``LeRobotACTPolicy`` runs ACT's inference path (zero latent, checkpoint normalization) and executes the first ``rollout.model.num_action_chunks`` actions (default ``100``) of the predicted chunk. Checkpoints with ``temporal_ensemble_coeff`` enabled are not supported.
   - **Rewards and termination:** ``reward_type: success`` (default) emits ``reward_coef`` on task success (raw ``gym-aloha`` reward ``>= 4``); ``reward_type: staged`` scales ``gym-aloha``'s staged reward by ``reward_coef / 4``. Reaching success terminates the episode.
   - **Seeding:** Each episode is reset with its own seed. Under evaluation (``is_eval: true``) or ``use_ordered_reset_state_ids: true``, consecutive seeds starting from ``env.eval.seed`` (default ``1000``, matching LeRobot's evaluation convention) are distributed disjointly across env worker processes. When ``group_size > 1``, members of a group share the same per-episode seed even if one member auto-resets ahead of its peers.

.. dropdown:: Key Configuration

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - Field
        - Description
      * - ``env.eval.task_name``
        - ``gym-aloha`` task ID (``AlohaTransferCube-v0`` or ``AlohaInsertion-v0``).
      * - ``env.eval.total_num_envs``
        - Number of parallel environments (default ``10``). Must be divisible by the number of env workers.
      * - ``env.eval.rollout_epoch``
        - Number of rollout epochs (default ``5`` for 50 episodes; set ``50`` for 500 episodes).
      * - ``env.eval.max_episode_steps``
        - Episode horizon in simulator steps (default ``300``, matching ``gym-aloha``).
      * - ``env.eval.seed``
        - Starting evaluation seed (default ``1000``, matching LeRobot's evaluation setup).
      * - ``env.eval.reward_type``
        - ``success`` (default) or ``staged``.
      * - ``rollout.model.model_path``
        - Local directory or Hugging Face repo ID for a LeRobot ACT checkpoint.
      * - ``rollout.model.num_action_chunks``
        - Actions executed per policy call (default ``100``, must be between ``1`` and the checkpoint's ``chunk_size``).
      * - ``cluster.component_placement``
        - Defaults to ``env,rollout: 0`` so 10 environments run cleanly on any single-GPU or multi-GPU host.

Results and Troubleshooting
---------------------------

Logs are written to ``logs/<timestamp>-<config>/eval_embodiment.log``. See :doc:`../reference/results` for metric definitions (``eval/success_once``, ``eval/return``) and video recording (``env.eval.video_cfg.save_video=true``).

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Symptom
     - Fix
   * - MuJoCo rendering error on a headless host
     - ``run_eval.sh`` defaults to EGL; if EGL is unavailable, export ``MUJOCO_GL=osmesa`` and ``PYOPENGL_PLATFORM=osmesa`` before launching.
   * - ``total_num_envs`` validation error when scaling GPUs
     - Ensure ``env.eval.total_num_envs`` is divisible by the number of env workers configured in ``cluster.component_placement``.
   * - ``Temporal ensembling ... is not supported``
     - Use an ACT checkpoint with ``temporal_ensemble_coeff: null`` (chunked open-loop execution).
   * - Local checkpoint instead of Hugging Face Hub
     - Pass ``rollout.model.model_path=/path/to/local/act_checkpoint`` on the command line.
