Franka Dexterous Hand Data Collection
=====================================

Overview
--------

Collect multi-view reward labels, review datasets offline, train a multi-view ResNet reward model, and collect reward-guided demonstrations on a Franka arm fitted with a Ruiyan five-finger dexterous hand. Use this workflow when arm end-effector pose alone cannot tell whether a dexterous manipulation task succeeded.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Robot
      :text-align: center

      Franka Emika Panda + Ruiyan 5-Finger Hand

   .. grid-item-card:: Sensors & Teleop
      :text-align: center

      Multi-View RealSense · SpaceMouse · Data Glove

   .. grid-item-card:: Workflow
      :text-align: center

      Label → Review → Train Reward → Collect Demos

   .. grid-item-card:: Hardware
      :text-align: center

      Controller Node + NVIDIA GPU Node

Tasks
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 34 46

   * - Stage
     - Entry / Tool
     - Description
   * - Reward labeling
     - ``dexhand_reward_model``
     - Capture synchronized multi-view frames labeled with the SpaceMouse right button and split complete episodes into ``train.pt`` and ``val.pt``.
   * - Review
     - ``toolkits.dexhand``
     - Inspect labeled frames offline and discard mislabeled or blurry ones.
   * - Reward training
     - ``dexhand_reward_training``
     - Train a multi-view ResNet classifier over ordered ``camera_keys`` with binary cross-entropy.
   * - Demo collection
     - ``realworld_collect_dexhand_data``
     - Collect demonstrations with two-node reward confirmation, optional pauses between episodes, and cross-node SHA-256 sync.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Field
     - Description
   * - Observation
     - Ordered uint8 RGB camera views (``[V, H, W, 3]``, default ``camera_keys: [wrist_1, global]``), arm proprioception, and measured 6-DoF Ruiyan hand positions.
   * - Action
     - 6-D Franka arm Cartesian motion plus 6-D normalized Ruiyan finger targets in ``[0, 1]``.
   * - Reward
     - SpaceMouse right-button binary labels during reward collection, then thresholded multi-view ResNet probabilities during demonstration collection.
   * - Prompt
     - Task instruction defined in ``examples/embodiment/config/env/realworld_dex_pnp.yaml``.

Hardware and Safety
-------------------

Complete the environment setup (:doc:`../../start/installation`) and the Franka plus Ruiyan hand configuration (:doc:`franka_dexhand`) before collecting data. That setup covers ``RLinf-dexterous-hands[glove]>=0.2.0`` and ``glove_config.pipeline_config``.

Active cameras are named in ``camera_serials`` order (``wrist_1``, ``wrist_2``, ...) unless renamed in ``override_cfg.camera_names``. Every name in ``camera_keys`` must match an enabled camera.

.. warning::

   Keep the emergency stop within reach and supervise every robot run.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: Ruiyan Multi-View Workflow

      **1. Collect multi-view reward frames**

      On the Franka control node (single-node Ray cluster), run reward frame collection with ``examples/reward/config/dexhand_reward_model.yaml``:

      .. code-block:: bash

         bash examples/reward/realworld_collect_process_dataset.sh dexhand_reward_model

      - Hold the SpaceMouse right button to label captured frames positive (``1``); release it to label frames negative (``0``). The right button never ends an episode.
      - Use the SpaceMouse puck, left button (hold or toggle per ``left_button_mode``), and data glove to drive the arm and fingers through both failures and task completions across multiple episodes.
      - Collection stops as soon as ``runner.num_success_frames`` (default ``200``) positive frames are recorded. Pressing ``Ctrl+C`` finishes the current step and flushes the partial episode.

      The script writes to a timestamped run directory, ``logs/<YYYYmmdd-HH:MM:SS>-dexhand_reward_model/`` (``<reward_run_dir>`` below). Episodes are saved under ``<reward_run_dir>/raw_episodes/`` and then split by episode into ``<reward_run_dir>/train.pt`` and ``val.pt``.

      **2. Review data offline (optional)**

      Inspect the raw episode files side by side and discard mislabeled or blurry frames. The review window needs a desktop session; on a headless host, ``--dry-run`` only validates the files:

      .. code-block:: bash

         python -m toolkits.dexhand.review_classifier_data \
           --input <reward_run_dir>/raw_episodes \
           --output-dir ./logs/reviewed_reward

      After reviewing, rebuild ``train.pt`` and ``val.pt`` from one or more ``episode_*.pt`` directories that share ``camera_keys`` and preprocessing metadata:

      .. code-block:: bash

         python -m examples.reward.preprocess_reward_dataset \
           --raw-format labeled_frames \
           --raw-data-path ./logs/reviewed_reward/review_<timestamp> \
           --output-dir ./logs/processed_reward

      **3. Train the multi-view ResNet reward model**

      Copy ``train.pt`` and ``val.pt`` to the GPU node (or use shared storage) and train the multi-view classifier with ``examples/reward/config/dexhand_reward_training.yaml``:

      .. code-block:: bash

         bash examples/reward/run_reward_training.sh dexhand_reward_training \
           data.train_data_paths=<reward_run_dir>/train.pt \
           data.val_data_paths=<reward_run_dir>/val.pt

      If you rebuilt the splits in step 2, pass ``./logs/processed_reward/train.pt`` and ``val.pt`` instead. Training writes to ``logs/<YYYYmmdd-HH:MM:SS>-dexhand_reward_training/`` (``<train_run_dir>`` below).

      The reward model encodes each camera view with a shared ResNet backbone and concatenates the features to predict task success. Keep the camera order and image preprocessing identical between training and deployment.

      **4. Collect reward-guided demonstrations**

      Start a two-node Ray cluster linking the Franka control node (rank 0) and the GPU node (rank 1) per :doc:`../../guides/realworld_robot`. Configure ``examples/embodiment/config/realworld_collect_dexhand_data.yaml`` with your robot IP, serial ports, camera serials, and ``reward.model.camera_keys``, then launch demonstration collection from the GPU node with the trained checkpoint:

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_collect_dexhand_data \
           reward.model.model_path=<train_run_dir>/dexhand-reward-training/checkpoints/best_model/actor/model_state_dict/full_weights.pt

      Key runtime behaviors during reward-guided collection:

      - **Remote reward inference**: The reward model runs on the GPU node, so the Franka control node needs no training dependencies.
      - **Success confirmation and manual abort**: Reaching ``reward.reward_threshold`` (default 0.9) for ``success_hold_steps`` consecutive steps (default 3) records success and ends the episode. With ``right_button_ends_episode: True``, clicking the SpaceMouse right button ends the episode immediately as a manual failure.
      - **Pause between episodes**: Set ``runner.pause_between_episodes: True`` to wait for Enter in the terminal that launched collection before resetting for the next episode; Ctrl+C stops collection.

      .. dropdown:: Advanced configuration (optional)

         **Key collection and reward parameters**

         .. list-table::
            :header-rows: 1
            :widths: 40 60

            * - Key
              - Effect
            * - ``runner.label_source``
              - ``spacemouse_right`` enables multi-view right-button labeling; ``keyboard`` uses single-view ``c`` / ``a`` labeling.
            * - ``runner.camera_keys``
              - Ordered view names stacked into ``[V, H, W, 3]`` samples (default ``[wrist_1, global]``).
            * - ``reward.use_reward_model``
              - Set ``True`` with ``reward.standalone_realworld: True`` to score multi-view frames on the GPU reward node during demo collection.
            * - ``env.eval.override_cfg.enable_pose_reward``
              - Set ``False`` when reward labels or the learned reward model determine task success.
            * - ``env.eval.override_cfg.success_hold_steps``
              - Consecutive positive reward steps required to mark an episode successful.

         **Review tool controls**

         .. list-table::
            :header-rows: 1
            :widths: 28 72

            * - Key
              - Action
            * - ``n`` / ``p`` (or arrows)
              - Next or previous frame.
            * - ``g`` / ``b``
              - Keep or discard the current frame and advance.
            * - ``1`` / ``2`` / ``0``
              - Filter to label 1, label 0, or all frames.
            * - ``s`` / ``q``
              - Save kept frames to ``review_<time>/`` or quit (prompts before discarding unsaved edits).

         **Review output and splitting**

         - Each save writes a ``review_<time>/`` folder under the output directory with the kept frames, a summary, and PNG previews. ``--replace-inputs`` overwrites the inputs instead, after backing them up.
         - Reviewing never changes a label, and frames you skip are kept.
         - The split keeps each episode whole, so ``--val-split`` counts episodes and both splits need both labels. ``--split-by frame`` splits frames instead, but neighboring frames then land in both splits and validation accuracy overstates generalization.

Results and Troubleshooting
---------------------------

Reward runs save raw episodes under ``raw_episodes/`` along with ``train.pt`` and ``val.pt``. Demonstration runs write replay buffers to ``demo_buffer/`` and optional episodes to ``pickle_episode/``.

Monitor training metrics in TensorBoard (``tensorboard --logdir ./logs``); see :doc:`Training metrics <../../reference/metrics>` for options, and continue to :doc:`franka_dexhand` for online RLPD training.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Symptom
     - Fix
   * - Episode split fails because a split lacks label 0 or label 1
     - Collect more episodes containing both positive and negative frames, or re-split with ``--split-by frame`` for quick iteration.
   * - Reward model rejects checkpoint on load
     - Match ``reward.model.camera_keys``, ``image_size``, and ``normalize`` to the values used during ``dexhand_reward_training``.
   * - Cross-node sync fails with an existing-file error
     - Use a fresh ``runner.logger.log_path`` or remove conflicting files on the destination node; identical files are skipped automatically.
