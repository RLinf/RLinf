Franka Dexterous Hand Data Collection
=====================================

Overview
--------

Collect multi-view reward labels, review and crop datasets offline, train a multi-view ResNet reward model, and collect reward-guided demonstrations on a Franka arm fitted with a Ruiyan five-finger dexterous hand. Use this workflow when arm end-effector pose alone cannot tell whether a dexterous manipulation task succeeded.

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

      Label → Review & Crop → Train Reward → Collect Demos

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
   * - Review & crop
     - ``toolkits.dexhand``
     - Inspect labeled frames visually, discard bad frames, and apply matching normalized crops to reward and demo data.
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
     - 6-D Franka arm Cartesian motion plus 6-D normalized Ruiyan finger targets in ``[0, 1]``; executed commands are saved in demonstrations.
   * - Reward
     - SpaceMouse right-button binary labels during reward collection, then thresholded multi-view ResNet probabilities during demonstration collection.
   * - Prompt
     - Task instruction defined in ``examples/embodiment/config/env/realworld_dex_pnp.yaml``.

Hardware and Safety
-------------------

Complete the environment setup (:doc:`../../start/installation`) and the Franka plus Ruiyan hand configuration (:doc:`franka_dexhand`) before collecting data. That setup covers ``RLinf-dexterous-hands[glove]>=0.2.0``, optional ``backend: franka_ros``, and ``glove_config.pipeline_config``.

Active cameras are named in ``camera_serials`` order (``wrist_1``, ``wrist_2``, ...) unless renamed in ``override_cfg.camera_names``. Every name in ``camera_keys`` must match an enabled camera.

.. warning::

   Keep the emergency stop within reach and supervise every robot run. If you train a reward model on offline-cropped data, apply the matching raw-coordinate crop to ``override_cfg.camera_crop_regions`` before demo collection and RL so online inference sees the same views.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: Ruiyan Multi-View Workflow

      **1. Collect multi-view reward frames**

      On the Franka control node (single-node Ray cluster), run reward frame collection with ``examples/reward/config/dexhand_reward_model.yaml``:

      .. code-block:: bash

         bash examples/reward/realworld_collect_process_dataset.sh dexhand_reward_model

      The config sets ``runner.label_source: spacemouse_right``, ``runner.camera_keys: [wrist_1, global]``, and ``right_button_labels_only: True`` while disabling pose and model rewards.

      - Hold the SpaceMouse right button to label captured frames positive (``1``); release it to label frames negative (``0``). The right button never ends an episode.
      - Use the SpaceMouse puck, left button (hold or toggle per ``left_button_mode``), and data glove to drive the arm and fingers through both failures and task completions across multiple episodes.
      - Collection stops as soon as ``runner.num_success_frames`` (default ``200``) positive frames are recorded. Pressing ``Ctrl+C`` finishes the current step and flushes the partial episode.

      Each episode is written atomically to ``raw_reward_episodes/episode_XXXXXX.pt`` inside the run log directory, and the collector then creates an episode-level ``train.pt`` and ``val.pt`` split (keeping every episode intact in one split so adjacent frames stay separated).

      **2. Review and crop offline data (optional)**

      Inspect the raw episode files side by side and remove mislabeled or blurry frames (pass ``--dry-run`` on headless hosts; see ``toolkits/dexhand/DATASET_TOOLS.md`` for all options and backup behavior):

      .. code-block:: bash

         python -m toolkits.dexhand.review_classifier_data \
           --input ./logs/dexhand_reward/raw_reward_episodes \
           --output-dir ./logs/reviewed_reward

      To focus both the reward classifier and demonstrations on the task workspace, edit normalized ``[top, left, bottom, right]`` bounds in ``toolkits/dexhand/config/classifier_crop.yaml`` and run the offline crop tool:

      .. code-block:: bash

         python -m toolkits.dexhand.crop_classifier_data \
           --data-dir ./logs/reviewed_reward/review_20260101_000000 \
           --output-dir ./logs/cropped_reward \
           --crop-config toolkits/dexhand/config/classifier_crop.yaml

      After reviewing or cropping, rebuild ``train.pt`` and ``val.pt`` from one or more ``episode_*.pt`` directories that share ``camera_keys`` and preprocessing metadata:

      .. code-block:: bash

         python -m examples.reward.preprocess_reward_dataset \
           --raw-format labeled_frames \
           --raw-data-path ./logs/cropped_reward \
           --output-dir ./logs/processed_reward

      **3. Train the multi-view ResNet reward model**

      Copy ``train.pt`` and ``val.pt`` to the GPU node (or use shared storage) and train the multi-view classifier with ``examples/reward/config/dexhand_reward_training.yaml``:

      .. code-block:: bash

         bash examples/reward/run_reward_training.sh dexhand_reward_training \
           data.train_data_paths=./logs/processed_reward/train.pt \
           data.val_data_paths=./logs/processed_reward/val.pt

      The model applies a shared ResNet backbone to each view in ``actor.model.camera_keys`` order, concatenates the pooled per-view features, and trains with binary cross-entropy. Checkpoints embed camera-order and preprocessing signatures (``image_size`` and ``normalize``), so loading rejects any mismatched configuration.

      **4. Collect reward-guided demonstrations**

      Start a two-node Ray cluster linking the Franka control node (rank 0) and the GPU node (rank 1) per :doc:`../../guides/realworld_robot`. Configure ``examples/embodiment/config/realworld_collect_dexhand_data.yaml`` with your robot IP, serial ports, camera serials, and ``reward.model.camera_keys``, then launch demonstration collection with the trained checkpoint from the GPU node, where the reward worker's training dependencies are installed:

      .. code-block:: bash

         bash examples/embodiment/collect_data.sh realworld_collect_dexhand_data \
           reward.model.model_path=./logs/reward_model/checkpoints/best_model/full_weights.pt

      Key runtime behaviors during reward-guided collection:

      - **Remote reward inference**: With ``reward.use_reward_model: True`` and ``reward.standalone_realworld: True``, the collector starts the reward model on the GPU node and passes only its service name and ``reward.model.camera_keys`` to the environment, so the Franka control node needs no training dependencies while the GPU node scores multi-view frames over Ray.
      - **Success confirmation and manual abort**: Reaching ``reward.reward_threshold`` (default 0.9) for ``success_hold_steps`` consecutive steps (default 3) records success and ends the episode; a step counts when the success probability is above the threshold. With ``right_button_ends_episode: True``, clicking the SpaceMouse right button ends the episode immediately as a manual failure.
      - **Pause between episodes**: Set ``runner.pause_between_episodes: True`` to wait for Enter before resetting for the next episode.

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

         **Cropping demos and coordinate modes**

         To crop demonstration replay buffers or pickle episodes with the same crop file, pass ``--camera-keys`` with the main camera first (other cameras follow name order):

         .. code-block:: bash

            python -m toolkits.dexhand.crop_classifier_data \
              --data-dir ./logs/dexhand_demos/demo_buffer \
              --output-dir ./logs/cropped_demos \
              --crop-config toolkits/dexhand/config/classifier_crop.yaml \
              --camera-keys wrist_1 global

         In ``classifier_crop.yaml``, ``coordinates: stored`` defines crops relative to saved images, while ``coordinates: raw`` takes ``source_region`` (the raw camera fraction stored by the env) and converts raw-frame crops into stored coordinates.

Results and Troubleshooting
---------------------------

Reward runs save raw episodes under ``raw_reward_episodes/`` along with ``train.pt`` and ``val.pt``. Demonstration runs write replay buffers to ``demo_buffer/`` and optional episodes to ``pickle_episode/``.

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
   * - Offline crop rejects a ``raw`` crop region
     - Keep the crop bounds inside ``source_region`` (pixels outside ``source_region`` were never stored by the environment).
   * - Cross-node sync fails with an existing-file error
     - Use a fresh ``runner.logger.log_path`` or remove conflicting files on the destination node; identical files are skipped automatically.
