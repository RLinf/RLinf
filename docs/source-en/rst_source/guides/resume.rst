Resume Training
===============

After an interruption, resume from the latest checkpoint that finished writing. Start with a working training config. For multi-node jobs, make sure every node can read and write the same checkpoint path.

Set the Save Interval
---------------------

Merge these settings into your runner config to keep the last 3 periodic checkpoints, spaced 50 steps apart. This example also saves a temporary checkpoint at each intervening step. If you run validation, use a save interval divisible by the validation interval.

.. code-block:: yaml

   runner:
     save_interval: 50
     max_ckpt_to_keep: 3
     enable_per_step_save: true

RLinf removes older temporary checkpoints only after a later step finishes writing. Temporary checkpoints support training resume but skip FSDP full weight exports and Megatron-Bridge Hugging Face exports.

Enable Asynchronous Saving
--------------------------

Merge the block for your training backend into the actor config. If a separate worker trains the critic, configure its backend separately under the critic.

.. tab-set::

   .. tab-item:: FSDP / FSDP2

      .. code-block:: yaml

         actor:
           fsdp_config:
             async_save: true

      Each rank takes a snapshot before a background thread writes it. Full weight export requires a parameter gather and extra CPU memory on rank 0 for the snapshot. If you only need to resume training, set ``actor.fsdp_config.save_full_model_weights`` to ``false``.

   .. tab-item:: Megatron

      .. code-block:: yaml

         actor:
           megatron:
             use_dist_ckpt: true
             ckpt_format: torch_dist
             async_save: true

      Megatron writes distributed checkpoints through its native async queue. Megatron-Bridge still exports Hugging Face weights synchronously. If you only need to resume training, set ``actor.megatron.save_hf_ckpt`` to ``false``.

Training can overlap background writes. Each save waits for the previous one to finish. If training stalls at every step, turn off per-step saves and keep periodic saves. See :doc:`basic_config` for scheduling and :doc:`agentic_config` for backend options.

Choose a Complete Checkpoint
----------------------------

Look for ``checkpoints/global_step_<N>`` in the original run's output directory. The number ``N`` counts completed training steps.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Task
     - Checkpoint root
   * - Embodied training, offline RL, SFT
     - ``${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints``
   * - Reasoning and Agent training
     - ``${runner.output_dir}/${runner.experiment_name}/checkpoints``

Suppose training stops while step 52 is writing. Use ``ls -la`` inside each step directory to check for hidden markers.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Directory
     - Markers
     - Decision
   * - ``global_step_50``
     - None, all files present
     - Keep as a periodic checkpoint.
   * - ``global_step_51``
     - Only ``.temporary``, all files present
     - Resume here. This is the latest complete snapshot.
   * - ``global_step_52``
     - Contains ``.in_progress``
     - Skip this unfinished save.

.. warning::

   Leave ``.in_progress`` in place. Other ranks or workers may still have outstanding writes even if the weights are present. Removing the marker bypasses the resume check.

Restart the Job
---------------

Point ``runner.resume_dir`` at the entire step directory. For the embodied run above, use the following setting.

.. code-block:: yaml

   runner:
     resume_dir: ${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints/global_step_51

For multi-node training, first make sure Ray is running on all nodes. Rerun the original ``rlinf train`` command and check the resume path and step in the log. After step 51, the next update is step 52.

Reasoning and SuperMimic also support ``runner.resume_dir: auto``. Reasoning searches the ``checkpoints`` directory under ``runner.logger.log_path``, so point the logger at the original experiment. It checks for the actor, the critic if configured, and ``data/data.pt``. SuperMimic checks for ``runner_state.json``. Both start from scratch if they find no complete checkpoint.

Identify Training State and Exported Weights
---------------------------------------------

Keep the whole step directory for training, including the model, optimizer, learning rate scheduler, random number generator state, and task-specific files. For inference weights, see :doc:`convertor`.

* FSDP stores training shards under ``actor/dcp_checkpoint/`` by default. With an exponential moving average (EMA), it also saves ``ema_checkpoint/``. Full exports put EMA weights in ``model_state_dict/full_weights.pt`` and live weights in ``raw_full_weights.pt`` alongside it. Without EMA, the first file holds the live weights.
* SAC and DAgger use ``local_shard`` when ``actor.fsdp_config.use_orig_params`` is true. IQL saves separate shards for the policy, critic, and value models. Keep every ``local_shard_checkpoint/checkpoint_rank_<rank>.pt`` file under each model. Resume with the same model, FSDP version, world size, sharding config, and rank-to-shard mapping.
* Megatron writes training state under ``actor/``. The layout depends on the checkpoint format. Keep the iteration directories and the file that tracks the saved iteration. The Megatron-Bridge export in ``hf_checkpoint/`` holds model files for inference.

To include another network or a data cursor, see :doc:`../extending/checkpoint`.
