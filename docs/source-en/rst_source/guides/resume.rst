Resume Training
===============

Configure periodic and per-step checkpoints, enable asynchronous background writes, and resume interrupted training from the latest complete step. Start with a working training config. For multi-node jobs, use a shared path that every node can read and write.

Set the Save Interval
---------------------

Per-step temporary checkpoints and asynchronous writes require ``runner.task_type: reasoning``. For other tasks, use ``runner.save_interval`` and ``runner.max_ckpt_to_keep`` alone.

Merge these settings into your runner config to save periodic checkpoints every 50 steps, keep the latest 3 complete periodic checkpoints, and write a temporary checkpoint at each intervening step. If you enable validation, set ``runner.save_interval`` to a multiple of ``runner.val_check_interval``.

.. code-block:: yaml

   runner:
     save_interval: 50
     max_ckpt_to_keep: 3
     enable_per_step_save: true

RLinf also saves a periodic checkpoint on the final step or when the run hits ``max_run_time``. Setting ``runner.max_ckpt_to_keep`` to ``null`` or a nonpositive value keeps all periodic checkpoints; temporary checkpoints do not count toward this limit, and RLinf removes an older temporary checkpoint once a later step finishes writing. Temporary checkpoints support full resume but skip FSDP full-weight and Megatron-Bridge Hugging Face exports.

Enable Asynchronous Saving
--------------------------

Merge the block for your training backend into the actor config. If a separate Megatron worker trains the critic, enable asynchronous saving under the critic too.

.. tab-set::

   .. tab-item:: FSDP / FSDP2

      .. code-block:: yaml

         actor:
           fsdp_config:
             async_save: true

      On periodic saves, rank 0 exports full weights by default. Without exponential moving average (EMA), the export finishes before any rank writes its shards. With EMA enabled, FSDP saves the training state first and the EMA weights second, both synchronously even with ``async_save: true``.

      With asynchronous saving, each rank takes a CPU snapshot and writes it in the background. Allow enough host memory for a copy of the weights and optimizer state, even with CPU offload.

      With StreamedAdamW, the writer reads the FP32 moments and master weights directly, so these tensors need no extra copy. The next optimizer update waits for the write to finish.

      To skip the export and reduce CPU memory use on rank 0, set ``actor.fsdp_config.save_full_model_weights`` to ``false``. You can extract full weights from shards later with :doc:`convertor`.

   .. tab-item:: Megatron

      .. code-block:: yaml

         actor:
           megatron:
             use_dist_ckpt: true
             ckpt_format: torch_dist
             async_save: true

      With distributed checkpoints enabled, RLinf defaults to ``torch_dist``. If your config already sets ``ckpt_format: torch``, change it as shown above.

      Megatron-Bridge still exports Hugging Face weights synchronously on periodic saves (skipped on temporary saves), so set ``actor.megatron.save_hf_ckpt`` to ``false`` if you only need to resume training.

Background writes overlap the next training steps, and each new save waits for the previous one to finish; on normal exit or early stop, RLinf commits any pending save before stopping workers. If training stalls waiting on disk I/O at every step, disable ``runner.enable_per_step_save`` or raise ``actor.fsdp_config.async_save_thread_count`` for FSDP. See :doc:`basic_config` and :doc:`agentic_config` for all scheduling and backend options.

Choose a Complete Checkpoint
----------------------------

Look for ``checkpoints/global_step_<N>`` in the original run's output directory, where ``N`` counts completed training steps.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Task
     - Checkpoint root
   * - Embodied training, offline RL, SFT, SuperMimic, ReFL
     - ``${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints``
   * - Reasoning, Agent, and Coding Online RL training
     - ``${runner.output_dir}/${runner.experiment_name}/checkpoints``

Suppose a reasoning run stops while step 52 is writing. Run ``ls -la`` inside each step directory to inspect hidden markers and pick the latest complete snapshot.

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

   Leave ``.in_progress`` in place. Other ranks or workers may still have outstanding writes even if the weights are present, and removing the marker bypasses the resume check.

Restart the Job
---------------

Point ``runner.resume_dir`` at the entire step directory, either in your YAML config or as a ``runner.resume_dir=...`` CLI override. For the reasoning run above, set the following option.

.. code-block:: yaml

   runner:
     resume_dir: ${runner.output_dir}/${runner.experiment_name}/checkpoints/global_step_51

For multi-node training, make sure Ray is running on all nodes first. Rerun the original ``rlinf train`` command and confirm the resume path and step in the log. After step 51, the next update is step 52.

Reasoning, Agent, and SuperMimic support ``runner.resume_dir: auto``. RLinf resumes from the latest complete checkpoint or starts from scratch if none exists.

* For Reasoning and Agent runs, point ``runner.logger.log_path`` at the original experiment directory. RLinf checks each step under ``checkpoints`` for ``actor/`` and ``data/data.pt``. If the run uses a critic, it also requires ``critic/``.
* SuperMimic: RLinf searches the experiment's ``checkpoints`` folder for ``runner_state.json``.

Identify Training State and Exported Weights
---------------------------------------------

Keep the whole step directory for training, including the model, optimizer, learning rate scheduler, random number generator state, and task-specific files. For inference weights, see :doc:`convertor`.

* FSDP stores training shards under ``actor/dcp_checkpoint/`` by default. With EMA enabled, it also saves ``actor/ema_checkpoint/``, writes EMA weights to ``actor/model_state_dict/full_weights.pt``, and writes live weights to ``actor/model_state_dict/raw_full_weights.pt`` alongside it; without EMA, ``full_weights.pt`` holds the live weights.
* SAC, DAgger, and IQL store rank-local shards (``local_shard_checkpoint/checkpoint_rank_<rank>.pt``) under each model directory in ``actor/`` (for IQL: policy, critic, and value subdirectories). Keep all rank files and resume with the same model, FSDP version, world size, sharding config, and rank mapping.
* Megatron writes training state under ``actor/`` in the layout of your checkpoint format. Keep the iteration directories and the file tracking the saved iteration. The Megatron-Bridge export under ``actor/hf_checkpoint/`` holds model files for inference.

To include another network or a data cursor, see :doc:`../extending/checkpoint`.
