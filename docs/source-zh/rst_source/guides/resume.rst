断点续训
========

训练中断后，选择最近一次写完的 checkpoint，就能从保存的步数继续训练。先准备一份能正常启动的训练配置。多机训练还要确保所有节点都能用同一路径读写 checkpoint。

设置保存频率
------------

把以下配置合并到原有的 ``runner`` 配置中。每 50 步定期保存一次，保留最近 3 份。其余每步都保存一份临时 checkpoint。开启验证后，保存间隔应当是验证间隔的整数倍。

.. code-block:: yaml

   runner:
     save_interval: 50
     max_ckpt_to_keep: 3
     enable_per_step_save: true

新的一步写完后，RLinf 才清理更早的临时目录。临时 checkpoint 可以续训，但会跳过 FSDP 完整权重和 Megatron-Bridge 的 Hugging Face 权重导出。

开启异步保存
------------

按训练后端选择一段配置，合并到原有的 actor 配置中。如果 critic 由独立的 worker 训练，在 critic 配置下单独设置对应后端。

.. tab-set::

   .. tab-item:: FSDP / FSDP2

      .. code-block:: yaml

         actor:
           fsdp_config:
             async_save: true

      每个 rank 先准备好本步快照，再交给后台线程写盘。导出完整权重需要先聚合参数，rank 0 还要为快照预留额外的 CPU 内存。只需续训时，可以将 ``actor.fsdp_config.save_full_model_weights`` 设为 ``false``\ 。

   .. tab-item:: Megatron

      .. code-block:: yaml

         actor:
           megatron:
             use_dist_ckpt: true
             ckpt_format: torch_dist
             async_save: true

      Megatron 用原生异步队列写分布式 checkpoint。使用 Megatron-Bridge 时，Hugging Face 权重仍同步导出。只需续训时，可以将 ``actor.megatron.save_hf_ckpt`` 设为 ``false``\ 。

后台写盘可以和训练重叠。下一次保存前，训练会等上一次写盘完成。如果每步都要等很久，可以关闭逐步保存，保留定期保存。保存频率和后端选项分别见 :doc:`basic_config` 和 :doc:`agentic_config`\ 。

选择可恢复的目录
----------------

在原任务的输出路径下查找 ``checkpoints/global_step_<N>``\ 。其中 ``N`` 是已完成的训练步数。

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - 任务
     - checkpoint 根目录
   * - 具身训练、离线 RL、SFT
     - ``${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints``
   * - 推理训练、Agent 训练
     - ``${runner.output_dir}/${runner.experiment_name}/checkpoints``

例如，训练在第 52 步写盘期间中断。用 ``ls -la`` 查看各步目录里的隐藏文件，再决定从哪一步恢复。

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - 目录
     - 标记
     - 用途
   * - ``global_step_50``
     - 无标记，文件齐全
     - 定期保存，可恢复
   * - ``global_step_51``
     - 只有 ``.temporary``\ ，文件齐全
     - 最近一次写完的快照，优先选用
   * - ``global_step_52``
     - 有 ``.in_progress``
     - 写入尚未完成，跳过

.. warning::

   请保留 ``.in_progress`` 标记。即使目录下已经有权重文件，其他 rank 或 worker 也可能还没写完。手动删除标记会绕过恢复检查。

恢复训练
--------

如果上例是具身训练任务，把 ``runner.resume_dir`` 指向第 51 步的 checkpoint 目录。

.. code-block:: yaml

   runner:
     resume_dir: ${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints/global_step_51

多机训练时，先确认所有节点都已启动 Ray。重新执行原来的 ``rlinf train`` 命令，检查日志中的恢复路径和步数。第 51 步已经完成，下一次更新是第 52 步。

推理训练和 SuperMimic 还支持 ``runner.resume_dir: auto``\ 。推理训练会在 ``runner.logger.log_path`` 下的 ``checkpoints`` 中查找，确保日志路径指向原实验。它会检查 actor、按需保存的 critic 和 ``data/data.pt``\ 。SuperMimic 会检查 ``runner_state.json``\ 。找不到完整的 checkpoint 时，这两种任务都会从头训练。

核对训练状态和导出权重
----------------------

续训时请保留该步目录里的全部文件，包括模型、优化器、学习率调度器、随机数状态和任务专用文件。只需要推理权重时，参见 :doc:`convertor`\ 。

* FSDP 默认把训练状态分片保存在 ``actor/dcp_checkpoint/``\ 。启用指数移动平均（EMA）后，另存 ``ema_checkpoint/``\ 。如果开启完整权重导出，``model_state_dict/full_weights.pt`` 保存 EMA 权重，``raw_full_weights.pt`` 保存原始权重。未启用 EMA 时，前者直接保存原始权重。
* SAC 和 DAgger 在 ``actor.fsdp_config.use_orig_params`` 为真时使用 ``local_shard``\ 。IQL 的 policy、critic 和 value 模型各自保存一套分片。保留每个模型目录下的全部 ``local_shard_checkpoint/checkpoint_rank_<rank>.pt`` 文件，恢复时保持模型、FSDP 版本、world size、分片配置和 rank 映射一致。
* Megatron 把训练状态写到 ``actor/`` 下，文件布局取决于 checkpoint 格式。保留迭代目录和记录迭代步数的文件。Megatron-Bridge 导出的 ``hf_checkpoint/`` 只包含推理所需的模型文件。

如果模型还需要保存额外的网络或数据游标，参见 :doc:`../extending/checkpoint`\ 。
