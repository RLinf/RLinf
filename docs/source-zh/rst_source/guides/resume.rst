断点续训
========

配置定期和逐步保存 checkpoint、开启异步写盘，并在训练中断后从最近写完的步数恢复训练。先准备一份能正常启动的训练配置，多机训练还需保证所有节点都能用同一路径读写 checkpoint。

设置保存频率
------------

仅推理和 Agent 训练（\ ``runner.task_type: reasoning``\ ）支持逐步保存和异步写盘。其他任务只需设置 ``runner.save_interval`` 和 ``runner.max_ckpt_to_keep``\ 。

把以下配置合并到 ``runner`` 中，即可每 50 步定期保存一次并保留最近 3 份，同时在间隔的每一步写入临时 checkpoint。开启验证后，``runner.save_interval`` 必须是 ``runner.val_check_interval`` 的整数倍。

.. code-block:: yaml

   runner:
     save_interval: 50
     max_ckpt_to_keep: 3
     enable_per_step_save: true

训练到达最后一步或触发 ``max_run_time`` 时也会定期保存。将 ``runner.max_ckpt_to_keep`` 设为 ``null`` 或非正数则保留全部定期 checkpoint；临时 checkpoint 不计入保留上限，后续步骤写完后，框架再删除更早的临时目录。临时 checkpoint 可完整恢复训练，但会跳过 FSDP 完整权重和 Megatron-Bridge 的 Hugging Face 权重导出。

开启异步保存
------------

按训练后端选择对应配置，合并到 actor 配置中。若使用独立的 Megatron critic，请在 critic 配置下单独启用。

.. tab-set::

   .. tab-item:: FSDP / FSDP2

      .. code-block:: yaml

         actor:
           fsdp_config:
             async_save: true

      定期保存时，rank 0 默认导出完整权重。未启用指数移动平均（EMA）时，各 rank 会等导出完成后再写入分片。启用 EMA 后，FSDP 先保存训练状态，再保存 EMA 权重，即使设置了 ``async_save: true``\ ，两次保存也都同步执行。

      开启异步保存后，各 rank 会创建 CPU 快照并在后台写入分片。即使开启了 CPU offload，也要为权重和优化器状态的副本预留内存。

      使用 StreamedAdamW 时，后台线程直接读取 FP32 一阶矩、二阶矩和主权重，无需额外复制这些张量。下一次优化器更新会等写盘完成。

      若只需续训或想减少 rank 0 的内存占用，可将 ``actor.fsdp_config.save_full_model_weights`` 设为 ``false``\ ，后续仍可用 :doc:`convertor` 从分片提取权重。

   .. tab-item:: Megatron

      .. code-block:: yaml

         actor:
           megatron:
             use_dist_ckpt: true
             ckpt_format: torch_dist
             async_save: true

      开启分布式 checkpoint 后，保存格式默认为 ``torch_dist``\ 。如果原配置中已有 ``ckpt_format: torch``\ ，请按上例修改。

      使用 Megatron-Bridge 时，定期保存仍会同步导出 Hugging Face 权重（临时保存自动跳过）；只需续训时，可将 ``actor.megatron.save_hf_ckpt`` 设为 ``false``\ 。

后台写盘可与后续训练步重叠，发起下一次保存时会先等待上一次写盘结束；正常结束或提前停止训练时，RLinf 会提交所有未完成的保存后再关闭 worker。若训练频繁卡在等待写盘上，建议关闭 ``runner.enable_per_step_save``\ ，FSDP 也可调大 ``actor.fsdp_config.async_save_thread_count``\ 。保存频率和后端参数分别见 :doc:`basic_config` 和 :doc:`agentic_config`\ 。

选择可恢复的目录
----------------

在原任务的输出目录下查找 ``checkpoints/global_step_<N>``\ ，其中 ``N`` 为已完成的训练步数。

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 任务
     - checkpoint 根目录
   * - 具身训练、离线 RL、SFT、SuperMimic、ReFL
     - ``${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints``
   * - 推理训练、Agent 训练、Coding Online RL 训练
     - ``${runner.output_dir}/${runner.experiment_name}/checkpoints``

假设推理训练在第 52 步写盘期间中断，用 ``ls -la`` 查看各步目录内的隐藏标记，选出最新写完的快照。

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
     - 最近写完的快照，优先用于续训
   * - ``global_step_52``
     - 有 ``.in_progress``
     - 写入未完成，跳过

.. warning::

   请保留 ``.in_progress`` 标记。即使目录下已有部分权重文件，其他 rank 或 worker 也可能尚未写完；手动删除标记会绕过恢复检查。

恢复训练
--------

把 ``runner.resume_dir`` 指向选定的整步目录，可以直接写入 YAML 配置，也可以在命令行传入 ``runner.resume_dir=...`` 覆盖。以上述推理训练为例，配置如下。

.. code-block:: yaml

   runner:
     resume_dir: ${runner.output_dir}/${runner.experiment_name}/checkpoints/global_step_51

多机训练前先确认所有节点都已启动 Ray。重新运行原来的 ``rlinf train`` 命令，在日志中核对恢复路径和步数；第 51 步完成后，下一次更新会从第 52 步开始。

推理、Agent 和 SuperMimic 训练支持 ``runner.resume_dir: auto``\ 。RLinf 从最新的完整 checkpoint 恢复训练。找不到完整 checkpoint 时，从头训练。

* 推理和 Agent 训练需将 ``runner.logger.log_path`` 指向原实验目录。RLinf 会检查 ``checkpoints`` 下的步目录是否包含 ``actor/`` 和 ``data/data.pt``\ 。如果启用了 critic，还需有 ``critic/`` 目录。
* SuperMimic：RLinf 会在实验的 ``checkpoints`` 目录下检查 ``runner_state.json``\ 。

核对训练状态和导出权重
----------------------

续训时需保留步目录下的全部文件，包括模型、优化器、学习率调度器、随机数状态及任务专用文件。仅需推理权重时，参见 :doc:`convertor`\ 。

* FSDP 默认将训练分片保存在 ``actor/dcp_checkpoint/``\ 。启用 EMA 后，还会保存 ``actor/ema_checkpoint/``\ ，并将 EMA 权重写入 ``actor/model_state_dict/full_weights.pt``\ 、实时训练权重写入同级的 ``actor/model_state_dict/raw_full_weights.pt``\ ；未启用 EMA 时，``full_weights.pt`` 直接保存实时权重。
* SAC、DAgger 和 IQL 在 ``actor/`` 下为各模型保存 rank 本地分片（``local_shard_checkpoint/checkpoint_rank_<rank>.pt``\ ；IQL 会按 policy、critic 和 value 分目录存放）。续训时需保留全部 rank 文件，并保持模型、FSDP 版本、world size、分片策略和 rank 映射不变。
* Megatron 将训练状态保存在 ``actor/`` 下，目录布局取决于 checkpoint 格式，需保留迭代目录和记录最新迭代步数的文件。Megatron-Bridge 导出的推理权重位于 ``actor/hf_checkpoint/``\ 。

如需在模型中额外保存网络或数据游标，参见 :doc:`../extending/checkpoint`\ 。
