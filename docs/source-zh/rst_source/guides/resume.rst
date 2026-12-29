断点续训
========

配置定期和每步 checkpoint、开启异步保存，并在训练中断后从最近的完整步数恢复。开始前准备一份可正常运行的训练配置；多机任务需使用所有节点都能读写的共享目录。

设置保存周期
------------

每步临时 checkpoint 和异步保存仅用于推理与智能体训练（``runner.task_type: reasoning``）。其他任务类型只需配置 ``runner.save_interval`` 和 ``runner.max_ckpt_to_keep``。

在 runner 配置中加入以下配置项，每 50 步保存一次定期 checkpoint，最多保留最近 3 份完整定期 checkpoint，并在中间每一步写入临时 checkpoint。开启验证时，``runner.save_interval`` 必须是 ``runner.val_check_interval`` 的整数倍。

.. code-block:: yaml

   runner:
     save_interval: 50
     max_ckpt_to_keep: 3
     enable_per_step_save: true

``runner.save_interval`` 为正数时，RLinf 在最后一步也会保存一份定期 checkpoint。将 ``runner.max_ckpt_to_keep`` 设为 ``null`` 或 ``<= 0`` 可保留全部定期 checkpoint。临时 checkpoint 支持完整续训、跳过推理权重导出，且不受 ``runner.max_ckpt_to_keep`` 限制；只有后续步骤保存完成后，RLinf 才会删除旧的临时 checkpoint。

开启异步保存
------------

按训练后端选择对应的 actor 配置。沿用默认值时，只需复制第一行注释之前的配置。如果启用了独立的 Megatron critic，在 ``critic.megatron`` 下添加相同配置。

.. tab-set::

   .. tab-item:: Megatron
      :sync: megatron

      .. code-block:: yaml

         actor:
           megatron:
             use_dist_ckpt: true
             ckpt_format: torch_dist
             async_save: true

             # 以下为可选项的默认值
             async_strategy: mcore
             ckpt_fully_parallel_save: false
             ckpt_fully_parallel_save_process_group: dp
             ckpt_assume_constant_structure: false
             save_hf_ckpt: true

             # 仅在加载分布式 checkpoint 时生效
             dist_ckpt_strictness: assume_ok_unexpected

      开启 ``use_dist_ckpt`` 后，``ckpt_format`` 默认为 ``torch_dist``；如果原配置显式写了 ``ckpt_format: torch``，需按上方示例一并修改。

      使用 Megatron-Bridge 时，定期保存仍会同步导出 Hugging Face 权重。如果只需用于断点续训，可将 ``actor.megatron.save_hf_ckpt`` 设为 ``false``。

   .. tab-item:: FSDP / FSDP2
      :sync: fsdp

      .. code-block:: yaml

         actor:
           fsdp_config:
             async_save: true

             # 以下为可选项的默认值
             async_save_pinned_memory: true
             async_save_thread_count: 1
             save_full_model_weights: true

      FSDP 仅支持异步保存 DCP（PyTorch Distributed Checkpoint）格式的 actor checkpoint。FSDP critic 和按 rank 分片保存的 checkpoint 需关闭异步保存。启用 EMA 后，RLinf 会自动改用同步保存。

      定期保存时，rank 0 默认先同步导出完整模型权重，再由各 rank 异步写入 DCP 分片。将 ``actor.fsdp_config.save_full_model_weights`` 设为 ``false`` 可跳过这一步，降低 rank 0 的主机内存峰值；后续需要完整权重时，可按 :doc:`convertor` 从 DCP 分片提取。

      异步保存时，每个 rank 会先在主机内存中拷贝一份模型与优化器快照再后台落盘。即使开启了 CPU offload，也要预留足够的主机内存。使用 StreamedAdamW 时，后台线程直接从主机状态原地写盘，无需额外拷贝，下一次优化器更新会自动等待写盘完成。

后台写盘与后续 rollout 及训练步重叠执行，新一次保存开始前会自动等待上一次写入结束。训练正常结束或提前停止时，RLinf 会先完成待写入的 checkpoint 再关闭 worker；发生异常时则会中止未完成的写入，避免留下不完整的快照。

如果磁盘 I/O 导致每步阻塞，可以关闭 ``runner.enable_per_step_save``，或在 FSDP 下调高 ``actor.fsdp_config.async_save_thread_count``。更多 runner 与后端配置项见 :doc:`basic_config` 和 :doc:`agentic_config`。

Checkpoint 布局
---------------

RLinf 将每步状态保存在 ``checkpoints/global_step_<N>`` 目录下，其中 ``N`` 为已完成的训练步数。恢复训练时需保留整个步数目录；需要导出推理权重时见 :doc:`convertor`。

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 任务类型
     - Checkpoint 根目录
   * - 具身训练、离线 RL、SFT、SuperMimic、ReFL
     - ``${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints``
   * - 推理、智能体与在线代码 RL
     - ``${runner.output_dir}/${runner.experiment_name}/checkpoints``

按训练后端和 checkpoint 格式切换下方标签，查看对应的目录结构。

.. tab-set::

   .. tab-item:: Megatron
      :sync: megatron

      Megatron 根据 ``actor.megatron.use_dist_ckpt`` 选择标准 ``torch`` 格式或分布式 ``torch_dist`` 格式。

      .. tab-set::

         .. tab-item:: 标准格式（torch）

            ``use_dist_ckpt: false`` 且 ``ckpt_format: torch`` 时，Megatron 按并行 rank 将文件保存在 ``mp_rank_*`` 目录下（以下为 2 路张量并行示例）：

            .. code-block:: text

               logs/grpo-1.5b/checkpoints/
               ├── global_step_50/
               │   ├── actor/
               │   │   ├── iter_0000050/
               │   │   │   ├── mp_rank_00/
               │   │   │   │   ├── distrib_optim.pt
               │   │   │   │   └── model_optim_rng.pt
               │   │   │   └── mp_rank_01/
               │   │   │       ├── distrib_optim.pt
               │   │   │       └── model_optim_rng.pt
               │   │   └── latest_checkpointed_iteration.txt
               │   └── data/
               │       └── data.pt
               └── global_step_100/
                   └── …

            * **分片权重**：``mp_rank_*`` 遵循 Megatron 模型并行布局，每个 GPU 只重新加载各自的分片。
            * **优化器与 RNG 状态**：``distrib_optim.pt`` 和 ``model_optim_rng.pt`` 保存分布式优化器参数与随机数生成器状态，保证续训可复现。
            * **数据采样器**：``data/data.pt`` 保存 dataloader 状态，避免样本遗漏或重复。

         .. tab-item:: 分布式格式（torch_dist）

            ``use_dist_ckpt: true`` 且 ``ckpt_format: torch_dist``\ （开启 ``async_save: true`` 时必需）时，Megatron 将分片张量写入 ``iter_<step>`` 下的 PyTorch 分布式 checkpoint 文件（以下为 2 个 rank 示例）：

            .. code-block:: text

               logs/grpo-1.5b/checkpoints/
               ├── global_step_50/
               │   ├── actor/
               │   │   ├── iter_0000050/
               │   │   │   ├── .metadata
               │   │   │   ├── __0_0.distcp
               │   │   │   ├── __1_0.distcp
               │   │   │   ├── common.pt
               │   │   │   └── metadata.json
               │   │   └── latest_checkpointed_iteration.txt
               │   └── data/
               │       └── data.pt
               └── global_step_100/
                   └── …

            * **分片张量**：``.distcp`` 文件保存分片模型权重与分布式优化器状态，由 ``.metadata`` 和 ``metadata.json`` 索引。
            * **共享状态**：``common.pt`` 保存公共训练元数据、学习率调度器和 RNG 状态；``latest_checkpointed_iteration.txt`` 记录已保存的步数。
            * **数据采样器与权重导出**：``data/data.pt`` 保存 dataloader 状态。使用 Megatron-Bridge 且 ``actor.megatron.save_hf_ckpt: true`` 时，定期保存会在 ``actor/hf_checkpoint/`` 下额外导出 Hugging Face 推理权重。

   .. tab-item:: FSDP / FSDP2
      :sync: fsdp

      FSDP 和 FSDP2 根据 actor worker 的实现，使用 DCP（PyTorch Distributed Checkpoint）或按 rank 保存的 ``local_shard`` 格式。

      .. tab-set::

         .. tab-item:: 分布式格式（DCP）

            默认情况下，FSDP 将分布式分片写入 ``actor/dcp_checkpoint/``：

            .. code-block:: text

               experiment_name/checkpoints/
               ├── global_step_50/
               │   └── actor/
               │       ├── dcp_checkpoint/
               │       │   ├── __0_0.distcp
               │       │   ├── __1_0.distcp
               │       │   ├── __2_0.distcp
               │       │   └── __3_0.distcp
               │       └── model_state_dict/
               │           └── full_weights.pt
               └── global_step_100/
                   └── …

            DCP 将模型、优化器、学习率调度器和 RNG 状态存入一组 ``.distcp`` 文件。定期保存默认同时导出 ``model_state_dict/full_weights.pt``\ （除非 ``actor.fsdp_config.save_full_model_weights`` 设为 ``false``）。

            开启 EMA 后，RLinf 还会保存 ``actor/ema_checkpoint/``，将 EMA 权重写入 ``full_weights.pt``，并将当前训练权重保留在 ``raw_full_weights.pt``。恢复训练时应使用完整的 ``global_step_<N>`` 目录以还原全部训练状态。

         .. tab-item:: 按 Rank 分片（local_shard）

            部分 worker 为每个 rank 单独保存一个文件。SAC 和 DAgger 在 ``actor.fsdp_config.use_orig_params`` 为 ``true`` 时选择 ``local_shard`` 格式，IQL 则用这种格式保存 policy、critic 和 value 模型。例如，两个 rank 的 SAC actor 目录结构如下：

            .. code-block:: text

               global_step_50/actor/
               └── local_shard_checkpoint/
                   ├── checkpoint_rank_0.pt
                   └── checkpoint_rank_1.pt

            每个文件保存对应 rank 的模型分片、优化器状态、学习率调度器状态和 RNG 状态。FSDP2 会将局部张量恢复到当前模型的分布式参数中，也支持各 rank 分片大小不等的参数。

            恢复训练时必须保持模型、FSDP 版本、world size、分片配置和 rank 与分片的对应关系一致，``local_shard`` 不会为不同拓扑重新分配分片。请保留全部 rank 文件并将 ``runner.resume_dir`` 指向步数目录，worker 会自动识别对应的 checkpoint 格式。

选择完整的 Checkpoint
---------------------

假设推理任务在第 52 步写盘途中中断。在各步目录中运行 ``ls -la`` 查看隐藏标记文件，即可判断最新的完整快照。

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - 目录
     - 标记文件
     - 处理方式
   * - ``global_step_50``
     - 无标记，文件完整
     - 作为定期 checkpoint 保留。
   * - ``global_step_51``
     - 仅有 ``.temporary``，文件完整
     - 从此处恢复，这是最新的完整快照。
   * - ``global_step_52``
     - 包含 ``.in_progress``
     - 跳过，写入尚未完成。

.. warning::

   不要手动删除 ``.in_progress``。即使部分权重文件已经落盘，其他 rank 或 worker 的写入可能仍未结束，删除标记会绕过续训完整性校验。

重启训练任务
------------

将 ``runner.resume_dir`` 指向完整的步数目录（可在 YAML 中配置，或在命令行用 ``runner.resume_dir=...`` 覆盖）。沿用上例恢复第 51 步：

.. code-block:: yaml

   runner:
     resume_dir: ${runner.output_dir}/${runner.experiment_name}/checkpoints/global_step_51

多机任务先确认各节点已启动 Ray，再运行与原任务相同的 ``rlinf train`` 命令。RLinf 会恢复模型分片、优化器、学习率调度器、RNG 和 dataloader 状态，并从已保存的步数继续训练。查看训练日志，确认已加载指定路径，且下一次更新从第 52 步开始。如果恢复的步数已达到 ``runner.max_steps``，任务会直接退出，不再执行额外训练步。

显式指定路径时会拒绝包含 ``.in_progress`` 的目录。推理、智能体和 SuperMimic 任务还支持 ``runner.resume_dir: auto``，会自动跳过未完成的目录并加载最新完整快照；如果目录下没有可用 checkpoint，则从头训练：

* **推理与智能体**：将 ``runner.logger.log_path`` 指向原实验目录（默认为 ``${runner.output_dir}/${runner.experiment_name}``）。RLinf 会从其 ``checkpoints/`` 目录下选择最新的完整步数。
* **SuperMimic**：从 ``checkpoints/`` 下选择包含 ``runner_state.json`` 的最大步数目录。

用持久化组快速续训
------------------

使用 session server 的异步 Agentic 训练可以同时开启每步 checkpoint（``runner.enable_per_step_save: true`` 或 ``runner.save_interval: 1``）与 ``session_server.disk_offload.persist_completed_groups: true``。重启后，RLinf 直接续训已恢复的 rollout 组，不重复投放对应 prompt，并在对应步数的 checkpoint（含异步保存）提交后自动删除持久化文件。完整 YAML 配置、存储模式与目录隔离要求见 :ref:`session-server-persist-groups`。
