Checkpoint 设计与接入
=====================

接入 checkpoint 时，要让模型、优化器和数据游标恢复到同一个训练步。以 PPO 为例，actor 和 critic 分属两个 worker 组时，由 runner 协调保存。两者共用一个 FSDP worker 时，在这个 worker 里声明两个模型。配置和续训步骤见 :doc:`../guides/resume`\ 。

各层职责
--------

先看状态归谁管，再决定在哪一层接入。同步和异步保存共用一套接口。

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - 层次
     - 接口或类
     - 职责
   * - 训练循环
     - runner 的保存和恢复方法
     - 选定步数和目录，安排各组 worker 的调用顺序，并保存任务进度。
   * - 跨步协调
     - ``CheckpointManager``\ （``rlinf/utils/runner_utils.py``\ ）
     - 跟踪写入进度，确认可恢复的 checkpoint，并清理旧目录。
   * - 单步保存
     - ``CheckpointTransaction``\ （``rlinf/utils/runner_utils.py``\ ）
     - 跟踪本次保存涉及的 worker 组，向各组传入相同的步数和临时标志。
   * - 训练组件
     - actor、critic 等 worker
     - 每个 rank 保存和恢复自己负责的状态，并向 runner 报告写入进度。
   * - 训练后端
     - ``FSDPModelManager``\ （``rlinf/hybrid_engines/fsdp/fsdp_model_manager.py``\ ）和 ``MegatronModelManager``\ （``rlinf/hybrid_engines/megatron/megatron_model_manager.py``\ ）
     - 实现 worker 的保存与加载接口，并保护快照不被后续训练改写。
   * - 后台写入
     - ``CheckpointTask``\ （``rlinf/utils/checkpoint.py``\ ）
     - 管理本进程的写入队列，将完成状态和异常传回 worker。

第 N 步训练结束并把快照入队后，第 N+1 步的训练可以和后台写盘并行执行。图中以一次轮询就确认写完为例。

.. raw:: html

   <div style="overflow-x:auto;margin:1.25rem 0">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 966" width="100%" role="img" aria-label="第 N 步完成训练后，worker 捕获快照并入队，第 N+1 步训练与后台写盘并行执行，所有 rank 写完后管理器才提交第 N 步。" font-family="Arial, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif" style="display:block;min-width:780px">
       <defs>
         <marker id="ckpt-zh-call" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#2563eb"/></marker>
         <marker id="ckpt-zh-reply" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#0d9488"/></marker>
         <marker id="ckpt-zh-queue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#ea580c"/></marker>
         <marker id="ckpt-zh-train" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#7c3aed"/></marker>
       </defs>
       <rect x="2" y="2" width="1116" height="962" rx="17" fill="#fff" stroke="#dbe3ed" stroke-width="1.5"/>
       <text x="26" y="40" text-anchor="start" font-size="23" font-weight="700" fill="#0f172a">异步 checkpoint 的保存时序</text>
       <path d="M690 34H724" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="734" y="39" text-anchor="start" font-size="15" fill="#475569">调用</text>
       <path d="M805 34H839" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-zh-reply)"/>
       <text x="849" y="39" text-anchor="start" font-size="15" fill="#475569">返回</text>
       <path d="M924 34H958" fill="none" stroke="#ea580c" stroke-width="2.3" marker-end="url(#ckpt-zh-queue)"/>
       <text x="968" y="39" text-anchor="start" font-size="15" fill="#475569">后台写入</text>
       <!-- Runner, transaction, worker group and per-rank queue -->
       <rect x="118" y="68" width="200" height="64" rx="10" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.6"/>
       <text x="218" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#312e81">Runner</text>
       <text x="218" y="117" text-anchor="middle" font-size="14.5" fill="#312e81">训练循环</text>
       <rect x="338" y="68" width="264" height="64" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
       <text x="470" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#1e40af">CheckpointManager</text>
       <text x="470" y="117" text-anchor="middle" font-size="14.5" fill="#1e40af">CheckpointTransaction</text>
       <rect x="631" y="68" width="238" height="64" rx="10" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>
       <text x="750" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#0f766e">Actor / Critic Worker</text>
       <text x="750" y="117" text-anchor="middle" font-size="14.5" fill="#0f766e">每个 rank 捕获快照</text>
       <rect x="889" y="68" width="210" height="64" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="1.6"/>
       <text x="994" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#9a3412">CheckpointTask</text>
       <text x="994" y="117" text-anchor="middle" font-size="14.5" fill="#9a3412">每个进程的写入队列</text>
       <!-- Phase bands -->
       <rect x="18" y="148" width="1084" height="112" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="148" width="90" height="112" rx="11" fill="#e0e7ff" stroke="#c7d2fe" stroke-width="1.25"/>
       <text x="63" y="199" text-anchor="middle" font-size="16" font-weight="700" fill="#3730a3">第 N 步</text>
       <text x="63" y="221" text-anchor="middle" font-size="14" fill="#3730a3">训练</text>
       <rect x="18" y="270" width="1084" height="308" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="270" width="90" height="308" rx="11" fill="#dbeafe" stroke="#bfdbfe" stroke-width="1.25"/>
       <text x="63" y="418" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">第 N 步</text>
       <text x="63" y="442" text-anchor="middle" font-size="14" fill="#1e40af">捕获快照</text>
       <rect x="18" y="588" width="1084" height="150" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="588" width="90" height="150" rx="11" fill="#ede9fe" stroke="#ddd6fe" stroke-width="1.25"/>
       <text x="63" y="658" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">第 N+1 步</text>
       <text x="63" y="682" text-anchor="middle" font-size="14" fill="#5b21b6">并行执行</text>
       <rect x="18" y="748" width="1084" height="200" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="748" width="90" height="200" rx="11" fill="#ccfbf1" stroke="#99f6e4" stroke-width="1.25"/>
       <text x="63" y="843" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">第 N 步</text>
       <text x="63" y="867" text-anchor="middle" font-size="14" fill="#0f766e">提交结果</text>
       <!-- Lifelines -->
       <path d="M218 132V882" fill="none" stroke="#a5b4fc" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M470 132V882" fill="none" stroke="#93c5fd" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M750 132V882" fill="none" stroke="#5eead4" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M994 132V882" fill="none" stroke="#fdba74" stroke-width="1.7" stroke-dasharray="6 5"/>
       <!-- Phase 1: Step N Train -->
       <rect x="131" y="162" width="713" height="84" rx="10" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4"/>
       <text x="150" y="185" text-anchor="start" font-size="17" font-weight="700" fill="#5b21b6">第 N 步训练更新</text>
       <rect x="151" y="194" width="178" height="40" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="240" y="220" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">前向传播</text>
       <rect x="377" y="194" width="178" height="40" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="466" y="220" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">反向传播</text>
       <rect x="601" y="194" width="216" height="40" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="709" y="220" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">优化器更新</text>
       <path d="M329 214H375" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-zh-train)"/>
       <path d="M555 214H599" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-zh-train)"/>
       <rect x="891" y="174" width="206" height="60" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.25" stroke-dasharray="5 4"/>
       <text x="994" y="199" text-anchor="middle" font-size="15.5" font-weight="700" fill="#64748b">空闲</text>
       <text x="994" y="221" text-anchor="middle" font-size="13.5" fill="#64748b">（或仍在写第 N-1 步）</text>
       <!-- Phase 2: Step N Capture -->
       <path d="M218 308H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="344" y="299" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M218 324 H416 V358 H222" fill="none" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ckpt-zh-call)"/>
       <rect x="240" y="329" width="156" height="24" rx="6" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1"/>
       <text x="318" y="346" text-anchor="middle" font-size="14.5" font-weight="700" fill="#1e40af">_save_checkpoint()</text>
       <path d="M218 396H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="344" y="387" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">begin_save()</text>
       <path d="M218 440H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="344" y="431" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">save_worker()</text>
       <path d="M470 440H750" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="610" y="431" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">save_checkpoint()</text>
       <rect x="490" y="366" width="236" height="40" rx="8" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.25"/>
       <text x="608" y="391" text-anchor="middle" font-size="14.5" font-weight="700" fill="#1e40af">创建 .in_progress 标记</text>
       <rect x="540" y="282" width="535" height="68" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.25"/>
       <text x="562" y="309" text-anchor="start" font-size="16" font-weight="700" fill="#0f766e">FSDP</text>
       <text x="688" y="309" text-anchor="start" font-size="15" fill="#0f172a">按 ModelCheckpoint 声明准备状态</text>
       <text x="562" y="335" text-anchor="start" font-size="16" font-weight="700" fill="#0f766e">Megatron</text>
       <text x="688" y="335" text-anchor="start" font-size="15" fill="#0f172a">准备分布式训练状态</text>
       <path d="M750 478H994" fill="none" stroke="#ea580c" stroke-width="2.3" marker-end="url(#ckpt-zh-queue)"/>
       <text x="872" y="469" text-anchor="middle" font-size="16" font-weight="700" fill="#9a3412">快照入队</text>
       <path d="M750 536H470" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-zh-reply)"/>
       <text x="610" y="527" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">True · 仍有写入</text>
       <path d="M470 564H218" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-zh-reply)"/>
       <text x="344" y="555" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">退出保存块，保留事务</text>
       <!-- Phase 3: Step N+1 Overlap & Background Write -->
       <rect x="131" y="600" width="713" height="125" rx="10" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4"/>
       <text x="150" y="623" text-anchor="start" font-size="17" font-weight="700" fill="#5b21b6">第 N+1 步训练继续</text>
       <rect x="151" y="630" width="178" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="240" y="657" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">前向传播</text>
       <rect x="377" y="630" width="178" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="466" y="657" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">反向传播</text>
       <rect x="601" y="630" width="216" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="709" y="657" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">优化器更新</text>
       <path d="M329 651H375" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-zh-train)"/>
       <path d="M555 651H599" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-zh-train)"/>
       <text x="150" y="705" text-anchor="start" font-size="15" fill="#5b21b6">若更新会改写快照引用的 CPU 状态，先等写盘完成。</text>
       <rect x="891" y="497" width="206" height="228" rx="10" fill="#fff7ed" stroke="#fb923c" stroke-width="1.5"/>
       <path d="M994 478V497" fill="none" stroke="#ea580c" stroke-width="2.3"/>
       <text x="994" y="527" text-anchor="middle" font-size="17" font-weight="700" fill="#9a3412">写入第 N 步</text>
       <g transform="translate(8 122)" fill="#ffedd5" stroke="#ea580c" stroke-width="2"><path d="M964 431v33c0 12 44 12 44 0v-33"/><ellipse cx="986" cy="431" rx="22" ry="8"/><path d="M964 442c0 11 44 11 44 0m-44 11c0 11 44 11 44 0" fill="none"/></g>
       <text x="994" y="624" text-anchor="middle" font-size="15" font-weight="700" fill="#9a3412">FSDP 后台线程</text>
       <text x="994" y="650" text-anchor="middle" font-size="14" fill="#9a3412">或</text>
       <text x="994" y="675" text-anchor="middle" font-size="15" font-weight="700" fill="#9a3412">Megatron 原生队列</text>
       <!-- Phase 4: Step N Commit -->
       <path d="M218 788H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="344" y="779" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M470 788H750" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="610" y="779" text-anchor="middle" font-size="15" font-weight="700" fill="#1e40af">poll_checkpoint()</text>
       <path d="M750 788H994" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-zh-call)"/>
       <text x="872" y="779" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M994 832H750" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-zh-reply)"/>
       <text x="872" y="823" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">True · 写入完成</text>
       <path d="M750 832H470" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-zh-reply)"/>
       <text x="610" y="823" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">全部 rank 成功</text>
       <rect x="131" y="853" width="646" height="44" rx="9" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.25"/>
       <text x="454" y="881" text-anchor="middle" font-size="16" font-weight="700" fill="#065f46">移除 .in_progress  →  第 N 步可恢复</text>
       <rect x="790" y="853" width="298" height="44" rx="9" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.25"/>
       <text x="939" y="881" text-anchor="middle" font-size="15" font-weight="700" fill="#b91c1c">写入失败则保留 .in_progress</text>
       <text x="610" y="930" text-anchor="middle" font-size="15" fill="#475569">若仍有写入，保留事务，下次轮询再检查。</text>
     </svg>
   </div>

接入 runner
-----------

需要实现的接口
~~~~~~~~~~~~~~

runner 决定何时保存、保存哪些内容。管理器跟踪写入进度，等所有组件写完后提交 checkpoint。

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - 接入位置
     - 要做的事
   * - 初始化
     - 创建管理器并指定保留数量。多机训练要用所有节点都能读写的目录。
   * - ``run()``
     - 每次更新后检查保存条件。正常结束或提前停止训练时，先调用 ``close()`` 再停止 worker。
   * - ``_maybe_save_checkpoint(save_model)``
     - 按保存计划和配置选择保存方式。
   * - ``_save_checkpoint(is_temporary)``
     - 在同一事务中保存本步各组 worker 的状态和附加文件。
   * - 恢复入口
     - 初始化 worker 后，先检查步目录，再从各自的子目录加载，最后恢复任务进度。
   * - ``_is_complete_checkpoint(path)``\ （可选）
     - 自动恢复需要额外文件时，用它筛选候选目录。把同一判断传给管理器的 ``is_complete_fn``\ ，清理旧目录时也会检查。

实现示例
~~~~~~~~

示例使用已初始化的 SFT actor 组，每次训练调用完成一次更新。构造 runner 时还要传入实验的 ``checkpoints`` 目录、训练配置和最大步数。示例关闭了验证。

.. code-block:: python

   from pathlib import Path

   from rlinf.utils.runner_utils import (
       CheckpointManager,
       check_progress,
       checkpoint_resume_step,
   )


   class ExampleRunner:
       def __init__(self, actor, root, cfg, max_steps):
           self.actor = actor
           self.root = Path(root)
           self.cfg = cfg
           self.max_steps = max_steps
           self.global_step = 0
           self._checkpoint_manager = CheckpointManager(
               max_ckpt_to_keep=cfg.runner.get("max_ckpt_to_keep"),
           )

       def _maybe_save_checkpoint(self, save_model):
           self._checkpoint_manager.poll()
           if save_model:
               self._save_checkpoint()
           elif self.cfg.runner.get("enable_per_step_save", False):
               self._save_checkpoint(is_temporary=True)

       def _save_checkpoint(self, is_temporary=False):
           path = self.root / f"global_step_{self.global_step}"
           with self._checkpoint_manager.begin_save(
               str(path), self.global_step, is_temporary=is_temporary
           ) as checkpoint:
               checkpoint.save_worker(self.actor, "actor")

       def resume(self, path):
           self.global_step = checkpoint_resume_step(str(path))
           self.actor.load_checkpoint(str(Path(path) / "actor")).wait()

       def run(self):
           while self.global_step < self.max_steps:
               self.actor.run_training().wait()
               self.global_step += 1
               _, save_model, _ = check_progress(
                   self.global_step, self.max_steps, val_check_interval=-1,
                   save_interval=self.cfg.runner.save_interval, limit_val_batches=0,
               )
               self._maybe_save_checkpoint(save_model)
           self._checkpoint_manager.close()

新训练直接调用 ``run()``\ 。续训时，先将选定的步目录传给 ``resume(path)``\ ，再调用 ``run()``\ 。

调用顺序
~~~~~~~~

1. 每步都调用 ``poll()``\ 。即使本步跳过保存，也能及时提交上一次写完的 checkpoint。
2. 如果 ``check_progress()`` 要求定期保存，就直接调用保存方法。其余步骤只在开启 ``runner.enable_per_step_save`` 后保存临时 checkpoint。
3. ``begin_save()`` 等上一次保存提交后，为本步创建 ``.in_progress`` 标记并返回事务。在代码块内至少调用一次 ``save_worker()``\ ，传入 worker 组和相对于步目录的子目录名。
4. 如果所有 rank 都同步写完，退出代码块时就提交。如果任一 rank 仍在写盘，管理器保留本次事务，等后台写入完成再提交。

协调多个组件
------------

在推理 PPO 的 ``_save_checkpoint()`` 中，用以下代码替换 ``with`` 块。runner 还需要访问 critic、部署信息和训练数据加载器。

.. code-block:: python

   import torch

   with self._checkpoint_manager.begin_save(
       str(path), self.global_step, is_temporary=is_temporary,
   ) as checkpoint:
       checkpoint.save_worker(self.actor, "actor")
       if self.critic is not None:
           if self.component_placement.is_collocated:
               self.actor.offload_weight_and_optimizer().wait()
           checkpoint.save_worker(self.critic, "critic")

       data_path = path / "data" / "data.pt"
       data_path.parent.mkdir(parents=True, exist_ok=True)
       torch.save(self.train_dataloader.state_dict(), data_path)

进入下一步训练前，runner 会把数据游标同步写入 ``data/data.pt``\ 。此时 actor 和 critic 可能还在后台写盘。

同卡部署时，先等 actor 生成快照，再按配置卸载状态，给 critic 腾出显存。

同步保存的组件也要在事务内等到写完。例如，SuperMimic 先等环境保存完毕，再写入 ``runner_state.json``\ 。

管理保存与恢复
--------------

管理器在 runner 进程中运行。一个管理器一次最多有一个待提交的异步 checkpoint。事务退出后用管理器跟踪进度。

.. list-table::
   :header-rows: 1
   :widths: 29 71

   * - 管理器接口
     - 语义
   * - ``has_pending``
     - 表示还有待提交的异步保存。后台可能已经写完，仍需由管理器确认。
   * - ``poll() -> bool``
     - 查询进度，不等后台写完。没有待提交的保存或已经提交时返回 ``True``\ 。
   * - ``wait() -> None``
     - 等待并提交，保留队列供下次使用。需要立即读取本步文件时调用。
   * - ``close() -> None``
     - 正常退出时等待写入，释放用过的异步队列。所有 worker 都成功才提交。
   * - ``abort() -> None``
     - 出错时等待队列结束并释放资源，放弃本步发布，保留未完成标记。

事务块、``poll()`` 或 ``wait()`` 抛出异常时，管理器会调用 ``abort()`` 清理队列，再把原异常继续向上抛出。

如果训练在其他阶段出错，尚未提交的 checkpoint 会保留 ``.in_progress`` 标记。若捕获异常后还要继续使用这批 worker，先调用 ``abort()`` 再恢复训练。

带有 ``.temporary`` 标记的 checkpoint 写完后同样可用于续训，直到下一次提交删掉步数更小的临时目录。定期提交还会按 ``max_ckpt_to_keep`` 清理多余的完整定期 checkpoint。如果保存时需要保留临时目录并跳过数量清理（如保存最优模型），向 ``begin_save()`` 传入 ``prune=False``\ 。

恢复时将整个 ``global_step_<N>`` 目录传给 ``checkpoint_resume_step()``\ ，它会解析步数并拒绝带有 ``.in_progress`` 或缺少 ``actor/`` 目录的路径，任务专用的其余文件由 runner 自行检查。

以推理 PPO 为例，恢复时按 actor、可选 critic 和数据加载器的顺序加载。

实现训练 worker
---------------

需要实现的接口
~~~~~~~~~~~~~~

传给事务的是整个训练 worker 组。表中列出每个 rank 的接口。继承训练后端的 worker 已有默认实现，只需按任务补充状态。

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - worker 接口
     - 调用约定
   * - ``save_checkpoint(...) -> bool``
     - 接收保存目录、步数和关键字参数 ``is_temporary``\ 。快照准备好后返回，仍有后台写入时返回 ``True``\ ，已写完时返回 ``False``\ 。
   * - ``poll_checkpoint() -> bool``
     - 写完时返回 ``True``\ ，未写完时返回 ``False``\ 。
   * - ``wait_checkpoint() -> None``
     - 等待本地写入完成，保留队列。
   * - ``close_checkpoint() -> None``
     - 等待写入完成并释放资源。
   * - ``load_checkpoint(load_path)``
     - 从本组的子目录恢复模型和训练状态。runner 等待整个组加载完成。

保存和轮询时，每个 rank 都要返回明确的布尔值。写入失败时直接抛出异常；返回 ``False`` 只表示状态（``save_checkpoint`` 中表示已写完，``poll_checkpoint`` 中表示仍在写入），并不表示失败。

实现示例
~~~~~~~~

假设 Megatron worker 各 rank 的数据游标相同，且都已初始化 ``self.cursor`` 张量。把下面的 mixin 放在训练 worker 的基类列表最前面。由 rank 0 同步写一份游标，所有 rank 在恢复时读取。

.. code-block:: python

   from pathlib import Path

   import torch


   class MegatronCursor:
       def save_checkpoint(self, save_path: str, step: int, is_temporary: bool = False) -> bool:
           pending = super().save_checkpoint(save_path, step, is_temporary=is_temporary)
           if self._rank == 0:
               torch.save(self.cursor, Path(save_path) / "cursor.pt")
           return pending

       def load_checkpoint(self, load_path: str) -> None:
           super().load_checkpoint(load_path)
           path = Path(load_path) / "cursor.pt"
           self.cursor.copy_(torch.load(path, map_location="cpu", weights_only=True))

调用顺序
~~~~~~~~

1. 事务调用 worker 组的保存方法，等待远程调用返回各 rank 的布尔值。此时后台写盘可能仍在继续。
2. 扩展 worker 时要保留父类的返回值。只要一个 rank 返回有待完成的写入，管理器就跟踪整组，直到所有 rank 都写完。
3. 恢复时先调用父类加载训练状态，再从同一目录恢复游标。

为 FSDP worker 添加状态
-----------------------

需要实现的接口
~~~~~~~~~~~~~~

只训练一个主模型时，沿用默认实现。需要保存其他状态时，按需覆盖下列方法。

.. list-table::
   :header-rows: 1
   :widths: 29 34 37

   * - 要保存的内容
     - 扩展接口
     - 恢复方式
   * - 主模型及其优化器、学习率调度器
     - 沿用默认实现
     - 框架恢复训练状态和已启用的 EMA
   * - 多个模型或多组优化器
     - ``get_checkpoint_components()``
     - 框架按同一份组件列表逐个加载
   * - 计数器、数据游标等额外状态字典
     - ``get_checkpoint_state(step)``\ （支持异步）
     - 在 ``load_checkpoint_state(load_path)`` 中读取
   * - 回放缓冲区等自定义格式资源
     - ``save_checkpoint_assets(save_path)``\ （同步写入）
     - 在同一个加载接口中恢复

实现示例
~~~~~~~~

这里的 critic 归 actor 管理，有自己的优化器，不使用学习率调度器。它的相对路径 ``critic`` 对应步目录下的 ``actor/critic/``\ 。

每个 rank 还用一个 CPU 标量张量记录下一条样本的位置。将以下代码保存到 ``policy_state.py``\ 。

.. code-block:: python

   from pathlib import Path

   import torch
   from rlinf.hybrid_engines.fsdp.strategy.checkpoint import ModelCheckpoint


   class PolicyState:
       def get_checkpoint_components(self) -> list[ModelCheckpoint]:
           return [
               ModelCheckpoint(".", self.model, self.optimizer, self.lr_scheduler),
               ModelCheckpoint(
                   "critic", self.critic, self.critic_optimizer, [],
                   export_full_weights=False,
               ),
           ]

       def get_checkpoint_state(self, step: int) -> dict[str, dict]:
           return {f"cursor_{self._rank}.pt": {"step": step, "cursor": self.cursor}}

       def load_checkpoint_state(self, load_path: str) -> None:
           path = Path(load_path) / f"cursor_{self._rank}.pt"
           state = torch.load(path, map_location="cpu", weights_only=True)
           self.cursor.copy_(state["cursor"])

将这个 mixin 放在训练 worker 基类列表中的 ``EmbodiedFSDPActor`` 前面，也可以直接把三个方法写到 worker 中。

每个 ``ModelCheckpoint`` 依次指定路径、模型、优化器和学习率调度器。没有优化器或调度器就传空列表。默认格式为 ``dcp``\ 。如果恢复时保持相同的分片布局，也可以设置 ``checkpoint_format="local_shard"``\ ，让各 rank 分别存文件。\ ``export_full_weights=False`` 只关闭完整权重导出，仍会为 critic 保存训练分片。

调用顺序
~~~~~~~~

1. 所有 rank 必须按相同顺序返回组件，且每个组件的相对路径互不重复、每步保持一致。主模型使用 ``"."``\ ，沿用管理器的 offload 策略和 EMA 设置。覆盖该方法会替换整个组件列表，若要保留主模型，可以在 ``super().get_checkpoint_components()`` 的返回值后追加新组件。
2. 保存各组件后，框架会将 ``get_checkpoint_state(step)`` 返回的 ``{relative_filename: state_dict}`` 快照到 CPU 并通过 ``torch.save`` 写入（开启 ``async_save`` 时在后台异步写盘）。每个 rank 写入各自的游标文件；若写入共享文件，只由一个 rank 返回对应条目，但涉及集合通信时所有 rank 仍需参与。
3. 随后框架同步调用 ``save_checkpoint_assets(save_path)``\ ，并在 ``save_checkpoint()`` 返回前完成自定义格式文件（如回放缓冲区或 JSON 文件）的写入，写入失败直接抛出异常。
4. 恢复时，框架先加载所有组件和主模型的 EMA，再调用 ``load_checkpoint_state(load_path)``\ 。本示例要求每个 rank 都能读到各自的游标文件。

多优化器的例子见 ``rlinf/workers/actor/fsdp_sac_policy_worker.py``\ 。要把多个网络分别存到不同目录，可参考 ``rlinf/workers/actor/fsdp_iql_policy_worker.py``\ 。

后端如何保护快照
----------------

FSDP 和 Megatron 的异步任务都继承 ``CheckpointTask``\ （``rlinf/utils/checkpoint.py``\ ）。worker 的轮询、等待和关闭操作直接委托给任务的 ``poll()``\ 、``wait()`` 和 ``close()``\ ，基类会记录后台写盘异常，并在后续轮询和等待时再次抛出。

接入新后端时，提交异步写入后将 ``pending`` 设为 ``True``\ ，并实现 ``_drain(blocking)`` 返回队列是否已清空（阻塞等待成功时必须返回 ``True``\ ）。释放资源写在 ``_release()`` 中，即使等待阶段出错也会执行清理。

后台写盘期间可以继续前向和反向传播；若后台仍在读取 CPU 优化器张量，后端会在 ``optimizer.step()`` 前自动等待写盘完成。请在 FSDP worker 中声明全部优化器，并在 Megatron 中通过 ``optimizer_step()`` 执行优化器更新。

.. warning::

   如果要在常规优化器更新入口之外原地修改快照可能引用的状态，请先调用 ``self.wait_checkpoint()``\ 。

在 CPU 上验证游标恢复
---------------------

在已安装 RLinf 的环境中，进入 ``policy_state.py`` 所在目录，运行以下命令。程序会先保存游标，再将它清零，最后从文件中恢复。

.. code-block:: bash

   python - <<'PY'
   from pathlib import Path
   from tempfile import TemporaryDirectory

   import torch
   from policy_state import PolicyState

   worker = PolicyState()
   worker._rank = 0
   worker.cursor = torch.tensor(17)
   with TemporaryDirectory() as root:
       for name, state in worker.get_checkpoint_state(50).items():
           torch.save(state, Path(root) / name)
       worker.cursor.zero_()
       worker.load_checkpoint_state(root)
       assert worker.cursor.item() == 17
       print(worker.cursor.item())
   PY

预期输出如下。

.. code-block:: text

   17

恢复训练后，确认主模型和 critic 的优化器步数与保存时一致，各 rank 都从预期的下一条样本开始读取。
