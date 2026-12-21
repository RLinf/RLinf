具身 SFT 模型（FSDP）
=====================

将 PyTorch 或 Hugging Face Transformers 模型、自定义 dataloader、自定义 Loss 或多数据集联合训练接入 RLinf 的 FSDP 监督微调（SFT）流水线。接入后，``SFTRunner`` 统一负责训练、评估、早停和断点续训。

接入速览
--------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 项目
     - 说明
   * - 新增或修改的文件
     - 扩展模块（仓内放 ``rlinf/data/sft/``、``rlinf/algorithms/sft/`` 或 ``rlinf/models/__init__.py``，仓外通过 ``RLINF_EXT_MODULE`` 加载）以及 ``examples/sft/config/<config_name>.yaml``
   * - 注册式扩展点
     - ``register_model``、``register_sft_dataloader``\ （``rlinf.data.sft``\ ）与 ``register_sft_loss``\ （``rlinf.algorithms.sft``\ ）；外部包注册见 :ref:`out-of-tree-extensions`
   * - 子类扩展点（可选）
     - 继承 ``FSDPSftWorker`` 并实现 ``build_dataloader``、``get_train_model_output`` 与 ``get_eval_model_output``
   * - 本地 CPU 验证
     - ``verify_sft_extension``\ （注册式流程）或独立 worker 脚本
   * - 启动命令
     - ``rlinf train <config_name>``

SFT 训练与评估方式
------------------

按数据形态和训练目标选择对应的 SFT 用法。下面各种方式共用同一套 ``SFTRunner`` 调度、FSDP 引擎和断点续训机制。

.. list-table::
   :header-rows: 1
   :widths: 20 26 30 24

   * - 使用方式
     - 适用场景
     - 核心配置项
     - 扩展方式
   * - 单数据集 SFT
     - 单个数据集，复用内置 VLA/WAM/VLM 模型及原生 Loss
     - ``data.train_data_paths``，可选 ``data.val_data_paths``
     - 内置 loader（无需自定义代码）
   * - 同构样本混合
     - 多个数据集格式与 Loss 相同，在单个 dataloader 内按样本级权重混合
     - ``data.train_data_paths`` 权重列表
     - 内置混合 loader 或 ``WeightedMixtureDataset``
   * - 单数据集自定义 Dataloader 或 Loss
     - 替换单个数据集的读取或 Loss 逻辑，无需新增 worker 子类
     - ``data.train_data_paths``、``data.sft_dataloader``、``actor.sft_loss``、``actor.sft_loss_config``、``actor.sft_forward_mode``
     - ``@register_sft_dataloader``、``@register_sft_loss``
   * - 多数据集联合训练（``quota``\ ）
     - 异构数据集（如动作 + VQA），每步固定各路 micro-batch 配额
     - ``data.batch_schedule: quota``、``data.train_datasets.<name>`` 配置 ``micro_batches_per_step`` 与 ``loss_weight``
     - ``@register_sft_dataloader``、``@register_sft_loss``
   * - 多数据集联合训练（``weighted``\ ）
     - 异构数据集按权重为每个 micro-batch 采样，各 DP rank 同步一致
     - ``data.batch_schedule: weighted``、``data.train_datasets.<name>`` 配置 ``weight`` 与 ``loss_weight``
     - ``@register_sft_dataloader``、``@register_sft_loss``
   * - 多基准评估与早停
     - 可与上述任意训练方式组合；同时评估多个命名验证集（支持独立 loader 与 Loss），按任意指标触发早停
     - ``data.eval_datasets.<name>``、``runner.val_check_interval``、``runner.early_stopping``
     - ``@register_sft_dataloader``、``@register_sft_loss``\ （读取 ``ctx.is_eval``\ ）
   * - 自定义 SFT Worker 子类
     - 需要完全接管 dataloader 生命周期、自定义评估循环或特殊 checkpoint 格式
     - ``actor.model.model_type``、``data.train_data_paths``、``data.val_data_paths`` 以及自定义入口脚本（参考 ``examples/sft/train_vla_sft.py``\ ）
     - 继承 ``FSDPSftWorker``

``data.train_datasets.<name>`` 与 ``data.eval_datasets.<name>`` 下的每条配置支持以下字段。多数据集训练时各路指标按 ``<name>/<metric>`` 上报并记录加权汇总 ``loss``；多数据集评估指标按 ``eval/<name>/<metric>`` 上报。

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 字段
     - 说明
   * - ``dataloader``
     - 已注册的 dataloader 名称。未填写时依次回退到 ``data.sft_dataloader`` 与 ``actor.model.model_type``。
   * - ``data_paths``
     - 传给 dataloader 构建函数的数据路径、路径列表或带权混合列表。
   * - ``dataloader_config``
     - 传给构建函数 ``dataloader_cfg`` 参数的字典；注册时指定 ``config_cls`` 会自动校验字段和拼写。
   * - ``micro_batches_per_step``
     - 仅训练生效（``quota`` 模式）。每个优化步抽取的 micro-batch 数，各路之和须等于 ``gradient_accumulation``。
   * - ``weight``
     - 仅训练生效（``weighted`` 模式）。按 micro-batch 采样时使用的正权重。
   * - ``forward_mode``
     - 传入 ``SftStepContext.forward_mode`` 的前向模式（如 ``sft`` 或自定义字符串），默认 ``sft``。
   * - ``loss``
     - 已注册的 Loss 名称。未填写时依次回退到 ``actor.sft_loss`` 与 ``model_native``。
   * - ``loss_weight``
     - 仅训练生效。该路 Loss 的非负权重系数，默认 ``1.0``。
   * - ``loss_config``
     - 传入 ``SftStepContext.loss_config`` 的参数字典；Loss 注册时指定 ``config_cls`` 会自动校验。

.. note::

   在 YAML 中设置 ``actor.optim.lr_multipliers``\ （参数名子串到倍率的映射），即可为不同模块配置独立学习率。规则按首次命中生效，YAML 配置的规则优先于 ``model.lr_multipliers`` 匹配。

1. 注册模型构建函数
-------------------

使用 ``register_model`` 注册模型构建函数后，``SupportedModel`` 配置校验与模型加载都会自动识别你的 ``model_type``。

下面的最小文本分类模型用来替代 Hugging Face 的 ``AutoModelForCausalLM`` 或 VLA 主干网络，不依赖外部权重即可运行：

.. code-block:: python

   import torch
   import torch.nn as nn
   import torch.nn.functional as F

   from rlinf.models import register_model


   class TinySFTModel(nn.Module):
       def __init__(self, vocab_size: int, hidden_dim: int, num_classes: int):
           super().__init__()
           self.embedding = nn.Embedding(vocab_size, hidden_dim)
           self.head = nn.Linear(hidden_dim, num_classes)

       def forward(
           self,
           input_ids: torch.Tensor,
           attention_mask: torch.Tensor,
           labels: torch.Tensor | None = None,
       ) -> dict[str, torch.Tensor]:
           mask = attention_mask.unsqueeze(-1).to(dtype=self.embedding.weight.dtype)
           pooled = (self.embedding(input_ids) * mask).sum(dim=1) / mask.sum(
               dim=1
           ).clamp_min(1.0)
           logits = self.head(pooled)
           outputs = {"logits": logits}
           if labels is not None:
               outputs["loss"] = F.cross_entropy(logits, labels)
           return outputs


   def build_my_model(cfg, torch_dtype):
       return TinySFTModel(
           vocab_size=cfg.vocab_size,
           hidden_dim=cfg.hidden_dim,
           num_classes=cfg.num_classes,
       ).to(dtype=torch_dtype)


   def register():
       register_model("my_new_model", build_my_model, category="sft")

接入 Hugging Face 模型时，在 ``build_my_model`` 中调用 ``AutoModelForCausalLM.from_pretrained(cfg.model_path, torch_dtype=torch_dtype, trust_remote_code=cfg.get("trust_remote_code", False))`` 即可。按代码存放位置选择注册方式：

.. tab-set::

   .. tab-item:: 主仓库内注册（In-Tree）
      :sync: ext-in-tree

      在 ``rlinf/models/__init__.py`` 中添加 ``register_model("my_new_model", build_my_model, category="sft")``，所有 worker 导入时自动生效。

   .. tab-item:: 外部仓库注册（Out-of-Tree）
      :sync: ext-out-of-tree

      在自己的包中（例如 ``my_pkg/rlinf_ext.py``\ ）保留上面的 ``register()`` 函数，并在启动前导出 ``RLINF_EXT_MODULE``，每个 Ray worker 和独立 checkpoint 转换工具都会自动加载注册逻辑（详见 :ref:`out-of-tree-extensions`\ ）：

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

2. 注册 Dataloader 与 Loss
--------------------------

使用 ``@register_sft_dataloader`` 和 ``@register_sft_loss`` 注册数据读取与 Loss 计算，无需继承基础 worker 即可扩展单路训练或多数据集联合训练。注册时通过 ``config_cls`` 传入带可选 ``validate()`` 方法的 dataclass，启动校验会自动拦截非法键名和拼写错误。

.. code-block:: python

   from dataclasses import dataclass

   import torch
   import torch.nn.functional as F
   from torch.utils.data import DataLoader, Dataset, DistributedSampler

   from rlinf.algorithms.sft import SftLossOutput, register_sft_loss
   from rlinf.data.sft import register_sft_dataloader


   @dataclass
   class VqaLossConfig:
       label_smoothing: float = 0.0

       def validate(self) -> None:
           if not (0.0 <= self.label_smoothing < 1.0):
               raise ValueError(f"Expected 0 <= label_smoothing < 1, got {self.label_smoothing}.")


   class DummyVqaDataset(Dataset):
       def __len__(self) -> int:
           return 16

       def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
           return {
               "input_ids": torch.tensor([1, 2, 3, 0], dtype=torch.long),
               "attention_mask": torch.tensor([1, 1, 1, 0], dtype=torch.long),
               "labels": torch.tensor(idx % 2, dtype=torch.long),
           }


   @register_sft_dataloader("my_vqa_loader")
   def build_vqa_loader(cfg, world_size, rank, data_paths, eval_dataset=False, dataloader_cfg=None):
       del data_paths, dataloader_cfg
       dataset = DummyVqaDataset()
       batch_size = int(
           cfg.actor.get("eval_batch_size", cfg.actor.micro_batch_size)
           if eval_dataset
           else cfg.actor.micro_batch_size
       )
       sampler = DistributedSampler(
           dataset,
           num_replicas=world_size,
           rank=rank,
           shuffle=not eval_dataset,
           seed=int(cfg.actor.get("seed", 42)),
           drop_last=not eval_dataset,
       )
       loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=not eval_dataset)
       return loader, {"num_samples": len(dataset)}


   @register_sft_loss("my_vqa_ce", config_cls=VqaLossConfig)
   def vqa_ce_loss(model, batch, ctx, cfg) -> SftLossOutput:
       del cfg
       smoothing = float(ctx.loss_config.get("label_smoothing", 0.0))
       with ctx.amp_context:
           out = model(
               input_ids=batch["input_ids"].to(ctx.device),
               attention_mask=batch["attention_mask"].to(ctx.device),
           )
           loss = F.cross_entropy(out["logits"], batch["labels"].to(ctx.device), label_smoothing=smoothing)
       preds = out["logits"].argmax(dim=-1)
       acc = float((preds == batch["labels"].to(ctx.device)).float().mean().item())
       return SftLossOutput(
           loss=loss,
           metrics={"loss": float(loss.detach().item()), "accuracy": acc},
       )

在 Hydra YAML 中通过 ``data.train_datasets`` 与 ``data.eval_datasets`` 组合多路训练和评估。下面的示例将内置 OpenPI 动作数据与上面注册的 VQA 数据和 Loss 联合训练：

.. code-block:: yaml

   runner:
     task_type: sft
     max_steps: 1000
     val_check_interval: 200
     save_interval: 500
     early_stopping:
       enabled: true
       monitor: eval/vqa_val/accuracy
       mode: max
       patience: 3

   actor:
     training_backend: fsdp
     micro_batch_size: 2
     eval_batch_size: 2
     global_batch_size: 8
     optim:
       lr: 1.0e-4
       lr_multipliers:
         head: 2.0
     model:
       model_type: openpi
       model_path: /path/to/openpi-checkpoint
       precision: fp32
       is_lora: False

   data:
     batch_schedule: quota
     train_datasets:
       action:
         dataloader: openpi
         data_paths: /path/to/action_data
         micro_batches_per_step: 3
         loss: model_native
         loss_weight: 1.0
       vqa:
         dataloader: my_vqa_loader
         data_paths: /path/to/vqa_data
         micro_batches_per_step: 1
         loss: my_vqa_ce
         loss_weight: 0.25
         loss_config:
           label_smoothing: 0.05
     eval_datasets:
       vqa_val:
         dataloader: my_vqa_loader
         data_paths: /path/to/vqa_val
         loss: my_vqa_ce

使用标准命令启动训练（外部包注册先导出 ``RLINF_EXT_MODULE``\ ）：

.. code-block:: bash

   rlinf train <config_name>

训练过程中，SFT worker 自动管理各数据集的 epoch 轮转、梯度缩放（``quota`` 模式按 ``loss_weight / micro_batches_per_step``，``weighted`` 模式按 ``loss_weight / gradient_accumulation``\ ）以及统一的 dataloader 与 RNG 断点保存。

评估阶段，若 worker 未重写 ``get_eval_model_output``，``FSDPSftWorker`` 会在 ``torch.no_grad()`` 下以 ``ctx.is_eval=True`` 直接调用各路注册的 Loss。

3. 自定义 SFT Worker 子类（可选）
---------------------------------

如果业务需要完全接管数据生命周期或定制评估循环，可以在 ``rlinf/workers/sft/<name>_sft_worker.py``\ （或外部模块）中继承 ``FSDPSftWorker``，补齐三个方法：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 方法
     - 职责
   * - ``build_dataloader(self, data_paths, eval_dataset=False)``
     - 构建训练或验证 dataloader，返回 ``(data_loader, data_config)``。评估阶段保持 ``drop_last=False``，避免验证集样本少于单步 batch 时被丢弃。
   * - ``get_train_model_output(self, batch)``
     - 将张量移到 ``self.device``，在 ``self.amp_context`` 下前向计算，返回 ``(loss, step_metrics)`` 或 ``SftLossOutput``。
   * - ``get_eval_model_output(self, batch)``
     - 在 ``torch.no_grad()`` 下推理，支持返回 ``SftEvalOutput``、指标字典或预测正确的样本数（整数）。不做在线评估的任务将 ``runner.val_check_interval`` 设为 ``-1``。

实现数据集和 ``FSDPSftWorker`` 子类：

.. code-block:: python

   import json
   from typing import Any

   import torch
   from omegaconf import DictConfig
   from torch.utils.data import DataLoader, Dataset, DistributedSampler

   from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


   class TinySFTDataset(Dataset):
       def __init__(self, data_path: str):
           with open(data_path, encoding="utf-8") as f:
               self.samples = [json.loads(line) for line in f if line.strip()]

       def __len__(self) -> int:
           return len(self.samples)

       def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
           sample = self.samples[idx]
           return {
               "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
               "attention_mask": torch.tensor(sample["attention_mask"], dtype=torch.long),
               "labels": torch.tensor(sample["label"], dtype=torch.long),
           }


   class TinySFTWorker(FSDPSftWorker):
       def __init__(self, cfg: DictConfig):
           super().__init__(cfg)

       def build_dataloader(self, data_paths: str, eval_dataset: bool = False):
           dataset = TinySFTDataset(data_paths)
           batch_size = self.eval_batch_size if eval_dataset else self.micro_batch_size
           sampler = None
           if torch.distributed.is_available() and torch.distributed.is_initialized():
               sampler = DistributedSampler(
                   dataset,
                   num_replicas=self._world_size,
                   rank=self._rank,
                   shuffle=not eval_dataset,
                   drop_last=not eval_dataset,
               )
           loader = DataLoader(
               dataset,
               batch_size=batch_size,
               sampler=sampler,
               shuffle=(sampler is None and not eval_dataset),
               drop_last=not eval_dataset,
           )
           return loader, {"num_samples": len(dataset)}

       def get_train_model_output(
           self, batch: dict[str, Any]
       ) -> tuple[torch.Tensor, dict[str, Any]]:
           with self.amp_context:
               outputs = self.model(
                   input_ids=batch["input_ids"].to(self.device),
                   attention_mask=batch["attention_mask"].to(self.device),
                   labels=batch["labels"].to(self.device),
               )
           loss = outputs["loss"]
           return loss, {"loss": loss.detach().item()}

       def get_eval_model_output(self, batch: dict[str, Any]) -> int:
           with torch.no_grad():
               outputs = self.model(
                   input_ids=batch["input_ids"].to(self.device),
                   attention_mask=batch["attention_mask"].to(self.device),
               )
           preds = outputs["logits"].argmax(dim=-1)
           return int((preds == batch["labels"].to(self.device)).sum().item())

启动后，``SFTRunner`` 先构建 worker 与数据加载器，每步读取 ``gradient_accumulation`` 个 micro-batch 调用 ``get_train_model_output``，并在每个 ``runner.val_check_interval`` 调用 ``get_eval_model_output``。

独立 worker 子类需仿照 ``examples/sft/train_vla_sft.py`` 在入口脚本中拉起（将 ``create_group`` 中的 ``FSDPVlaSftWorker`` 替换为自定义子类），并在 ``examples/sft/config/<config_name>.yaml`` 中编写对应配置：

.. code-block:: yaml

   runner:
     task_type: sft
     max_epochs: 5
     val_check_interval: 1
     save_interval: -1

   actor:
     training_backend: fsdp
     micro_batch_size: 2
     eval_batch_size: 2
     global_batch_size: 8
     model:
       model_type: my_new_model
       vocab_size: 32
       hidden_dim: 16
       num_classes: 2
       precision: fp32
       is_lora: False

   data:
     train_data_paths: /path/to/train.jsonl
     val_data_paths: /path/to/val.jsonl

4. 在本地 CPU 上验证
--------------------

占用 GPU 或启动 Ray 前，先在本地 CPU 上验证模型注册、配置校验、反向梯度和断点续训一致性：

.. tab-set::

   .. tab-item:: 注册式 Dataloader 与 Loss

      调用 ``verify_sft_extension`` 校验 YAML 配置 schema、在模型深拷贝上检查梯度无 NaN/Inf，并验证步间断点续训的 batch 一致性：

      .. code-block:: python

         import torch
         from omegaconf import OmegaConf

         from rlinf.models import get_model
         from rlinf.workers.sft import verify_sft_extension

         register()
         torch.manual_seed(0)

         cfg = OmegaConf.create(
             {
                 "runner": {"max_epochs": -1, "max_steps": 10},
                 "actor": {
                     "micro_batch_size": 2,
                     "global_batch_size": 4,
                     "seed": 42,
                     "model": {
                         "model_type": "my_new_model",
                         "vocab_size": 32,
                         "hidden_dim": 16,
                         "num_classes": 2,
                         "precision": "fp32",
                         "is_lora": False,
                         "load_to_device": False,
                     },
                 },
                 "data": {
                     "batch_schedule": "quota",
                     "train_datasets": {
                         "vqa": {
                             "dataloader": "my_vqa_loader",
                             "micro_batches_per_step": 2,
                             "loss": "my_vqa_ce",
                             "loss_config": {"label_smoothing": 0.05},
                         }
                     },
                 },
             }
         )

         model = get_model(cfg.actor.model)
         report = verify_sft_extension(cfg=cfg, model=model, steps=2)
         print(report)

      预期输出（具体 Loss 取决于权重初始化）：

      .. code-block:: text

         {'steps': [{'vqa/loss': 0.7315587997436523}, {'vqa/loss': 0.8571580350399017}], 'resume_verified': True}

   .. tab-item:: 自定义 Worker 子类

      直接在 CPU 上验证自定义 worker 子类的组批、反向传播和评估统计：

      .. code-block:: python

         import json
         import tempfile
         from contextlib import nullcontext
         from pathlib import Path

         import torch
         from omegaconf import OmegaConf

         from rlinf.models import get_model

         register()

         with tempfile.TemporaryDirectory() as tmpdir:
             data_file = Path(tmpdir) / "samples.jsonl"
             records = [
                 {"input_ids": [1, 2, 3, 0], "attention_mask": [1, 1, 1, 0], "label": i % 2}
                 for i in range(8)
             ]
             data_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

             cfg = OmegaConf.create(
                 {
                     "actor": {
                         "micro_batch_size": 2,
                         "eval_batch_size": 2,
                         "model": {
                             "model_type": "my_new_model",
                             "vocab_size": 32,
                             "hidden_dim": 16,
                             "num_classes": 2,
                             "precision": "fp32",
                             "is_lora": False,
                             "load_to_device": False,
                         },
                     }
                 }
             )

             worker = TinySFTWorker.__new__(TinySFTWorker)
             worker.cfg = cfg
             worker.device = torch.device("cpu")
             worker.micro_batch_size = cfg.actor.micro_batch_size
             worker.eval_batch_size = cfg.actor.eval_batch_size
             worker.amp_context = nullcontext()
             worker.model = get_model(cfg.actor.model)

             train_loader, train_meta = worker.build_dataloader(str(data_file), eval_dataset=False)
             eval_loader, eval_meta = worker.build_dataloader(str(data_file), eval_dataset=True)

             train_batch = next(iter(train_loader))
             loss, step_metrics = worker.get_train_model_output(train_batch)
             loss.backward()
             assert worker.model.head.weight.grad is not None

             correct = sum(worker.get_eval_model_output(batch) for batch in eval_loader)
             eval_accuracy = correct / eval_meta["num_samples"]
             print(
                 f"SFT check passed: samples={train_meta['num_samples']}, "
                 f"loss={step_metrics['loss']:.4f}, eval_accuracy={eval_accuracy:.2f}"
             )

      预期输出（具体 Loss 取决于权重初始化）：

      .. code-block:: text

         SFT check passed: samples=8, loss=0.8288, eval_accuracy=0.50

常见问题排查
------------

- ``get_train_model_output`` 或自定义 Loss 报 ``KeyError``：检查数据集或 ``collate_fn`` 是否输出了训练步骤读取的全部字段。
- ``Expected all tensors to be on the same device``：对 ``batch`` 中的所有张量调用 ``.to(ctx.device)``\ （或 ``.to(self.device)``\ ）。
- ``global_batch_size is not divisible by micro_batch_size * world_size``：将 ``actor.global_batch_size`` 设为 ``actor.micro_batch_size * world_size`` 的整数倍。
- ``sum(micro_batches_per_step) must equal gradient_accumulation``：在 ``quota`` 模式下调整各路配额之和以匹配 ``gradient_accumulation``，或将 ``data.batch_schedule`` 切换为 ``weighted``。
- ``Configure either data.train_data_paths or data.train_datasets, not both``：使用 ``data.train_datasets`` 时移除 ``data.train_data_paths``。
- ``eval_accuracy`` 异常偏低：检查答案提取逻辑并确认 ``actor.eval_batch_size`` 与评估 loader 一致，或在 ``drop_last=False`` 时返回带 ``sample_count`` 的 ``SftEvalOutput``。
- 断点续训后样本重复或跳过：使用 ``StatefulDataLoader`` 或 ``data.train_datasets``，worker 会自动保存并恢复各 rank 的 dataloader 与 RNG 状态（``data.pt`` 与 ``rng.pt``\ ）。
