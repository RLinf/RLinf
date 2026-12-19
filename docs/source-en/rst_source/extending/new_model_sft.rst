Embodied SFT Model (FSDP)
=========================

Plug a PyTorch or Hugging Face Transformers model, custom dataloader, custom loss, or multi-dataset co-training workflow into RLinf's FSDP supervised fine-tuning (SFT) pipeline. ``SFTRunner`` handles training, evaluation, early stopping, and checkpoint resume.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Item
     - Details
   * - Files to create/edit
     - Extension module (in-tree under ``rlinf/data/sft/``, ``rlinf/algorithms/sft/``, or ``rlinf/models/__init__.py``, or external via ``RLINF_EXT_MODULE``) and ``examples/sft/config/<config_name>.yaml``
   * - Registration extension points
     - ``register_model``, ``register_sft_dataloader`` (``rlinf.data.sft``), and ``register_sft_loss`` (``rlinf.algorithms.sft``); external packages see :ref:`out-of-tree-extensions`
   * - Subclass extension point (optional)
     - ``FSDPSftWorker`` (``build_dataloader``, ``get_train_model_output``, and ``get_eval_model_output``)
   * - Local CPU check
     - ``verify_sft_extension`` (registered workflows) or standalone worker script
   * - Launch command
     - ``rlinf train <config_name>``

SFT Training and Evaluation Modes
---------------------------------

Choose the SFT workflow that matches your data layout and training objective. Every mode below shares the same ``SFTRunner`` loop, FSDP engine, and checkpointing.

.. list-table::
   :header-rows: 1
   :widths: 20 26 30 24

   * - Mode
     - When to Use
     - Key Config
     - Extension Point
   * - Single-dataset SFT
     - One dataset with a built-in VLA/WAM/VLM model and its native loss
     - ``data.train_data_paths``, optional ``data.val_data_paths``
     - Built-in loader (no custom code)
   * - Homogeneous sample mixture
     - Multiple datasets sharing one batch schema and one loss (mixed at sample level inside one dataloader)
     - ``data.train_data_paths`` weighted list
     - Built-in mixture loader or ``WeightedMixtureDataset``
   * - Single-dataset custom dataloader or loss
     - Replace the dataloader or loss on one dataset without writing a worker subclass
     - ``data.train_data_paths``, ``data.sft_dataloader``, ``actor.sft_loss``, ``actor.sft_loss_config``, ``actor.sft_forward_mode``
     - ``@register_sft_dataloader``, ``@register_sft_loss``
   * - Multi-dataset co-training (``quota``)
     - Heterogeneous datasets (for example action + VQA) with exact micro-batch counts per step
     - ``data.batch_schedule: quota``, ``data.train_datasets.<name>`` with ``micro_batches_per_step`` and ``loss_weight``
     - ``@register_sft_dataloader``, ``@register_sft_loss``
   * - Multi-dataset co-training (``weighted``)
     - Heterogeneous datasets sampled per micro-batch by weight, synchronized across DP ranks
     - ``data.batch_schedule: weighted``, ``data.train_datasets.<name>`` with ``weight`` and ``loss_weight``
     - ``@register_sft_dataloader``, ``@register_sft_loss``
   * - Multi-benchmark evaluation and early stopping
     - Composes with any training mode above; evaluate on named validation datasets with independent loaders or losses and stop early on any metric
     - ``data.eval_datasets.<name>``, ``runner.val_check_interval``, ``runner.early_stopping``
     - ``@register_sft_dataloader``, ``@register_sft_loss`` (reads ``ctx.is_eval``)
   * - Custom SFT worker subclass
     - Full control over dataloader lifecycle, bespoke evaluation loop, or custom checkpoint layout
     - ``actor.model.model_type``, ``data.train_data_paths``, ``data.val_data_paths``, plus a custom entry script (like ``examples/sft/train_vla_sft.py``)
     - Subclass ``FSDPSftWorker``

Each entry under ``data.train_datasets.<name>`` and ``data.eval_datasets.<name>`` accepts the keys below. Multi-dataset training logs ``<name>/<metric>`` plus weighted aggregate ``loss``; multi-dataset evaluation logs ``eval/<name>/<metric>``.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Entry Key
     - Meaning
   * - ``dataloader``
     - Registered dataloader name. Falls back to ``data.sft_dataloader``, then ``actor.model.model_type``.
   * - ``data_paths``
     - Path, path list, or weighted mixture list forwarded to the dataloader builder.
   * - ``dataloader_config``
     - Mapping passed as ``dataloader_cfg`` to the builder and validated against ``config_cls`` when provided.
   * - ``micro_batches_per_step``
     - Training only (``quota`` mode). Exact micro-batches drawn per optimizer step; the sum across entries must equal ``gradient_accumulation``.
   * - ``weight``
     - Training only (``weighted`` mode). Positive sampling weight for per-micro-batch selection.
   * - ``forward_mode``
     - Forward branch passed to ``SftStepContext.forward_mode`` (for example ``sft`` or a custom string mode). Defaults to ``sft``.
   * - ``loss``
     - Registered loss name. Falls back to ``actor.sft_loss``, then ``model_native``.
   * - ``loss_weight``
     - Training only. Non-negative scalar multiplier applied to this dataset's loss. Defaults to ``1.0``.
   * - ``loss_config``
     - Mapping passed via ``SftStepContext.loss_config`` and validated against the loss's ``config_cls`` when provided.

.. note::

   Set ``actor.optim.lr_multipliers`` (substring pattern to multiplier mapping) to scale learning rates per module during SFT. Matching uses first-match order, and YAML patterns are checked before ``model.lr_multipliers``.

1. Register the Model Builder
-----------------------------

Register a model builder with ``register_model`` so ``SupportedModel`` validation and model loading both resolve your ``model_type``.

The minimal sequence classifier below stands in for a Hugging Face ``AutoModelForCausalLM`` or VLA backbone and runs without external weights:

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

For a Hugging Face model, call ``AutoModelForCausalLM.from_pretrained(cfg.model_path, torch_dtype=torch_dtype, trust_remote_code=cfg.get("trust_remote_code", False))`` inside ``build_my_model``. Choose how to register your model builder:

.. tab-set::

   .. tab-item:: In-Tree (Inside RLinf)
      :sync: ext-in-tree

      Add ``register_model("my_new_model", build_my_model, category="sft")`` to ``rlinf/models/__init__.py`` so every worker process imports it automatically.

   .. tab-item:: Out-of-Tree (External Repo)
      :sync: ext-out-of-tree

      Keep ``register()`` in your own package (for example ``my_pkg/rlinf_ext.py``) and export ``RLINF_EXT_MODULE`` before launching so every Ray worker and standalone checkpoint converter loads the registration automatically (see :ref:`out-of-tree-extensions`):

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

2. Register Dataloaders and Losses
----------------------------------

Register custom dataloaders with ``@register_sft_dataloader`` and custom losses with ``@register_sft_loss`` to extend SFT or run multi-dataset co-training without subclassing the base worker. Attach a dataclass via ``config_cls`` (with an optional ``validate()`` hook) so config validation catches invalid keys and typos at startup.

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

Wire registered dataloaders and losses in Hydra YAML under ``data.train_datasets`` and ``data.eval_datasets``. The example below pairs a built-in OpenPI action dataloader with the custom VQA dataloader and loss registered above:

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

Launch the run with the standard CLI (export ``RLINF_EXT_MODULE`` first when your registrations live in an external package):

.. code-block:: bash

   rlinf train <config_name>

During training, the SFT worker rotates dataset epochs, scales each micro-batch loss (dividing ``loss_weight`` by ``micro_batches_per_step`` in ``quota`` mode or by ``gradient_accumulation`` in ``weighted`` mode), and saves unified dataloader and RNG checkpoints across every dataset.

During evaluation, ``FSDPSftWorker`` invokes each entry's registered loss with ``ctx.is_eval=True`` under ``torch.no_grad()`` unless a worker subclass overrides ``get_eval_model_output``.

3. Subclass FSDPSftWorker (Optional)
------------------------------------

When a workflow requires custom dataloader lifecycle or evaluation logic beyond registered loaders and losses, subclass ``FSDPSftWorker`` in ``rlinf/workers/sft/<name>_sft_worker.py`` (or your external module) and implement its three hooks:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Method
     - Role
   * - ``build_dataloader(self, data_paths, eval_dataset=False)``
     - Builds the training or validation dataloader and returns ``(data_loader, data_config)``. Keep ``drop_last=False`` during evaluation so small validation sets retain all batches.
   * - ``get_train_model_output(self, batch)``
     - Moves tensors to ``self.device``, runs forward inside ``self.amp_context``, and returns ``(loss, step_metrics)`` or ``SftLossOutput``.
   * - ``get_eval_model_output(self, batch)``
     - Runs under ``torch.no_grad()`` and returns ``SftEvalOutput``, a metric dict, or the integer count of correct predictions. Tasks without inline evaluation leave ``runner.val_check_interval`` at ``-1``.

Implement a dataset and an ``FSDPSftWorker`` subclass:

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

At startup, ``SFTRunner`` constructs the worker and builds the dataloaders, then pulls ``gradient_accumulation`` micro-batches per step through ``get_train_model_output`` and runs ``get_eval_model_output`` at each ``runner.val_check_interval``.

To launch a standalone worker subclass, wire it into an entry script modeled on ``examples/sft/train_vla_sft.py`` (passing your subclass to ``create_group`` instead of ``FSDPVlaSftWorker``). Create a matching Hydra config under ``examples/sft/config/<config_name>.yaml``:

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

4. Verify Locally on CPU
------------------------

Before allocating GPUs or starting Ray, verify registration, config validation, backward gradients, and resume parity directly on CPU:

.. tab-set::

   .. tab-item:: Registered Dataloader and Loss

      Run ``verify_sft_extension`` on your registered dataloaders and losses to validate YAML schemas, verify finite gradients on a deep copy of the model, and check exact mid-run batch resume parity:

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

      Expected output (exact loss values depend on weight initialization):

      .. code-block:: text

         {'steps': [{'vqa/loss': 0.7315587997436523}, {'vqa/loss': 0.8571580350399017}], 'resume_verified': True}

   .. tab-item:: Custom Worker Subclass

      Verify your worker subclass's batching, backward pass, and evaluation on CPU:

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

      Expected output (exact loss depends on weight initialization):

      .. code-block:: text

         SFT check passed: samples=8, loss=0.8288, eval_accuracy=0.50

Troubleshooting
---------------

- ``KeyError`` in ``get_train_model_output`` or a registered loss: confirm your dataset or ``collate_fn`` emits every key read by the training step.
- ``Expected all tensors to be on the same device``: move every tensor field in ``batch`` with ``.to(ctx.device)`` (or ``.to(self.device)``).
- ``global_batch_size is not divisible by micro_batch_size * world_size``: set ``actor.global_batch_size`` to a multiple of ``actor.micro_batch_size * world_size``.
- ``sum(micro_batches_per_step) must equal gradient_accumulation``: in ``quota`` mode, adjust per-dataset micro-batch counts to match ``gradient_accumulation``, or switch ``data.batch_schedule`` to ``weighted``.
- ``Configure either data.train_data_paths or data.train_datasets, not both``: remove ``data.train_data_paths`` when using ``data.train_datasets``.
- Unexpectedly low ``eval_accuracy``: check answer extraction and confirm ``actor.eval_batch_size`` matches the eval loader, or return ``SftEvalOutput`` with explicit ``sample_count`` when ``drop_last=False``.
- Repeated or skipped samples after resume: use ``StatefulDataLoader`` or ``data.train_datasets`` so the worker saves and restores per-rank dataloader and RNG states in ``data.pt`` and ``rng.pt`` automatically.
