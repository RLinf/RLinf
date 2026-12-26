# PyTorch profiler utilities

`rlinf/utils/profiler/` (`config.py`, `backend.py`, `core.py`) profiles training
and inference on CPU, CUDA, and Ascend NPU. User-facing configuration and output
layout are documented in `docs/source-en/rst_source/guides/profile.rst`.

## `PyTorchProfilerFunc`

A lightweight wrapper around `torch.profiler.record_function` with `start()`
and `stop()` methods, used to label phases in Megatron traces without guarding
every call site.

## `PyTorchProfiler`

A backend-agnostic profiler configured from the Hydra `profiler` block:
`actor.profiler` for FSDP actors, `rollout.profiler` for HF rollout, or
`<role>.megatron.profiler` for the Megatron actor and critic. `from_config`
validates fields, resolves the device from `Worker.torch_device_type`, and
selects either the CPU/CUDA backend or the Ascend NPU backend
(`profiler_level`, `aic_metrics`).

It supports two modes:

- **Schedule mode** (`steps` unset): `init_fwd_bwd_schedule(num_minibatches)`,
  `start(forward_only=...)`, and `stop(forward_only=...)` advance a
  `torch.profiler.schedule` cycle. Used by Megatron workers and the Supermimic
  actor.
  Traces are written under `output_dir/fwd` and `output_dir/fwd_bwd`.
- **Step-window mode** (`steps` set): `window(step, rank)` and
  `async_window(step, rank)` record at most `max_calls` windows for the listed
  steps and write to `output_dir/rank<rank>/step<step>` (or the role's
  `profiling/<role>/rank<rank>/step<step>` directory). FSDP embodied actors
  record one window per training update; HF rollout workers record one per
  training step. A nested window on the same profiler is ignored.

Common configuration fields include `activities`, `record_shapes`,
`profile_memory`, `with_stack`, `with_flops`, `with_modules`,
`export_tensorboard`, `export_chrome_trace`, `chrome_filename_prefix`,
`schedule_warmup`, `schedule_active`, `schedule_repeat`, `steps`, `max_calls`,
`profiler_level`, and `aic_metrics`.

## Notes

- `schedule_wait` is computed at runtime from `num_minibatches` and is not a
  YAML field.
- Inference schedule mode profiles each call as an independent active step.
- Ascend output directories replace `:` so timestamped log paths are accepted by
  `torch_npu`; schedule-mode warmup steps on NPU skip starting the profiler to
  avoid resetting its process-wide output directory.
- `WorkerMeta` wraps the methods named by a worker class's
  `_process_step_methods` in its `_step_scope` hook. `Worker` owns the process
  monitor and buffers its metrics for the runner to drain; `EmbodiedFSDPActor`
  and `MultiStepRolloutWorker` only override `_step_profiler_context` to open
  profiler windows. Subclasses need no decorators or method-level instrumentation.
