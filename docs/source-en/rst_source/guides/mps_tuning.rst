MPS GPU Sharing and Auto-Tuning
===============================

When environment simulation (``env``) and policy inference (``rollout``) share
an NVIDIA GPU across pipeline stages, their kernels normally take turns.
NVIDIA MPS (Multi-Process Service) lets them execute concurrently, and a quota
caps the share of the GPU's compute units (SMs) each worker group can use.

RLinf can pick quotas for the env and rollout workers before training by running
short calibration trials and validating the best candidates on full rollout
epochs. Each trial launches fresh workers; with default settings, calibration
runs up to about 30 trials before the first training step and can stop earlier.
If MPS 100/100 is slower than the no-MPS baseline, RLinf disables MPS and trains
normally.

After full-window MPS validation, RLinf also runs a full-window
no-MPS trial with ``rollout.pipeline_stage_num: 1``: if it hits OOM at the
current env count, RLinf logs a warning and keeps the best MPS configuration;
if it is faster, RLinf logs a reminder that disabling pipelining is faster for
this workload and launches training with ``pipeline_stage_num: 1`` without MPS.
The actual fastest configuration used for formal training is always recorded in
``training.yaml`` under ``runner.logger.log_path``.

When to Use MPS
---------------

Enable MPS GPU sharing when:

- ``env`` and ``rollout`` workers are colocated on the same NVIDIA GPU(s) with
  ``rollout.pipeline_stage_num >= 2``.
- The simulator runs CUDA kernels inside the env worker process (such as
  ManiSkill), and neither simulation nor rollout alone saturates the GPU's SMs.
- The training job runs long enough to amortize the one-time pre-training
  calibration cost (or reuses previously measured quotas in fixed mode).

Avoid MPS when:

- Env and rollout workers use disaggregated placement on separate GPUs.
- ``rollout.pipeline_stage_num`` is ``1`` (env and rollout do not overlap).
- The simulator runs on CPU or in a subprocess (such as LIBERO, CALVIN, or
  Habitat), so the env worker has no in-process CUDA context.
- Peak GPU memory is already close to the limit (overlapping env and rollout
  kernels increases peak VRAM usage).
- You are running a short debugging job where calibration would take longer
  than training itself.

Prerequisites
-------------

- Single-node training on Volta-or-newer NVIDIA GPUs (MIG devices are
  unsupported).
- ``nvidia-smi`` and ``nvidia-cuda-mps-control`` available on ``PATH``.
- An in-process CUDA simulator (such as ManiSkill).

Quick Start
-----------

Launch a ready-to-run ManiSkill MLP config with automatic MPS tuning (no
external checkpoint download required):

.. code-block:: bash

   rlinf train maniskill_ppo_mlp_mps

For a VLA workload, set ``actor.model.model_path`` in
``examples/embodiment/config/maniskill_ppo_openpi_pi05_mps.yaml`` (replacing the
default ``/path/to/model/RLinf-Pi05-ManiSkill-25Main-SFT`` placeholder with your
local checkpoint directory), then launch:

.. code-block:: bash

   rlinf train maniskill_ppo_openpi_pi05_mps

To enable automatic MPS tuning on another colocated ManiSkill config (see
:doc:`Embodied Training Configuration <embodiment_config>`), add:

.. code-block:: yaml

   cluster:
     component_placement:
       actor,env,rollout: all

   rollout:
     pipeline_stage_num: 2

   mps:
     enabled: true

Setting ``mps.enabled`` to false, or omitting it, uses normal training. To reuse
quotas on the same hardware and workload without re-running calibration, specify
them under ``mps``. Each percentage is an independent 1-100 cap for that worker
group (the two values do not need to sum to 100):

.. code-block:: yaml

   mps:
     enabled: true
     env_percentage: 100
     rollout_percentage: 89

Supplying either percentage selects fixed mode and skips calibration; the
omitted side defaults to 100. Omitting both percentages, or setting both to
``null``, selects automatic tuning.

Automatic Tuning Parameters
---------------------------

Override fields under ``mps.auto_tuning`` to adjust the measurement budget:

.. list-table:: Automatic Tuning Parameters
   :header-rows: 1
   :widths: 28 12 60

   * - Parameter
     - Default
     - Description
   * - ``warmup_windows``
     - 1
     - Warmup windows before each short trial; excluded from reported times.
   * - ``measure_windows``
     - 2
     - Measured windows per short trial; compared by median duration.
   * - ``window_chunks``
     - 4
     - Action chunks per short epoch, capped at the original epoch length; ``null`` uses full epochs.
   * - ``validation_warmup_windows``
     - 1
     - Full-epoch warmup windows before validation.
   * - ``validation_windows``
     - 1
     - Measured full epochs per validation trial; compared by median duration.
   * - ``min_percentage``
     - 10
     - Lower bound of the quota search, in percent.
   * - ``max_trials``
     - 24
     - Maximum MPS short trials, including 100/100; the no-MPS baseline and full-window validation are additional.
   * - ``trial_timeout_s``
     - 3600
     - Timeout per trial in seconds, including initialization and measurement; cleanup has a separate timeout.

Compatibility and Constraints
-----------------------------

- Managed MPS (``mps.enabled: true``) only supports synchronous embodied
  training (``examples/embodiment/train_embodied_agent.py``). Asynchronous
  training, offline RL, and standalone evaluation entry points reject
  ``mps.enabled: true`` during config validation.
- Subprocess or CPU simulators (such as LIBERO, CALVIN, or Habitat) do not
  create a CUDA context inside the env worker process and time out during MPS
  attachment verification.
- Automatic tuning requires homogeneous placed GPUs, matching env/rollout
  placement, a single-environment ``env.train`` configuration, at least two
  rollout pipeline stages, and standard synchronous embodied rollouts with the
  HuggingFace backend.
- Use fixed quotas for ``runner.use_training_pipeline``, heterogeneous
  multi-environment (``env.train.envs``) configs, reward-model runs, ART, ReFL,
  SuperMimic, RLT, or prefix off-policy training, or other in-process CUDA
  rollout backends (such as PhyAI engine; subprocess rollout backends such as
  SGLang are unsupported).
- Calibration uses frozen weights; assess overall training performance with
  end-to-end timings.

Outputs
-------

Calibration and training write outputs under ``runner.logger.log_path``:

.. list-table:: MPS Output Paths
   :header-rows: 1
   :widths: 42 58

   * - Path (relative to ``runner.logger.log_path``)
     - Description
   * - ``run_embodied.log``
     - Main log recording trial results, fallback decisions, selected quotas, timings, and gain.
   * - ``training.yaml``
     - Authoritative final configuration used for formal training (reflects the actual fastest ``pipeline_stage_num`` and MPS selection).
   * - ``mps_tuning/resource_probe/resources.json``
     - Measured mapping from MPS percentages to GPU SM limits.
   * - ``mps_tuning/<trial>/run.log``
     - Worker output for a single calibration trial.
   * - ``mps_tuning/<trial>/measurement.json``
     - Median window and service times recorded for a single trial.
   * - ``mps_tuning/<trial>/input.yaml``
     - Resolved configuration used for a single trial.
