MPS GPU Sharing and Auto-Tuning
===============================

When environment simulation (``env``) and policy inference (``rollout``) share
an NVIDIA GPU across pipeline stages, their kernels normally take turns.
NVIDIA MPS (Multi-Process Service) lets them execute concurrently, and
per-group quotas cap the share of the GPU's compute units (SMs) each worker
group can use.

To use MPS GPU sharing in RLinf:

1. (Optional) Run ``toolkits/auto_mps_tuning/tuning.py`` on your training
   config to search for the best SM quotas for your GPU and workload, and to
   check whether disabling pipelining (``pipeline_stage_num: 1``) is faster.
2. Add ``cluster.mps`` to your training YAML with the worker groups that should
   attach to MPS and their optional SM percentages (omitted or ``null`` values
   default to 100), then start training as usual.

When to Use MPS
---------------

Enable MPS GPU sharing when:

- ``env`` and ``rollout`` workers are colocated on the same NVIDIA GPU(s) with
  ``rollout.pipeline_stage_num >= 2``.
- The simulator runs CUDA kernels inside the env worker process (such as
  ManiSkill), and neither simulation nor rollout alone saturates the GPU's SMs.
- The training job runs long enough that rollout speedup outweighs the one-time
  tuning cost.

Skip MPS for:

- CPU or subprocess simulators (such as LIBERO, CALVIN, or Habitat), which do
  not run GPU simulation kernels inside the env worker process.
- Disaggregated setups where ``env`` and ``rollout`` sit on separate GPUs.
- Runs already close to the GPU memory limit (concurrent env and rollout
  kernels raise peak VRAM usage).
- Short debug runs where tuning takes longer than training.

Prerequisites
-------------

- Single-node deployment with Volta or newer NVIDIA GPUs (MIG devices are not
  supported).
- ``nvidia-smi`` and ``nvidia-cuda-mps-control`` available on ``PATH``.
- An in-process CUDA simulator (such as ManiSkill).

Quick Start
-----------

Step 1: Tune MPS Quotas (Optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the tuning script on any colocated synchronous embodied config with at
least two rollout pipeline stages. You do not need to enable ``cluster.mps``
in the YAML beforehand:

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py \
     --config-name maniskill_ppo_mlp \
     rollout.pipeline_stage_num=2

To tune a config located outside ``examples/embodiment/config``, pass
``--config-path`` and ``--config-name`` (along with any tuning flags or Hydra
overrides):

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py \
     --config-path tests/e2e_tests/embodied \
     --config-name maniskill_ppo_mlp_mps

With default settings, tuning runs up to about 30 short and full-window trials
under a unique directory in ``mps_tuning/runs/``, updates
``mps_tuning/recommendation.json`` under ``runner.logger.log_path`` once
complete, and prints a YAML snippet to copy into your training config:

- If MPS 100/100 is slower than the no-MPS baseline, the tuner recommends
  keeping ``cluster.mps.enabled: false``.
- After full-window MPS validation, the tuner also checks a full-window no-MPS
  trial with ``rollout.pipeline_stage_num: 1``. If that trial hits OOM at the
  current env count, the tuner logs a warning and recommends the best MPS
  quotas. If ``pipeline_stage_num: 1`` is faster, the tuner recommends setting
  ``rollout.pipeline_stage_num: 1`` with ``cluster.mps.enabled: false``.

Step 2: Configure Quotas and Train
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Add ``cluster.mps`` to your training YAML (see
:doc:`Embodiment Configuration <embodiment_config>`). Under ``worker_groups``,
map explicit worker group names (matching each component's ``group_name``) to
independent SM percentage caps (1-100; values do not need to sum to 100):

.. code-block:: yaml

   cluster:
     num_nodes: 1
     component_placement:
       actor,env,rollout: all
     mps:
       enabled: true
       worker_groups:
         EnvGroup: 100
         RolloutGroup: 89

You can also pass ``worker_groups`` as a YAML list (such as
``[EnvGroup, RolloutGroup]`` or ``[${env.group_name}, ${rollout.group_name}]``)
to default every listed group to 100%. Mapping keys must use explicit group
names because OmegaConf does not interpolate YAML mapping keys.

Runnable examples:

- ManiSkill MLP with default 100/100 MPS quotas (no external weights):

.. code-block:: bash

   rlinf train maniskill_ppo_mlp_mps

- ManiSkill OpenPI Pi0.5 configured with 100/89 MPS quotas (first update
  ``actor.model.model_path`` in
  ``examples/embodiment/config/maniskill_ppo_openpi_pi05_mps.yaml`` to your
  local checkpoint directory):

.. code-block:: bash

   rlinf train maniskill_ppo_openpi_pi05_mps

Auto-Tuning CLI Options
-----------------------

Pass tuning budget options directly to ``toolkits/auto_mps_tuning/tuning.py``
before or alongside Hydra arguments:

.. list-table:: Auto-Tuning CLI Options
   :header-rows: 1
   :widths: 32 12 56

   * - Option
     - Default
     - Description
   * - ``--warmup-windows``
     - 1
     - Unmeasured warmup windows per short search trial.
   * - ``--measure-windows``
     - 2
     - Measured windows per short search trial (compared by median).
   * - ``--window-chunks``
     - 4
     - Action chunks per epoch in short trials, capped at the full epoch; ``none`` uses the full epoch.
   * - ``--validation-warmup-windows``
     - 1
     - Warmup epochs for full-window validation.
   * - ``--validation-windows``
     - 1
     - Measured epochs per full-window validation trial (median).
   * - ``--min-percentage``
     - 10
     - Lower bound of the percentage quota search.
   * - ``--max-trials``
     - 24
     - Maximum MPS short search trials, including 100/100; native baseline and validation trials are counted separately.
   * - ``--trial-timeout-s``
     - 3600
     - Timeout in seconds per trial, covering worker setup and measurement.

Compatibility and Constraints
-----------------------------

- Managed MPS requires a single-node NVIDIA GPU cluster
  (``cluster.num_nodes: 1``). Only worker groups listed in
  ``cluster.mps.worker_groups`` attach to the private MPS daemon; unlisted
  groups (such as ``ActorGroup``) bypass MPS.
- Subprocess or CPU simulators (such as LIBERO, CALVIN, or Habitat) never open
  a CUDA context in the env worker process and time out during MPS attachment
  verification.
- Auto-tuning requires homogeneous placed GPUs, matching env and rollout
  placement, a single-environment ``env.train`` config, at least two rollout
  pipeline stages, and standard synchronous embodied rollouts with the
  HuggingFace backend.
- For ``runner.use_training_pipeline``, heterogeneous multi-env configs, reward
  models, ART, ReFL, SuperMimic, RLT, prefix off-policy training, or other
  in-process CUDA rollout backends such as PhyAI engine, configure
  ``cluster.mps`` directly in your training YAML instead of running the
  auto-tuner. Subprocess rollout backends such as SGLang are not supported.
- Calibration runs with frozen weights; verify overall speedup against full
  training step times.

Outputs
-------

Auto-tuning artifacts are written under ``runner.logger.log_path``. Each run
writes into its own timestamped directory so repeated tuning runs do not
overwrite earlier measurements, and updates the top-level recommendation only
after the run succeeds:

.. list-table:: MPS Tuning Output Paths
   :header-rows: 1
   :widths: 48 52

   * - Path (relative to ``runner.logger.log_path``)
     - Description
   * - ``mps_tuning/recommendation.json``
     - Latest completed tuning summary and recommended ``cluster.mps`` / ``pipeline_stage_num`` settings.
   * - ``mps_tuning/runs/<run_id>/recommendation.json``
     - Recommendation archived for a specific tuning run.
   * - ``mps_tuning/runs/<run_id>/resource_probe/resources.json``
     - Measured mapping from MPS percentages to GPU SM limits.
   * - ``mps_tuning/runs/<run_id>/<trial>/run.log``
     - Worker output for a single calibration trial.
   * - ``mps_tuning/runs/<run_id>/<trial>/measurement.json``
     - Median window and service timings recorded by a trial.
   * - ``mps_tuning/runs/<run_id>/<trial>/input.yaml``
     - Resolved configuration used by a trial.
