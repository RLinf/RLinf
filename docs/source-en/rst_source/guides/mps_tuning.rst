MPS GPU Sharing and Auto-Tuning
===============================

When environment simulation (``env``) and policy inference (``rollout``) share
an NVIDIA GPU across pipeline stages, their kernels normally take turns.
NVIDIA MPS (Multi-Process Service) lets them execute concurrently, and a quota
caps the share of the GPU's compute units (SMs) each worker group can use.

To use MPS GPU sharing in RLinf:

1. (Optional) Run ``toolkits/auto_mps_tuning/tuning.py`` on your training
   config to search for the best SM quotas for your GPU and workload, and to
   check whether disabling pipelining (``pipeline_stage_num: 1``) is faster.
2. Add ``mps.enabled: true`` and your chosen ``env_percentage`` and
   ``rollout_percentage`` to your training YAML (omitted or ``null`` quotas
   default to 100, giving 100/100 when both are omitted), then start training
   as usual.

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

Run the tuning script on any colocated synchronous embodied config. You do not
need to enable ``mps.enabled`` in the YAML beforehand:

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-name maniskill_ppo_mlp

To tune a config located outside ``examples/embodiment/config``, pass
``--config-path`` and ``--config-name`` (along with any Hydra overrides):

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-path tests/e2e_tests/embodied --config-name maniskill_ppo_mlp_mps

With default settings, tuning runs up to about 30 short and full-window trials,
saves the recommendation to ``mps_tuning/recommendation.json`` under
``runner.logger.log_path``, and prints a YAML snippet to copy into your
training config:

- If MPS 100/100 is slower than the no-MPS baseline, the tuner recommends
  keeping ``mps.enabled: false``.
- After full-window MPS validation, the tuner also checks a full-window no-MPS
  trial with ``rollout.pipeline_stage_num: 1``. If that trial hits OOM at the
  current env count, the tuner logs a warning and recommends the best MPS
  quotas. If ``pipeline_stage_num: 1`` is faster, the tuner recommends setting
  ``rollout.pipeline_stage_num: 1`` with ``mps.enabled: false``.

Step 2: Configure Quotas and Train
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Add the ``mps`` block to your training YAML (see
:doc:`Embodiment Configuration <embodiment_config>`). Each side independently
caps its worker group's SM usage (1-100; values do not need to sum to 100):

.. code-block:: yaml

   cluster:
     component_placement:
       actor,env,rollout: all

   rollout:
     pipeline_stage_num: 2

   mps:
     enabled: true
     env_percentage: 100
     rollout_percentage: 89

With ``mps.enabled`` set to true, any omitted or ``null`` quota defaults to 100
(100/100 when both are omitted). Otherwise, normal training runs without MPS.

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

Auto-Tuning Parameters
----------------------

Override fields under ``mps.auto_tuning`` (either in the YAML or as Hydra CLI
overrides passed to ``tuning.py``) to adjust the tuning budget:

.. list-table:: Auto-Tuning Parameters
   :header-rows: 1
   :widths: 28 12 60

   * - Parameter
     - Default
     - Description
   * - ``warmup_windows``
     - 1
     - Unmeasured warmup windows per short search trial.
   * - ``measure_windows``
     - 2
     - Measured windows per short search trial (compared by median).
   * - ``window_chunks``
     - 4
     - Action chunks per epoch in short trials, capped at the full epoch; ``null`` uses the full epoch.
   * - ``validation_warmup_windows``
     - 1
     - Warmup epochs for full-window validation.
   * - ``validation_windows``
     - 1
     - Measured epochs per full-window validation trial (median).
   * - ``min_percentage``
     - 10
     - Lower bound of the percentage quota search.
   * - ``max_trials``
     - 24
     - Maximum MPS short search trials, including 100/100; native baseline and validation trials are counted separately.
   * - ``trial_timeout_s``
     - 3600
     - Timeout in seconds per trial, covering worker setup and measurement.

Compatibility and Constraints
-----------------------------

- MPS GPU sharing (``mps.enabled: true``) applies to synchronous embodied
  training (``examples/embodiment/train_embodied_agent.py``). Asynchronous
  training, offline RL, and standalone evaluation do not support
  ``mps.enabled: true``.
- Subprocess or CPU simulators (such as LIBERO, CALVIN, or Habitat) never open
  a CUDA context in the env worker process and time out during MPS attachment
  verification.
- Auto-tuning requires homogeneous placed GPUs, matching env and rollout
  placement, a single-environment ``env.train`` config, at least two rollout
  pipeline stages, and standard synchronous embodied rollouts with the
  HuggingFace backend.
- For ``runner.use_training_pipeline``, heterogeneous multi-env configs, reward
  models, ART, ReFL, SuperMimic, RLT, prefix off-policy training, or other
  in-process CUDA rollout backends such as PhyAI engine, configure MPS quotas
  directly in your training YAML instead of running the auto-tuner. Subprocess
  rollout backends such as SGLang are not supported.
- Calibration runs with frozen weights; verify overall speedup against full
  training step times.

Outputs
-------

Auto-tuning artifacts are written under ``runner.logger.log_path``:

.. list-table:: MPS Tuning Output Paths
   :header-rows: 1
   :widths: 44 56

   * - Path (relative to ``runner.logger.log_path``)
     - Description
   * - ``mps_tuning/recommendation.json``
     - Structured tuning summary and recommended ``mps`` / ``pipeline_stage_num`` settings.
   * - ``mps_tuning/resource_probe/resources.json``
     - Measured mapping from MPS percentages to GPU SM limits.
   * - ``mps_tuning/<trial>/run.log``
     - Worker output for a single calibration trial.
   * - ``mps_tuning/<trial>/measurement.json``
     - Median window and service timings recorded by a trial.
   * - ``mps_tuning/<trial>/input.yaml``
     - Resolved configuration used by a trial.
