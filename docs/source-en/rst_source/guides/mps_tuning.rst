MPS GPU Sharing and Auto-Tuning
===============================

Use NVIDIA Multi-Process Service (MPS) to overlap simulation and inference on
the same GPU. Try it when both workers run CUDA kernels in their own processes
and neither uses the full GPU. For example, ManiSkill can simulate one batch
while the rollout worker runs inference on another.

Use one node with NVIDIA GPUs and put ``nvidia-smi`` and
``nvidia-cuda-mps-control`` on ``PATH``.

Set Quotas on the Command Line
------------------------------

Pass ``--quota GROUP=PERCENT`` once per worker group. Use the component's
``group_name`` for ``GROUP`` and an integer from 1 to 100 for ``PERCENT``.
Each limit applies to the active threads of one process. The limits do not
reserve GPU capacity or need to add up to 100.

The launcher starts a private MPS service for the selected groups and stops
it when training exits.

.. code-block:: bash

   python toolkits/auto_mps_tuning/launch.py --gpus 0 \
     --quota EnvGroup=100 --quota RolloutGroup=89 \
     -- rlinf train maniskill_ppo_mlp rollout.pipeline_stage_num=2

Put your training command after ``--``. Set the number of pipeline stages
in your training configuration or override it as shown above.
Choose either ``--quota`` or ``--recommendation`` for each run.

With ``--quota``, the service uses all GPUs on the node by default.
``--gpus 0`` restricts it to GPU 0 without changing worker placement.

Connect Workers to an Existing Service
--------------------------------------

The following example assumes that your service listens on ``/tmp/rlinf-mps``
and can access GPU 0.
RLinf checks that the service responds before launching the first selected worker.
The service owner starts and stops it separately.

Set ``pipe_directory`` to the service's absolute pipe path. Match each key
in ``worker_groups`` to the component's ``group_name``. See
:doc:`Embodiment Configuration <embodiment_config>` for the field definitions.

.. code-block:: yaml

   cluster:
     num_nodes: 1
     component_placement:
       actor,env,rollout: 0
     mps:
       pipe_directory: /tmp/rlinf-mps
       worker_groups:
         EnvGroup: 100
         RolloutGroup: 89

The service can enforce a lower limit than the one you request.
RLinf leaves the environment of unlisted groups such as ``ActorGroup``
unchanged. Use a private pipe and keep it out of the driver and Ray environment
to avoid connecting other CUDA processes to the same service.

The ManiSkill MLP preset uses 100% for both groups. Run it on GPU 0 with
your service's pipe directory.

.. code-block:: bash

   rlinf train maniskill_ppo_mlp_mps --placement 0 cluster.mps.pipe_directory=/tmp/rlinf-mps

On a dedicated single-GPU machine, you can start a temporary service for
this example. Shut it down after the workers exit.

.. code-block:: bash

   pipes=$(mktemp -d /tmp/rlinf-mps.XXXXXXXX)
   CUDA_MPS_PIPE_DIRECTORY="$pipes" CUDA_MPS_LOG_DIRECTORY="$pipes" nvidia-cuda-mps-control -d
   rlinf train maniskill_ppo_mlp_mps --placement 0 cluster.mps.pipe_directory="$pipes"
   echo quit | CUDA_MPS_PIPE_DIRECTORY="$pipes" nvidia-cuda-mps-control

To check a running job, use ``nvidia-cuda-mps-control`` with the same pipe.
Run ``get_server_list``, then pass a server PID from the result to
``get_client_list <server_pid>``. Look for the worker PIDs in the client list.

Tune Quotas Offline
-------------------

The tuner starts and stops its own private services. It works without a
running service or a ``cluster.mps`` section in your training YAML.

Use matching env and rollout placement on homogeneous Volta or newer GPUs
without MIG. Tuning requires a single environment, synchronous Hugging Face
rollouts, and at least two pipeline stages. CPU simulators and simulators
running in a separate process do not provide the CUDA clients the tuner checks.

Tune the ManiSkill MLP example with two pipeline stages.

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-name maniskill_ppo_mlp \
     rollout.pipeline_stage_num=2 runner.logger.log_path=./results

The tuner compares a 100/100 trial with a run without MPS. If MPS helps, it
searches for a faster pair of limits and compares the result with a single
pipeline stage without MPS. It can recommend ``enabled: false``. The trials
use frozen weights, so compare full training step times before adopting the result.

Train With the Recommendation
-----------------------------

Run the launcher on the same node. Put your usual training command after
``--``. Keep the recipe, worker group names, and GPU placement you tuned.

.. code-block:: bash

   python toolkits/auto_mps_tuning/launch.py \
     --recommendation results/mps_tuning/recommendation.json \
     -- rlinf train maniskill_ppo_mlp

The launcher applies ``rollout.pipeline_stage_num`` and replaces ``cluster.mps``
for this run only. If the tuner recommends MPS, the launcher starts a private
service on the tuned GPUs, connects the selected groups, and stops the service
when training exits. It ignores the saved ``pipe_directory``. With
``enabled: false``, training runs without MPS.

Older recommendations without ``gpu_indices`` default to all GPUs on the node.
Pass ``--gpus 0,2`` before ``--`` to restrict the service to GPUs 0 and 2.
This option leaves training placement unchanged.

Auto-Tuning CLI Options
-----------------------

Pass these options to the tuning script alongside Hydra overrides.

.. list-table::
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

Outputs
-------

The tuner saves each run in a timestamped directory. It updates the top-level
recommendation only after a successful run.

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
