MPS GPU Sharing and Auto-Tuning
===============================

NVIDIA Multi-Process Service (MPS) lets simulation and inference run
concurrently on one GPU. Use a single node with ``nvidia-smi`` and
``nvidia-cuda-mps-control`` on ``PATH``. Run the commands below from the
repository root.

Start the Service
-----------------

Start MPS on the GPUs that your workers use. The ManiSkill MLP example
uses GPU 0.

.. code-block:: bash

   python rlinf/scheduler/hardware/accelerators/nvidia_mps.py start --gpus 0

Copy the pipe directory printed by ``start``. Use ``--gpus 0,1`` for two
GPUs or omit ``--gpus`` to use all GPUs on this node.

Configure and Train
-------------------

Edit ``examples/embodiment/config/maniskill_ppo_mlp.yaml``. Add ``mps``
under the existing ``cluster`` key, replace the sample path with the one
you copied, and set ``rollout.pipeline_stage_num`` to 2.

.. code-block:: yaml

   cluster:
     mps:
       pipe_directory: /tmp/rlinf-mps-1000/default
       worker_groups:
         EnvGroup: 100
         RolloutGroup: 89

   rollout:
     pipeline_stage_num: 2

Match each key in ``worker_groups`` to the component's ``group_name``.
Each limit applies to one process, so the percentages can add up to more
than 100%. See :doc:`Embodiment Configuration <embodiment_config>` for details.

Start training with your usual command.

.. code-block:: bash

   rlinf train maniskill_ppo_mlp

The service stays up between runs. Check which clients are connected.

.. code-block:: bash

   python rlinf/scheduler/hardware/accelerators/nvidia_mps.py status

Stop the service after the last job exits. If clients are still connected,
``stop`` lists their PIDs and leaves the service running.

.. code-block:: bash

   python rlinf/scheduler/hardware/accelerators/nvidia_mps.py stop

Tune Quotas Offline (Optional)
-------------------------------

You can tune before starting the service. The tuner uses its own temporary
services. Use a single environment with synchronous Hugging Face rollouts
and at least two pipeline stages. Place both groups on the same set of
identical Volta or newer GPUs with MIG disabled.

.. code-block:: bash

   python toolkits/auto_mps_tuning/tuning.py --config-name maniskill_ppo_mlp \
     rollout.pipeline_stage_num=2

Apply the printed pipeline depth and worker quotas to your training YAML.
If MPS helps, start the service and add its pipe directory as shown above.
If the tuner recommends ``enabled: false``, set ``cluster.mps.enabled`` to
``false`` and skip service startup. Run the same ``rlinf train`` command
in either case.

Tuning uses frozen weights. Compare full training step times to confirm
the speedup. The latest report is ``mps_tuning/recommendation.json``
under ``runner.logger.log_path``.

.. dropdown:: Auto-tuning options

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
