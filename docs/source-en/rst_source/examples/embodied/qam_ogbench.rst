Offline QAM on OGBench
======================

Train a flow policy from an OGBench offline dataset with native PyTorch QAM, then evaluate its success in the simulator. This recipe uses the AntMaze navigation task and one GPU per training seed.

Overview
--------

The training run learns from a fixed dataset and evaluates saved policies on complete episodes.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Algorithm
      :text-align: center

      QAM

   .. grid-item-card:: Models
      :text-align: center

      Flow MLP policy

   .. grid-item-card:: Environments / Data
      :text-align: center

      OGBench AntMaze

   .. grid-item-card:: Training
      :text-align: center

      Offline

| **You'll do:** install → train with one random seed → resume or evaluate a checkpoint → watch ``eval/success``.
| **Prerequisites:** :doc:`Installation </rst_source/start/installation>` · one NVIDIA GPU · OGBench data downloaded on first run.

Tasks
~~~~~

The example config selects this task and its state and action dimensions:

.. list-table::
   :header-rows: 1

   * - Task
     - State / Action Dimensions
     - Config
   * - ``antmaze-large-navigate-singletask-task1-v0``
     - 29 / 8
     - ``ogbench_qam_offline.yaml``

Evaluation defaults to one environment per worker. It also supports parallel environments when ``env.eval.auto_reset=false`` and ``env.eval.early_stop_on_done=false``. Each environment keeps its own episode seed, return, length, success, and final state. The example uses action chunks of length one. Training supports longer action chunks with padding at episode boundaries; other tasks and chunk lengths require separate benchmarks.

How QAM Works
-------------

An ensemble of critics scores candidate actions. A slow flow policy learns the dataset's actions, and a fast flow policy learns to improve those actions using value gradients propagated through the flow. Evaluation uses the fast policy. See the `official QAM implementation <https://github.com/ColinQiyangLi/qam/tree/2726d767c9a0a7a46d49693f0391f73dc2cf58ac>`_ for the reference algorithm. This recipe covers offline training; online fine-tuning is outside its scope.

Setup and Run
-------------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: NVIDIA CUDA
      :sync: cuda

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git
         cd RLinf
         pip install rlinf-cli || pip install ./cli
         rlinf install embodied --env ogbench
         source .venv/bin/activate

      **2. Launch**

      .. code-block:: bash

         rlinf train ogbench_qam_offline actor.seed=10001

The native single-GPU run makes 1,000,000 updates. It evaluates 50 episodes every 50,000 updates and saves a checkpoint every 250,000 updates. Allow at least 1 GiB for data, logs, and checkpoints.

.. dropdown:: Train with two GPUs

   With a global batch of 256, each of two GPUs processes 128 samples per update.

   .. code-block:: bash

      rlinf train ogbench_qam_offline \
        actor.use_fsdp_wrap=true cluster.component_placement.actor=0-1 actor.micro_batch_size=128

.. dropdown:: Resume or evaluate a checkpoint

   From the repository root, select the latest step-250000 checkpoint for the single-GPU example. Keep the seed and training mode used to save it.

   .. code-block:: bash

      ckpt=$(ls -dt "$PWD"/logs/*-ogbench_qam_offline/qam-antmaze-offline/checkpoints/global_step_250000 | head -1)

   **Resume training**

   .. code-block:: bash

      rlinf train ogbench_qam_offline runner.resume_dir="$ckpt"

   **Evaluate only**

   .. code-block:: bash

      rlinf train ogbench_qam_offline runner.resume_dir="$ckpt" runner.only_eval=true \
        env.eval.total_num_envs=2 env.eval.early_stop_on_done=false

.. dropdown:: Train independent seeds

   .. code-block:: bash

      for seed in 10001 20002 30003; do
        rlinf train ogbench_qam_offline actor.seed="$seed"
      done

Visualization and Results
-------------------------

.. list-table:: Single-GPU offline AntMaze run
   :header-rows: 1

   * - Training step
     - Training seed (1 seed)
     - Evaluation episodes
     - GPU
     - Training commit
     - eval/success
   * - 1,000,000
     - 10001
     - 50
     - NVIDIA A800-SXM4-80GB
     - 53ebde23
     - 0.9800

Open TensorBoard to compare the independent runs:

.. code-block:: bash

   tensorboard --logdir ./logs --port 6006

Each run stores events and its resolved config in ``<log_directory>/tensorboard/``. The following tags show training progress and evaluation results; see :doc:`Training metrics <../../reference/metrics>` for the shared metric definitions.

.. list-table::
   :header-rows: 1

   * - Metric
     - What to Watch
   * - ``train/critic_loss``, ``train/flow_loss``, ``train/adj_loss``
     - Finite losses from the critic, slow policy, and fast policy updates
   * - ``eval/success``
     - Fraction of successful episodes
   * - ``eval/return``, ``eval/episode_len``
     - Mean raw episode return and length
   * - ``eval/num_trajectories``
     - Completed evaluation episodes
