DuoRT Rollout Backend
=====================

`DuoRT <https://github.com/duort-project/duort>`_ is a CUDA-Graph inference and rollout engine for dual-system VLA policies (including π₀.₅, GR00T, SmolVLA, and LingBot-VLA). RLinf integrates DuoRT as an in-process rollout backend for OpenPI π₀.₅ policies—RLinf manages the environments, observation transforms, FSDP actor, and bucket weight transfer, while DuoRT executes decoupled vision-language (Slow) and flow-matching action (Fast) inference on the GPU:

- **PPO training**: samples Flow-SDE action trajectories and pooled VLM features inside each rollout worker, and updates policy and critic weights in place inside static CUDA-Graph buffers before the next rollout.
- **Standalone and RTC evaluation**: runs batched evaluation in BF16 or FP8, or overlaps action execution with asynchronous Slow-Fast replanning under Real-Time Control (RTC).

Prerequisites
-------------

You need a Linux machine with NVIDIA GPUs (compute capability 8.0 or newer; Ada or Hopper GPUs such as RTX 4090 or H100 are required for ``fast_precision: fp8``), a CUDA toolkit matching PyTorch, and Python 3.10 or newer (Python 3.12 recommended). Each DuoRT rollout worker uses one GPU. The default PPO recipe (64 parallel environments, ``micro_batch_size: 128``) is verified on two NVIDIA H100 80 GB GPUs with the RLinf PI0.5 LIBERO SFT checkpoint; on a single GPU or smaller GPU memory, lower ``env.train.total_num_envs``, ``actor.micro_batch_size``, and ``rollout.duort.max_batch_size``.

.. _duort-installation-en:

Install the Environment
-----------------------

From the RLinf repository root, install RLinf, OpenPI, LIBERO, and DuoRT into one virtual environment, then activate it:

.. code-block:: bash

   bash requirements/install.sh \
     --python 3.12 \
     --install-rlinf \
     embodied \
     --model openpi \
     --env libero \
     --engine duort
   source .venv/bin/activate

What this does:

1. Installs RLinf, OpenPI, and LIBERO with the same package versions used by the Hugging Face rollout backend.
2. Compiles DuoRT's C++/CUDA scheduler against the active PyTorch installation without replacing any existing OpenPI or RLinf dependency pins, then verifies that ``duort`` imports cleanly.

Prepare the Checkpoint
----------------------

Download the PI0.5 LIBERO SFT checkpoint into the repository root:

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

Pass ``actor.model.model_path=./RLinf-Pi05-LIBERO-SFT`` on the launch command, or edit ``actor.model.model_path`` in ``examples/embodiment/config/libero_spatial_ppo_openpi_pi05_duort.yaml``. Both the FSDP actor and DuoRT load weights and normalization statistics from that directory. Other PI0.5 checkpoints are listed in :doc:`OpenPI RL <../../examples/embodied/pi0>`.

To resume from an RL training checkpoint, set ``runner.ckpt_path`` to the saved ``.pt`` file so each DuoRT engine starts from the same policy and value-head weights as the actor.

Configure the Backend
---------------------

The example config ``examples/embodiment/config/libero_spatial_ppo_openpi_pi05_duort.yaml`` enables DuoRT with these settings:

.. code-block:: yaml

   defaults:
     - hybrid_engines/duort@rollout.duort

   algorithm:
     recompute_logprobs: True
     importance_sampling_fix: True
     importance_sampling_clip: 1.0

   rollout:
     rollout_backend: duort
     duort:
       fast_precision: bf16
       max_batch_size: null

The table below summarizes the main options under ``rollout.duort`` (defaults live in ``examples/embodiment/config/hybrid_engines/duort.yaml``):

.. list-table::
   :header-rows: 1
   :widths: 26 18 56

   * - Option
     - Default
     - Purpose
   * - ``fast_precision``
     - ``bf16``
     - Precision of the Fast action expert. Keep ``bf16`` during PPO training so rollout likelihoods stay close to the BF16 actor; switch to ``fp8`` on Ada or Hopper GPUs for high-throughput evaluation.
   * - ``max_batch_size``
     - ``null``
     - Stream capacity of one DuoRT engine. ``null`` sizes the engine to the LIBERO environments assigned to that worker; smaller values micro-batch larger requests automatically.
   * - ``slow_batch_size``
     - ``8``
     - Maximum batch size of one VLM micro-slice inside the Slow scheduler.
   * - ``rtc_async_slow``
     - ``False``
     - During RTC evaluation, return ``replan`` chunks directly from the Fast head using the latest cached VLM features while the Slow VLM updates concurrently in background micro-slices.

Align Rollout and Actor Scores
------------------------------

DuoRT and the FSDP actor share the exact same weights, Flow-SDE noise schedule, and step transition formula, while executing with different fused attention and GEMM kernels. When the actor scores a trajectory sampled by DuoRT, its log-probabilities differ slightly at the BF16 kernel level.

Enabling ``recompute_logprobs`` makes the actor rescore sampled trajectories with its own forward pass before the PPO update. Pairing it with ``importance_sampling_fix`` and ``importance_sampling_clip`` reweights each transition by the bounded actor-to-rollout probability ratio so the update corrects for the kernel difference between DuoRT and the actor. Keep these three ``algorithm`` keys enabled together; see :doc:`PPO <../../reference/algorithms/ppo>` for details.

Run PPO Training
----------------

Launch synchronous PPO training on LIBERO-Spatial from the repository root:

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh \
     libero_spatial_ppo_openpi_pi05_duort \
     actor.model.model_path=./RLinf-Pi05-LIBERO-SFT

This starts the FSDP actor, DuoRT rollout workers, and LIBERO environment workers. At the end of every training step, RLinf broadcasts updated actor weight buckets into DuoRT's static CUDA-Graph buffers in place without rebuilding graphs.

The launcher writes logs and TensorBoard events under ``logs/<timestamp>-libero_spatial_ppo_openpi_pi05_duort/``. Track ``env/success_once`` for task success and ``train/actor/importance_sampling_weight`` (expected near ``1.0``) for rollout-actor numerical agreement; see :doc:`Training Metrics <../../reference/metrics>`.

Run Standalone and RTC Evaluation
---------------------------------

To evaluate a PI0.5 checkpoint synchronously on LIBERO-Spatial with DuoRT, run:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_openpi_pi05_eval \
     env.eval.total_num_envs=128 \
     rollout.rollout_backend=duort \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT \
     +rollout.duort.max_batch_size=16

On Ada or Hopper GPUs, append ``+rollout.duort.fast_precision=fp8`` to run the Fast action expert in FP8.

To run asynchronous Real-Time Control (RTC) evaluation, where ``bootstrap`` waits for fresh VLM features and ``replan`` steps denoise immediately from the latest cached VLM features, launch ``libero_spatial_eval_pi05_RTC``:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_eval_pi05_RTC \
     rollout.rollout_backend=duort \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT \
     rollout.model.openpi.rtc_enabled=False \
     +rollout.duort.rtc_async_slow=True

When evaluation finishes, the terminal prints the final metric table (including ``eval/success_once``, ``eval/success_at_end``, and ``eval/num_trajectories``) and writes logs under ``logs/<timestamp>-<config-name>/``.

.. note::

   ``evaluations/libero/libero_spatial_eval_pi05_RTC.yaml`` places workers on GPU ``1`` by default. On a single-GPU machine, append ``'~cluster.component_placement' '+cluster.component_placement={actor:0,env:0,rollout:0}'`` to the command above. See :doc:`Real-Time Control (RTC) <../rtc>` and :doc:`LIBERO Evaluation <../../evaluations/guides/libero>` for the RTC pipeline and evaluation metrics.
