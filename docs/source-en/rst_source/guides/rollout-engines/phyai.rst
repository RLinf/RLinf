PhyAI Rollout Backend
=====================

`PhyAI <https://github.com/mingti-org/phyai>`_ is an inference framework for
embodied models such as VLAs. RLinf integrates PhyAI in three ways:

- **PPO training**: runs a PhyAI engine inside each rollout worker for action
  sampling, while RLinf manages the LIBERO environments, FSDP actor,
  observation transforms, and weight synchronization.
- **Standalone HTTP evaluation**: serves the PI0.5 model as a separate process
  behind the PhyAI Gateway, while RLinf runs LIBERO and queries it over HTTP
  (see :ref:`phyai-http-evaluation-en`).
- **Wan world-model environment**: runs the Wan world model inside each
  environment worker, so OpenVLA-OFT trains with GRPO on rollouts that PhyAI
  generates (see :ref:`phyai-wan-world-model-en`).

Prerequisites
-------------

You need a Linux machine with NVIDIA GPUs and Python 3.12. The PI0.5 backend
supports LIBERO with synchronous PPO, and each rollout
worker uses exactly one GPU. The training path is verified on two
NVIDIA H800 80 GB GPUs with the RLinf PI0.5 LIBERO SFT checkpoint. The Wan
world-model environment has its own installation and verification notes in
:ref:`phyai-wan-world-model-en`.

.. _phyai-installation-en:

Installation
------------

From the RLinf repository root, install RLinf, OpenPI, LIBERO, and PhyAI into
one virtual environment, then activate it:

.. code-block:: bash

   pip install rlinf-cli
   rlinf install \
     --python 3.12 \
     --install-rlinf \
     embodied \
     --model openpi \
     --env libero \
     --engine phyai
   source .venv/bin/activate

What this does:

1. Installs RLinf, OpenPI, and LIBERO exactly as for the Hugging Face rollout.
2. Installs the PhyAI packages at the version RLinf is tested with, for the
   CUDA version of the installed Torch. PhyAI's own dependency list would
   replace the Torch and Transformers versions OpenPI needs, so the installer
   keeps those versions and stops if PhyAI's CUDA build does not match Torch.

Prepare the Checkpoint
----------------------

Download the PI0.5 LIBERO SFT checkpoint:

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir RLinf-Pi05-LIBERO-SFT

Then set ``actor.model.model_path`` in
``examples/embodiment/config/libero_spatial_ppo_openpi_pi05_phyai.yaml`` to the
downloaded directory. The rollout reads the same path, so PhyAI and the actor
load the same weights and normalize observations with the same statistics.
:doc:`RL on π₀ and π₀.₅ Models <../../examples/embodied/pi0>` lists the other
PI0.5 checkpoints and download mirrors.

To start from an RL training checkpoint instead, also set ``runner.ckpt_path``
to its ``.pt`` file. Each PhyAI engine loads that state dict on top of the
downloaded checkpoint, so the first rollout uses the same weights as the actor,
frozen parameters included.

Configure the Backend
---------------------

The example config already selects PhyAI. These are the lines that matter:

.. code-block:: yaml

   defaults:
     - hybrid_engines/phyai@rollout.phyai

   algorithm:
     recompute_logprobs: True
     importance_sampling_fix: True
     importance_sampling_clip: 1.0

   rollout:
     rollout_backend: phyai
     phyai:
       max_batch_size: null

``rollout.rollout_backend: phyai`` makes the training script start PhyAI
rollout workers instead of the Hugging Face ones. The ``hybrid_engines/phyai``
default supplies the kernel policy, which fixes the attention and activation
kernels PhyAI uses for PI0.5 so the numbers stay as close to the actor as the
two implementations allow. ``max_batch_size`` caps how many observations one
engine runs at once; ``null`` sizes it to the environments assigned to that
worker.

The three ``algorithm`` keys deal with the remaining difference between PhyAI
and the actor, which the next section explains.

Correct Rollout and Actor Differences
-------------------------------------

PhyAI and the FSDP actor hold the same weights, but they compute with different
kernels: paged attention, fused activations, and a different reduction order.
So when the actor scores an action that PhyAI sampled, it gets a slightly
different log-probability than PhyAI reported.

PPO measures each update against the policy that produced the data. If that
reference came from PhyAI, the kernel gap would show up in every PPO ratio and
could trigger clipping on its own. With
``recompute_logprobs``, the actor rescores every sampled action before training
and uses its own score as the reference instead. ``importance_sampling_fix``
then reweights each sample by how much more likely the actor finds the action
than PhyAI did, capped at ``importance_sampling_clip``, so the update stays
correct for data the actor did not sample itself. Keep the three keys together:
startup stops if ``importance_sampling_fix`` is on without
``recompute_logprobs``.

:doc:`PPO <../../reference/algorithms/ppo>` describes the correction and its
metrics in detail.

Run Training
------------

With the checkpoint path set, launch the example from the repository root:

.. code-block:: bash

   rlinf train libero_spatial_ppo_openpi_pi05_phyai

What this does: starts the embodied training entry point with an FSDP actor,
PhyAI rollout workers, and LIBERO environment workers. Each step collects
rollouts with PhyAI, has the actor rescore them, updates the actor, and sends
the new weights to every PhyAI engine before the next rollout.

Check the Run
-------------

The launcher writes logs under ``logs/<timestamp>-<config-name>/``. Watch
``env/success_once`` for task success. ``actor/importance_sampling_weight``
near 1 with a small ``actor/importance_sampling_clip_fraction`` means PhyAI and
the actor still agree closely; a weight drifting away from 1 means their scores
are diverging. :doc:`Training Metrics <../../reference/metrics>` defines the
remaining metrics.

.. _phyai-wan-world-model-en:

Run the Wan World Model with PhyAI
----------------------------------

PhyAI can also run the action-conditioned Wan world model used in
:doc:`Wan RL <../../examples/embodied/wan>`. With
``env.train.backend: phyai_wan``, each environment worker runs PhyAI's
``wan22_wm`` plugin in its own process. The plugin loads the same
``RLinf/RLinf-Wan-LIBERO-*`` checkpoint as the default ``wan`` backend and
runs the denoising loop and video decoding as CUDA Graphs. The OpenVLA-OFT
policy, the reward model, and GRPO stay unchanged.

Install the Wan Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the RLinf repository root, install RLinf, OpenVLA-OFT, the Wan world
model, and PhyAI into one virtual environment, then activate it:

.. code-block:: bash

   pip install rlinf-cli
   rlinf install \
     --python 3.12 \
     --install-rlinf \
     embodied \
     --model openvla-oft \
     --env wan \
     --engine phyai
   source .venv/bin/activate

What this does:

1. Installs RLinf, OpenVLA-OFT, and the Wan world model as for the default
   Wan recipe. PhyAI needs Python 3.12, and OpenVLA-OFT's TensorFlow 2.15 and
   ``tensorflow-addons`` dependencies have no Python 3.12 builds, so the
   installer uses TensorFlow 2.16.1 and skips ``tensorflow-addons``.
2. Installs the PhyAI packages at the version RLinf is tested with for this
   recipe, without changing the Torch and Transformers versions OpenVLA-OFT
   needs.

Configure and Run
~~~~~~~~~~~~~~~~~

Download the OpenVLA-OFT checkpoint and the Wan weights as described in
:doc:`Wan RL <../../examples/embodied/wan>`, then set ``actor.model.model_path``
and ``env.train.wan_wm_hf_ckpt_path`` in
``examples/embodiment/config/wan_libero_spatial_grpo_openvlaoft_phyai.yaml``.
The file differs from ``wan_libero_spatial_grpo_openvlaoft.yaml`` only in these
``env.train`` keys:

.. code-block:: yaml

   env:
     train:
       backend: phyai_wan
       enable_offload: False
       use_cuda_graph: True
       vae_max_batch_size: 8

``backend: phyai_wan`` selects the PhyAI world model. With PhyAI, the world
model uses about 16.5 GB of GPU memory per worker, so ``enable_offload: False``
keeps it on the GPU next to the actor and rollout instead of moving it to the
CPU after every rollout. ``use_cuda_graph`` records the denoising loop and
video decoding once and replays them on later steps. ``vae_max_batch_size``
caps how many videos the decoder processes at once, which bounds its memory.

Launch training from the repository root:

.. code-block:: bash

   rlinf train wan_libero_spatial_grpo_openvlaoft_phyai

Compare with the Default Backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These results are measured on NVIDIA H800 80 GB GPUs with
``RLinf/RLinf-Wan-LIBERO-Spatial``.

- **Accuracy**: over 256-step rollouts driven by the same initial frames and
  actions, PhyAI frames differ from the default backend by a mean absolute
  error of 0.0069 on the ``[-1, 1]`` pixel scale. The reward model's
  probabilities correlate at 0.992, and per-frame success labels agree on
  2,044 of 2,048 frames (99.8%).
- **Speed**: on one GPU, one environment step (8 new frames per environment
  plus their rewards) takes 628 ms instead of 986 ms for 8 environments and
  1,244 ms instead of 1,939 ms for 16 environments, and peak memory drops from
  31.8 GB and 41.8 GB to about 16.5 GB.
- **Training**: in GRPO on four GPUs with 64 environments, 256 steps per
  episode, and the actor, rollout, and environment workers sharing the GPUs,
  a training step takes 123 s instead of 199 s (1.62x). The time spent in
  environment interaction drops from 86 s to 55 s, and ``env/success_once``
  matches the default backend on the first two steps.

.. _phyai-http-evaluation-en:

Evaluate Through the PhyAI HTTP Service
---------------------------------------

In this evaluation-only mode, the PI0.5 model runs as a separate inference
service decoupled from RLinf's LIBERO environments. RLinf runs the environments
and sends batched observations over HTTP to the PhyAI Gateway, while the model
server handles weight loading, observation preprocessing, and action
postprocessing.

.. code-block:: text

   RLinf evaluation -> HTTP MessagePack -> PhyAI Gateway -> model server

By default, RLinf starts a local model server and Gateway and stops them when
evaluation ends. To connect to an already deployed external service instead,
set ``rollout.phyai.gateway_url``.

Requirements and Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You need at least one NVIDIA GPU and the virtual environment from
:ref:`phyai-installation-en`, which already includes the model server and
Gateway.

By default, evaluation uses all available GPUs and starts one model server and
Gateway on the first GPU. To dedicate one or more GPUs to serving, assign
``phyai_server`` under ``cluster.component_placement`` (one service pair per
assigned GPU, called round-robin by rollout workers); see
:doc:`Placement <../../concepts/placement>`.

Download the Checkpoint and Tokenizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

HTTP evaluation requires the `LeRobot PI0.5 LIBERO checkpoint
<https://huggingface.co/lerobot/pi05_libero_finetuned_v044>`_ and the
PaliGemma tokenizer. This format differs from the RLinf/OpenPI checkpoint used
for PPO training above and cannot be mixed.

.. warning::

   The `PaliGemma repository
   <https://huggingface.co/google/paligemma-3b-pt-224>`_ is gated. Accept its
   license on Hugging Face and authenticate with ``hf auth login`` or
   ``HF_TOKEN`` before downloading. Mirrors do not bypass authentication.

Download both snapshots at the verified revisions below:

.. code-block:: bash

   hf download lerobot/pi05_libero_finetuned_v044 \
     --revision 7152f13e34c6c115d808aea0e5d08aca74eac14b \
     --local-dir ./pi05_libero_finetuned_v044
   hf download google/paligemma-3b-pt-224 \
     --revision 35e4f46485b4d07967e7e9935bc3786aad50687c \
     --local-dir ./paligemma-3b-pt-224

Run Automatic Evaluation
~~~~~~~~~~~~~~~~~~~~~~~~

Activate the PhyAI environment and launch LIBERO-Spatial evaluation from the
RLinf repository root, passing your checkpoint and tokenizer directories:

.. code-block:: bash

   source .venv/bin/activate
   rlinf eval libero/libero_spatial_pi05_eval_phyai \
     rollout.phyai.checkpoint_dir=./pi05_libero_finetuned_v044 \
     rollout.phyai.tokenizer_dir=./paligemma-3b-pt-224

The script starts a local model server and Gateway, evaluates 128 parallel
LIBERO-Spatial environments for 1 epoch (16-step action chunks), and stops both
services on exit. Requests are split by ``rollout.phyai.max_batch_size: 8`` so
1, 2, 4, or 8 GPUs work out of the box.

To avoid passing the paths on every run, edit ``checkpoint_dir`` and
``tokenizer_dir`` in
``evaluations/libero/libero_spatial_pi05_eval_phyai.yaml``.

Connect to an External Service
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the model server and Gateway already run in another environment or on
another host, pass ``rollout.phyai.gateway_url``:

.. code-block:: bash

   source .venv/bin/activate
   rlinf eval libero/libero_spatial_pi05_eval_phyai \
     rollout.phyai.gateway_url=http://127.0.0.1:30000

Configure the checkpoint and tokenizer on the external model server directly.
Keep ``server.model_name``, the Gateway's ``--backend`` flag, and RLinf's
``rollout.phyai.model_name`` identical (all default to ``pi05``). See the
`PhyAI server and Gateway documentation
<https://phyai.mintlify.app/deployment/server-gateway>`_ for standalone
deployment steps.

Check the Results
~~~~~~~~~~~~~~~~~

When evaluation finishes, the script prints the final metrics table—including
``eval/success_once``, ``eval/success_at_end``, and ``eval/num_trajectories``—
and writes logs and TensorBoard files under
``logs/<timestamp>-libero_spatial_pi05_eval_phyai/``. Auto-launched model
server and Gateway logs go to its ``phyai/`` subdirectory; see
:doc:`LIBERO Evaluation <../../evaluations/guides/libero>` for the benchmark
protocol.
