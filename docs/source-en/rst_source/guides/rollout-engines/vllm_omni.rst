vLLM-Omni Rollout Backend
=========================

RLinf connects to an external `vLLM-Omni <https://github.com/vllm-project/vllm-omni>`_ server for embodied π₀.₅ PPO training and standalone evaluation. FSDP actor training and simulation stay in RLinf, while rollout queries ``vllm serve --omni`` over HTTP and synchronizes updated weights after each training step.

See :doc:`Session Server Architecture <../../concepts/session_server_architecture>` and :doc:`Session Server <../session_server>` for how the session server data plane works.

Prerequisites
-------------

You need a Linux host with NVIDIA GPUs and two separate Python virtual environments to avoid PyTorch and Transformers version conflicts between OpenPI and vLLM-Omni:

- **RLinf training environment**: runs actor training, LIBERO environments, and the CPU session server.
- **vLLM-Omni serving environment**: runs ``vllm serve --omni`` with RL policy serving and Weight Transfer Engine (WTE) routes enabled.

.. _vllm-omni-installation-en:

Installation
------------

Step 1: Install RLinf, OpenPI, and LIBERO
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Follow :doc:`Installation <../../start/installation>` to set up the OpenPI and LIBERO environment:

.. code-block:: bash

   pip install rlinf-cli
   rlinf install \
     --install-rlinf \
     embodied \
     --model openpi \
     --env libero
   source .venv/bin/activate

Step 2: Set Up the vLLM-Omni Serving Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Follow the `vLLM-Omni installation guide <https://vllm-omni.readthedocs.io/en/latest/getting_started/installation/>`_ to create a second environment with RL policy serving and WTE support, then verify the CLI:

.. code-block:: bash

   uv venv /path/to/vllm-omni-venv --python 3.12
   source /path/to/vllm-omni-venv/bin/activate
   uv pip install vllm
   git clone https://github.com/vllm-project/vllm-omni.git
   cd vllm-omni
   uv pip install --no-build-isolation -e .
   vllm serve --help

Prepare the Checkpoint
----------------------

Download the π₀.₅ LIBERO SFT checkpoint and set ``actor.model.model_path`` to that directory so both the actor and server use identical weights and normalization statistics:

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir /path/to/RLinf-Pi05-LIBERO-SFT

Launch the Serving Process
--------------------------

Start ``vllm serve`` on the serving GPU before training (or set ``rollout.vllm_omni.auto_launch: true`` to let RLinf manage it), then confirm RL capabilities respond:

.. code-block:: bash

   VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
   VLLM_OMNI_PI05_COMPILE=0 \
   /path/to/vllm-omni-venv/bin/vllm serve \
     /path/to/RLinf-Pi05-LIBERO-SFT \
     --omni \
     --host 127.0.0.1 \
     --port 8100 \
     --enforce-eager \
     --disable-log-stats \
     --weight-transfer-config '{"backend": "ipc"}'

   curl -sf http://127.0.0.1:8100/v1/rl/capabilities

.. warning::

   CUDA IPC weight transfer uses pickle deserialization on the server. Set ``VLLM_ALLOW_INSECURE_SERIALIZATION=1`` with ``weight_transfer_backend: ipc``, and bind the serving port to localhost or a trusted cluster interface.

Configure RLinf
---------------

In your OpenPI π₀.₅ PPO config (such as ``examples/embodiment/config/libero_goal_ppo_openpi_pi05.yaml``), switch the weight syncer default to ``bucket_syncer`` and configure the vLLM-Omni backend:

.. code-block:: yaml

   defaults:
     - weight_syncer/bucket_syncer@weight_syncer

   algorithm:
     recompute_logprobs: True
     importance_sampling_fix: True
     importance_sampling_clip: 2.0

   rollout:
     rollout_backend: vllm_omni
     enable_offload: False
     vllm_omni:
       server_url: "http://127.0.0.1:8100"
       weight_transfer_backend: "ipc"

Keep ``algorithm.recompute_logprobs: True`` and ``algorithm.importance_sampling_fix: True`` together because the external server has no critic value head (see :doc:`PPO <../../reference/algorithms/ppo>`). RLinf enables the session server and scores actor critic values automatically.

.. dropdown:: Optional ``rollout.vllm_omni`` settings

   .. list-table::
      :header-rows: 1
      :widths: 34 16 50

      * - Key
        - Default
        - Purpose
      * - ``rollout.vllm_omni.server_urls``
        - ``null``
        - Endpoint list when scaling across multiple servers.
      * - ``rollout.vllm_omni.auto_launch``
        - ``False``
        - Spawn one local ``vllm serve --omni`` process per rollout rank at startup.
      * - ``rollout.vllm_omni.server_bin``
        - ``"vllm"``
        - Server executable for ``auto_launch: true``; set to ``/path/to/vllm-omni-venv/bin/vllm`` across separate virtual environments.
      * - ``rollout.vllm_omni.deploy_config``
        - ``null``
        - Optional Pi0.5 deploy YAML path; passes ``--weight-transfer-config`` when omitted.
      * - ``rollout.vllm_omni.ipc_device_index`` / ``ipc_device_indices``
        - ``0`` / ``null``
        - CUDA device index (or per-rank list) for WTE IPC handles.
      * - ``rollout.vllm_omni.expected_policy_version``
        - ``null``
        - Optional policy version verified during standalone evaluation.
      * - ``rollout.vllm_omni.image_transport_dtype``
        - ``"float16"``
        - Image precision sent to the server (``"float16"`` or ``"float32"``).
      * - ``rollout.vllm_omni.timeout``
        - ``120.0``
        - Control HTTP timeout in seconds.

Run Training and Evaluation
---------------------------

Start training or standalone evaluation from the RLinf environment:

.. code-block:: bash

   # PPO training
   bash examples/embodiment/run_embodiment.sh <your-vllm-omni-config>

   # Standalone evaluation against a running server
   bash examples/embodiment/run_embodiment.sh <your-vllm-omni-config> runner.only_eval=True

Watch ``env/success_once`` for task completion, ``actor/rollout_train_logprob_gap`` (near 0.001–0.01), and ``actor/importance_sampling_weight`` (near 1.0).

If you pass ``runner.ckpt_path`` in standalone evaluation, start ``vllm serve`` with ``--weight-transfer-config`` enabled.

Benchmark Comparison
--------------------

RLinf's SGLang embodied backend supports ``cosmos3`` and ``dreamzero`` rather than OpenPI, so Hugging Face rollout is the matched π₀.₅ baseline below (3× RTX 3090, 8-step LIBERO-Goal PPO on ``RLinf/RLinf-Pi05-LIBERO-SFT``, eager mode, 8 parallel environments, and 40 chunks per step):

.. list-table::
   :header-rows: 1
   :widths: 26 14 14 14 16 16

   * - Backend
     - Policy forward (s)
     - Rollout (s)
     - Weight sync (s)
     - Mean success (steps 1–8)
     - Mean logprob gap
   * - Hugging Face
     - 57.33
     - 81.38
     - 1.92
     - 65.6%
     - 0.0042
   * - vLLM-Omni (SessionServer)
     - 32.67
     - 66.09
     - 2.06
     - 75.0%
     - 0.0049

Timings average steps 2–8 (excluding step-1 warmup). vLLM-Omni delivers **1.75× policy forward throughput** and **1.23× rollout throughput** with matching critic convergence (value loss drops 0.220 → 0.037 vs 0.370 → 0.055). In critic-based PPO, scoring critic values on the FSDP actor adds 96.68 s per step (vs 0.04 s with Hugging Face's inline value head, 398.91 s vs 316.91 s total), which critic-free GRPO avoids.
