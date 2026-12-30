rStar2 RL
=========

Reproduce the multi-turn code-execution RL experiments from `rStar2-Agent: Agentic Reasoning Technical Report <https://arxiv.org/abs/2508.20722>`__ in RLinf, training Qwen2.5-7B-Instruct to solve math problems with a built-in sandboxed Python environment. After 150 steps, RLinf reaches **45.79** average accuracy across AIME 24, AIME 25, and Math 500.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      Qwen2.5-7B-Instruct

   .. grid-item-card:: Algorithm
      :text-align: center

      GRPO (multi-turn tool RL)

   .. grid-item-card:: Tools
      :text-align: center

      Sandboxed Python env · Math-Verify

   .. grid-item-card:: Hardware
      :text-align: center

      8×H100 (Megatron)

| **What you'll do:** install deps → download model & prepare dataset → launch ``rlinf train``.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · ``bwrap`` (bubblewrap) or Docker for sandboxed Python execution.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__.

.. tab-set::

   .. tab-item:: Qwen2.5-7B-Instruct (Megatron · 8×H100)

      **1. Install**

      Install the agentic environment and math reward packages:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate
         uv pip install math-verify sympy pylatexenc

      **2. Download and Prepare Data**

      Download the base model and generate the processed training dataset (saved to ``./dapo/train.jsonl``):

      .. code-block:: bash

         hf download Qwen/Qwen2.5-7B-Instruct --local-dir ./Qwen2.5-7B-Instruct
         python examples/agent/rstar2/data_process/process_train_dataset.py

      **3. Launch**

      RLinf starts and stops the sandboxed Python environment automatically with the run. Launch ``rstar2-qwen2.5-7b-megatron.yaml`` with the model and dataset paths:

      .. code-block:: bash

         rlinf train rstar2/rstar2-qwen2.5-7b-megatron \
           rollout.model.model_path=./Qwen2.5-7B-Instruct \
           'data.train_data_paths=["./dapo/train.jsonl"]'

      .. dropdown:: Advanced configuration (optional)

         **Sandbox backend:** The default config isolates Python execution in ``bwrap`` with networking disabled. Pass ``sandboxes.python_exec.type=container`` to run in Docker (default image ``python:3.11-slim``) on hosts without ``bwrap`` user namespaces, or ``sandboxes.python_exec.type=local`` for trusted local debugging without OS isolation. See :doc:`Serve and Isolate Environments </rst_source/guides/env_server>` for image, CPU, and memory limits.

         **Resident execution server:** To share one Python execution server across jobs or place it on dedicated CPU nodes, serve it once and pass ``env.train.endpoint=http://127.0.0.1:8000`` (replace ``127.0.0.1`` with the server IP for remote nodes):

         .. code-block:: bash

            rlinf env serve --config rstar2/rstar2-qwen2.5-7b-megatron --port 8000

         When customizing ``examples/agent/rstar2/config/rstar2-qwen2.5-7b-megatron.yaml``, keep ``algorithm.recompute_logprobs: False`` and ``algorithm.shuffle_rollout: False``.

Visualization and Results
-------------------------

Track reward and response-length curves in TensorBoard (``tensorboard --logdir ../results``), or see :doc:`Training metrics </rst_source/reference/metrics>` for W&B/SwanLab and metric definitions.

The figures and table below compare RLinf and Verl after 150 training steps with default settings.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rstar2-RLinf-7b.jpg
   :width: 80%
   :align: center
   :alt: Qwen2.5-7B-Instruct in RLinf

   Qwen2.5-7B-Instruct in RLinf

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rstar2-Verl-7b.jpg
   :width: 80%
   :align: center
   :alt: Qwen2.5-7B-Instruct in Verl

   Qwen2.5-7B-Instruct in Verl

.. list-table:: **7B model results (150 steps)**
   :header-rows: 1
   :widths: 35 15 15 15 20

   * - Engine
     - AIME 24
     - AIME 25
     - Math 500
     - Average
   * - `RLinf <https://github.com/RLinf/RLinf>`_
     - **33.65**
     - 24.11
     - **79.60**
     - **45.79**
   * - `Verl <https://github.com/volcengine/verl>`_
     - 31.77
     - **25.94**
     - 76.20
     - 44.64

**Reference:** `rStar2 & veRL-SGLang <https://github.com/volcengine/verl/pull/3397>`__.
