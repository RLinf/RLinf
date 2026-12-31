Search-R1 RL Training
=====================

Reproduce `Search-R1 <https://arxiv.org/abs/2503.09516>`__ in RLinf, training LLMs with multi-turn reinforcement learning to answer questions using a built-in Wiki-2018 retrieval environment. RLinf runs Qwen2.5-3B 55% faster than the original implementation on 8×H100 and cuts GLM-4.7-Flash step time in half with 2-node asynchronous training.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      Qwen2.5-3B-Instruct · GLM-4.7-Flash

   .. grid-item-card:: Algorithm
      :text-align: center

      GRPO · PPO · Async Multi-Turn RL

   .. grid-item-card:: Tools
      :text-align: center

      Built-in Wiki-2018 env (Qdrant / FAISS)

   .. grid-item-card:: Hardware
      :text-align: center

      8×H100 · 8×A100 · 2×8 A100

| **What you'll do:** install & download the Wiki-2018 corpus → download model & dataset → launch ``rlinf train`` → monitor reward and step time.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · :doc:`Multi-node guide </rst_source/guides/multi_node>` (2-node runs) · :doc:`Async Agentic RL </rst_source/guides/async_agentic>` (async tuning).

.. _searchr1-setup:
.. _searchr1-retriever:
.. _searchr1-glm:
.. _searchr1-async:

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__. Start with Tab 1 to install dependencies and download the Wiki-2018 corpus before launching any run.

.. tab-set::

   .. tab-item:: 1. Install & Wiki-2018 Retriever
      :sync: searchr1-retriever

      RLinf ships a built-in retrieval environment supporting Qdrant (recommended) and FAISS with `intfloat/e5-base-v2 <https://huggingface.co/intfloat/e5-base-v2>`__. Qdrant runs on CPU, and the E5 encoder defaults to CPU so training GPUs stay free.

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate
         uv pip install qdrant-client==1.16.2

      **2. Download Corpus & Encoder (Qdrant, recommended)**

      .. code-block:: bash

         hf download --repo-type dataset RLinf/Wiki-2018-Corpus --local-dir ./Wiki-2018-Corpus
         chmod +x ./Wiki-2018-Corpus/qdrant/qdrant
         hf download intfloat/e5-base-v2 --local-dir ./e5-base-v2

      Single-node ``rlinf train`` and ``rlinf eval`` launch Qdrant and the E5 encoder automatically from ``./Wiki-2018-Corpus`` and ``./e5-base-v2``, and stop them on exit.

      **3. Resident Server (optional; required for 2-node runs)**

      To keep the retriever loaded across runs or share it across nodes, start one resident server on port ``8000``:

      .. code-block:: bash

         rlinf env serve --config searchr1/train_qwen2.5 --port 8000

      Wait until ``curl -fsS http://127.0.0.1:8000/health`` succeeds, then attach a job with ``env.train.endpoint=http://127.0.0.1:8000`` for training or ``env.eval.endpoint=http://127.0.0.1:8000`` for evaluation (replace ``127.0.0.1`` with the server IP from ``hostname -I`` for remote nodes).

      .. dropdown:: Custom paths, accelerator encoding, Qdrant container, and FAISS backend

         **Custom paths & accelerator encoding:** Override ``env.train.corpus_dir`` and ``env.train.retriever_model`` (or ``env.eval.*`` for evaluation) if your files live elsewhere. To encode queries on a GPU or Ascend NPU, pass ``env.train.encoder_device=cuda:0`` or ``env.train.encoder_device=npu:0``.

         **Containerized or external Qdrant:** Attach a ``qdrant`` container sandbox in YAML (see :doc:`Serve and Isolate Environments </rst_source/guides/env_server>`) or pass ``env.train.qdrant_url=http://127.0.0.1:6333`` to connect to an existing Qdrant service.

         **FAISS backend:** Install ``faiss-cpu`` (or ``faiss-gpu``) and point ``env.train.corpus_dir`` at a directory containing your FAISS ``.index`` file and ``wiki_corpus.jsonl`` to select FAISS automatically.

         **Custom index build:** Edit paths in ``examples/agent/tools/search_local_server_qdrant/build_index.sh`` (or the FAISS sibling under ``search_local_server_faiss/``) and run it:

         .. code-block:: bash

            bash examples/agent/tools/search_local_server_qdrant/build_index.sh

         .. warning::

            Building a Qdrant index replaces the selected collection. Choose a new collection name to preserve an existing index.

         References: `Search-R1 <https://github.com/PeterGriffinJin/Search-R1>`__, `ASearcher <https://github.com/inclusionAI/ASearcher>`__, `Qdrant optimization guide <https://qdrant.tech/documentation/guides/optimize/>`__.

   .. tab-item:: 2. Qwen2.5-3B (GRPO / PPO / FSDP)
      :sync: searchr1-qwen

      Complete Tab 1 first.

      **1. Download**

      Download `Qwen2.5-3B-Instruct <https://huggingface.co/Qwen/Qwen2.5-3B-Instruct>`__ and `RLinf/Search-R1-Data <https://huggingface.co/datasets/RLinf/Search-R1-Data>`__:

      .. code-block:: bash

         hf download Qwen/Qwen2.5-3B-Instruct --local-dir ./Qwen2.5-3B-Instruct
         hf download --repo-type dataset RLinf/Search-R1-Data --local-dir ./Search-R1-Data

      **2. Launch (Megatron GRPO)**

      Launch ``examples/agent/searchr1/config/train_qwen2.5.yaml`` (append ``env.train.endpoint=http://127.0.0.1:8000`` to reuse a resident server):

      .. code-block:: bash

         rlinf train searchr1/train_qwen2.5 \
           rollout.model.model_path=./Qwen2.5-3B-Instruct \
           'data.train_data_paths=["./Search-R1-Data/train.jsonl"]'

      .. dropdown:: PPO, FSDP GRPO, checkpoint export, and evaluation

         **Megatron PPO** (``examples/agent/searchr1/config/train_qwen2.5_ppo.yaml``): saves both ``actor`` and ``critic`` under each ``global_step_xxx``; set ``runner.resume_dir`` to resume both.

         **FSDP GRPO** (``examples/agent/searchr1/config/train_qwen2.5_fsdp.yaml``): uses dynamic rollout batches and trajectory packing to avoid recomputing shared prefixes across turns.

         .. code-block:: bash

            rlinf train searchr1/train_qwen2.5_ppo \
              rollout.model.model_path=./Qwen2.5-3B-Instruct 'data.train_data_paths=["./Search-R1-Data/train.jsonl"]'
            rlinf train searchr1/train_qwen2.5_fsdp \
              rollout.model.model_path=./Qwen2.5-3B-Instruct 'data.train_data_paths=["./Search-R1-Data/train.jsonl"]'

         **Export checkpoints to Hugging Face:** Replace ``<megatron_ckpt_dir>``, ``<middle_file_dir>``, and ``<hf_output_dir>`` with your actor checkpoint, temporary middle-file, and output directories (for Megatron, copy tokenizer JSON files from the base model afterward):

         .. code-block:: bash

            # Megatron
            python -m rlinf.utils.ckpt_convertor.megatron_convertor.convert_mg_to_middle_file \
              --load-path "<megatron_ckpt_dir>" --save-path "<middle_file_dir>" --model qwen_2.5_3b \
              --tp-size 1 --ep-size 1 --pp-size 1 --te-ln-linear-qkv true --te-ln-linear-mlp_fc1 true \
              --te-extra-state-check-none true --use-gpu-num 0 --process-num 16
            python -m rlinf.utils.ckpt_convertor.megatron_convertor.convert_middle_file_to_hf \
              --load-path "<middle_file_dir>" --save-path "<hf_output_dir>" --model qwen_2.5_3b --use-gpu-num 0 --process-num 16

         .. code-block:: bash

            # FSDP
            python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
              convertor.train_config_path=./examples/agent/searchr1/config/train_qwen2.5_fsdp.yaml \
              convertor.ckpt_path=./logs/checkpoints/global_step_xxx/actor/model_state_dict/full_weights.pt \
              convertor.save_path=./hf_model

         **Standalone evaluation** (uses ``examples/agent/searchr1/config/eval_qwen2.5.yaml``):

         .. code-block:: bash

            rlinf eval searchr1/eval_qwen2.5 \
              rollout.model.model_path=./hf_model 'data.val_data_paths=["./Search-R1-Data/eval.jsonl"]'

   .. tab-item:: 3. GLM-4.7-Flash
      :sync: searchr1-glm

      Complete Tab 1 first. GLM-4.7-Flash (MoE, ~3B active parameters) renders chat-message prompts with GLM's template. Convert Search-R1-Data prompts from Qwen strings into ``[{"role": "system", ...}, {"role": "user", ...}]`` lists and save the result to ``./Search-R1-Data/searchr1_train_glm.jsonl`` (keep ``solutions`` unchanged; drop the ``<think>`` instruction when thinking is disabled).

      **1. Download**

      .. code-block:: bash

         hf download zai-org/GLM-4.7-Flash --local-dir ./GLM-4.7-Flash
         hf download --repo-type dataset RLinf/Search-R1-Data --local-dir ./Search-R1-Data

      **2. Launch (Single-Node 8×A100-80G)**

      Launch ``examples/agent/searchr1/config/train_glm4.7_flash.yaml`` (loads Hugging Face weights directly):

      .. code-block:: bash

         rlinf train searchr1/train_glm4.7_flash \
           rollout.model.model_path=./GLM-4.7-Flash \
           'data.train_data_paths=["./Search-R1-Data/searchr1_train_glm.jsonl"]'

      .. dropdown:: 2-node server mode (2×8 A100) and parallelism notes

         Set up a 2-node Ray cluster (:doc:`Multi-node guide </rst_source/guides/multi_node>`, unique ``RLINF_NODE_RANK`` per node) and start a resident retrieval server on node 0 (Tab 1). Launch ``examples/agent/searchr1/config/train_glm4.7_flash_2node_server.yaml`` (``cluster.num_nodes: 2``) from the head node, replacing ``127.0.0.1`` with node 0's IP from ``hostname -I``:

         .. code-block:: bash

            rlinf train searchr1/train_glm4.7_flash_2node_server \
              rollout.model.model_path=./GLM-4.7-Flash \
              'data.train_data_paths=["./Search-R1-Data/searchr1_train_glm.jsonl"]' \
              env.train.endpoint=http://127.0.0.1:8000

         **Tokenizer & parser:** Keep ``agentloop.agentic_tokenizer`` aligned with ``rollout.sglang.tool_call_parser`` (both ``glm47``).

         **Parallelism constraints:** Keep ``rollout.cuda_graph_max_bs`` at least as large as per-rank ``max_running_requests``. For 2-node runs, assign equal rollout GPUs per node with TP×PP dividing the per-node count, enable ``enable_dp_attention: True`` when DP > 1, and restrict ``NCCL_IB_HCA`` if cross-node RoCE/IB spans subnets.

   .. tab-item:: 4. Async Training
      :sync: searchr1-async

      Overlap rollout and training across **2 nodes of 8×A100-80G** (``cluster.num_nodes: 2``): Megatron actor on node 0 and SGLang server rollout on node 1. Complete Tab 1 and the **GLM-4.7-Flash** download on both nodes, start the resident retrieval server on node 0 (Tab 1), and set up the 2-node Ray cluster (:doc:`Multi-node guide </rst_source/guides/multi_node>`).

      **Launch (2×8 A100 Async)**

      Launch ``examples/agent/searchr1/config/train_glm4.7_flash_2node_async.yaml`` from the head node, replacing ``127.0.0.1`` with node 0's IP from ``hostname -I``:

      .. code-block:: bash

         rlinf train searchr1/train_glm4.7_flash_2node_async \
           rollout.model.model_path=./GLM-4.7-Flash \
           'data.train_data_paths=["./Search-R1-Data/searchr1_train_glm.jsonl"]' \
           env.train.endpoint=http://127.0.0.1:8000

      See :doc:`Async Agentic RL </rst_source/guides/async_agentic>` for buffer, staleness, pause-mode, and resume tuning, and :doc:`Session Server </rst_source/guides/session_server>` for session-server runs (including a single-node 8-GPU FSDP2 config).

Visualization and Results
-------------------------

Inspect reward and step-time curves with ``tensorboard --logdir ./logs``; see :doc:`Training metrics </rst_source/reference/metrics>` for W&B/SwanLab and metric definitions.

.. list-table:: **Search-R1 reference results**
   :header-rows: 1
   :widths: 24 16 14 14 32

   * - Setup
     - Hardware
     - Step time
     - Throughput
     - Key outcome
   * - Qwen2.5-3B (GRPO)
     - 8×H100
     - 55% faster
     - —
     - Matches original reward (vs 133 s/step baseline); PPO/GRPO match on 8×A800 (batch 1024).
   * - GLM-4.7-Flash (Sync)
     - 8×A100-80G
     - ~870 s
     - —
     - Reward 0.28 → 0.54, turns 1.7 → 2.0 over 100 steps (400 updates, 512×4).
   * - GLM-4.7-Flash (Sync)
     - 2×8 A100-80G
     - 278.6 s
     - 1159 tok/s
     - Reward 0.25–0.47, ``ratio_abs`` 0.052–0.062 (steps 2–19, 128×4).
   * - GLM-4.7-Flash (Async)
     - 2×8 A100-80G
     - **139.0 s**
     - **2024 tok/s**
     - **1.75× throughput**, staleness 1.3–1.4, reward 0.26–0.42, ``ratio_abs`` 0.053–0.063.

.. raw:: html

   <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;">
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/searchr1.png" style="width: 100%;"/><p><em>Qwen2.5-3B-Instruct reward &amp; step time in RLinf</em></p></div>
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/qwen_searchr1_ppo_grpo_reward.png" style="width: 100%; max-width: 410px;"/><p><em>Qwen2.5-3B GRPO (orange) vs PPO (blue) on 8×A800</em></p></div>
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_reward.png" style="width: 100%;"/><p><em>GLM-4.7-Flash trajectory reward (8×A100, 400 updates)</em></p></div>
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_step_time.png" style="width: 100%;"/><p><em>GLM-4.7-Flash sync vs async step time (2×8 A100)</em></p></div>
   </div>

.. dropdown:: Additional training curves and async limit-tuning plots

   .. raw:: html

      <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;">
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/searchr1_orig_impl_time.png" style="width: 100%;"/><p><em>Original Search-R1 step time</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_length.png" style="width: 100%;"/><p><em>GLM-4.7-Flash total sequence length</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_time.png" style="width: 100%;"/><p><em>GLM-4.7-Flash time per rollout step</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_turn.png" style="width: 100%;"/><p><em>GLM-4.7-Flash turns per trajectory</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_reward_walltime.png" style="width: 100%;"/><p><em>Async reward vs wall-clock time</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_reward_step.png" style="width: 100%;"/><p><em>Async trajectory reward per step</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_ratio_abs.png" style="width: 100%;"/><p><em>Async rollout-training ratio_abs</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_cap_step_time.png" style="width: 100%;"/><p><em>In-flight cap 77 vs 160: step time</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_cap_staleness.png" style="width: 100%;"/><p><em>In-flight cap 77 vs 160: staleness</em></p></div>
        <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/qwen_searchr1_async_buffer_step_time.png" style="width: 100%;"/><p><em>Qwen2.5-1.5B buffer cap 1×B vs 2×B: step time (11 s vs 3.94 s)</em></p></div>
        <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/qwen_searchr1_async_buffer_size.png" style="width: 100%;"/><p><em>Qwen2.5-1.5B buffer cap 1×B vs 2×B: buffer size</em></p></div>
      </div>
