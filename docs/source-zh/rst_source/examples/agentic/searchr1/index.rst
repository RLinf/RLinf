Search-R1 强化学习训练
======================

在 RLinf 中复现 `Search-R1 <https://arxiv.org/abs/2503.09516>`__ 的多轮搜索强化学习实验，训练大语言模型调用内置 Wiki-2018 检索环境回答问题。在 8×H100 上训练 Qwen2.5-3B 比原版实现快 55%，两节点异步训练能把 GLM-4.7-Flash 单步耗时减半。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Qwen2.5-3B-Instruct · GLM-4.7-Flash

   .. grid-item-card:: 算法
      :text-align: center

      GRPO · PPO · 异步多轮 RL

   .. grid-item-card:: 工具
      :text-align: center

      内置 Wiki-2018 检索环境（Qdrant / FAISS）

   .. grid-item-card:: 硬件
      :text-align: center

      8×H100 · 8×A100 · 2×8 A100

| **你将完成：** 安装环境并下载 Wiki-2018 语料 → 下载模型与数据 → 运行 ``rlinf train`` → 观察 reward 与步耗时。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · :doc:`多机训练指南 </rst_source/guides/multi_node>`\ （两节点运行） · :doc:`异步 Agent RL </rst_source/guides/async_agentic>`\ （异步调优）。

.. _searchr1-setup:
.. _searchr1-retriever:
.. _searchr1-glm:
.. _searchr1-async:

安装与运行
----------

中国大陆用户在 ``rlinf install`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。启动训练前，先在标签页 1 完成安装并下载 Wiki-2018 语料。

.. tab-set::

   .. tab-item:: 1. 安装与检索服务
      :sync: searchr1-retriever

      RLinf 内置支持 Qdrant（推荐）与 FAISS 两种检索后端，配合 `intfloat/e5-base-v2 <https://huggingface.co/intfloat/e5-base-v2>`__ 编码。Qdrant 运行在 CPU 上，E5 编码器也默认使用 CPU，避免占用训练卡显存。

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install agentic && source .venv/bin/activate
         uv pip install qdrant-client==1.16.2

      **2. 下载语料与编码器（Qdrant，推荐）**

      .. code-block:: bash

         hf download --repo-type dataset RLinf/Wiki-2018-Corpus --local-dir ./Wiki-2018-Corpus
         chmod +x ./Wiki-2018-Corpus/qdrant/qdrant
         hf download intfloat/e5-base-v2 --local-dir ./e5-base-v2

      单机运行 ``rlinf train`` 或 ``rlinf eval`` 时，RLinf 自动读取 ``./Wiki-2018-Corpus`` 与 ``./e5-base-v2`` 拉起 Qdrant 和编码器，并在退出时清理进程。

      **3. 常驻检索服务（可选；两节点运行必需）**

      如需在多次任务间复用检索服务或跨节点共享，在 ``8000`` 端口启动一个常驻服务：

      .. code-block:: bash

         rlinf env serve --config searchr1/train_qwen2.5 --port 8000

      待 ``curl -fsS http://127.0.0.1:8000/health`` 返回正常后，训练时传入 ``env.train.endpoint=http://127.0.0.1:8000``，评测时传入 ``env.eval.endpoint=http://127.0.0.1:8000`` 接入（跨机时将 ``127.0.0.1`` 替换为 ``hostname -I`` 查到的服务节点 IP）。

      .. dropdown:: 自定义路径、加速卡编码、容器化 Qdrant 与 FAISS 后端

         **自定义路径与加速卡编码：** 如果语料或 E5 模型放在其他目录，覆盖 ``env.train.corpus_dir`` 与 ``env.train.retriever_model``\ （评测对应 ``env.eval.*``）。如需用 GPU 或 Ascend NPU 编码查询，追加 ``env.train.encoder_device=cuda:0`` 或 ``env.train.encoder_device=npu:0``。

         **容器化或外部 Qdrant：** 可在 YAML 中为环境挂载 ``qdrant`` 容器沙箱（见 :doc:`环境服务与隔离 </rst_source/guides/env_server>`），或传入 ``env.train.qdrant_url=http://127.0.0.1:6333`` 连接已有 Qdrant 服务。

         **FAISS 后端：** 安装 ``faiss-cpu``\ （或 ``faiss-gpu``），将 ``env.train.corpus_dir`` 指向包含 FAISS ``.index`` 文件与 ``wiki_corpus.jsonl`` 的目录即可自动切换。

         **自建索引：** 修改 ``examples/agent/tools/search_local_server_qdrant/build_index.sh``\ （FAISS 脚本位于 ``search_local_server_faiss/``）中的路径后运行：

         .. code-block:: bash

            bash examples/agent/tools/search_local_server_qdrant/build_index.sh

         .. warning::

            构建 Qdrant 索引会覆盖同名 collection。如需保留已有索引，请指定新的 collection 名称。

         参考：`Search-R1 <https://github.com/PeterGriffinJin/Search-R1>`__、`ASearcher <https://github.com/inclusionAI/ASearcher>`__、`Qdrant 优化文档 <https://qdrant.tech/documentation/guides/optimize/>`__。

   .. tab-item:: 2. Qwen2.5-3B（GRPO / PPO / FSDP）
      :sync: searchr1-qwen

      先完成标签页 1。

      **1. 下载模型与数据**

      下载 `Qwen2.5-3B-Instruct <https://huggingface.co/Qwen/Qwen2.5-3B-Instruct>`__ 和 `RLinf/Search-R1-Data <https://huggingface.co/datasets/RLinf/Search-R1-Data>`__：

      .. code-block:: bash

         hf download Qwen/Qwen2.5-3B-Instruct --local-dir ./Qwen2.5-3B-Instruct
         hf download --repo-type dataset RLinf/Search-R1-Data --local-dir ./Search-R1-Data

      **2. 启动训练（Megatron GRPO）**

      运行 ``examples/agent/searchr1/config/train_qwen2.5.yaml``\ （复用常驻服务时追加 ``env.train.endpoint=http://127.0.0.1:8000``）：

      .. code-block:: bash

         rlinf train searchr1/train_qwen2.5 \
           rollout.model.model_path=./Qwen2.5-3B-Instruct \
           'data.train_data_paths=["./Search-R1-Data/train.jsonl"]'

      .. dropdown:: PPO、FSDP GRPO 及 checkpoint 导出与评测

         **Megatron PPO**\ （``examples/agent/searchr1/config/train_qwen2.5_ppo.yaml``）：在每个 ``global_step_xxx`` 下同时保存 ``actor`` 和 ``critic``，设置 ``runner.resume_dir`` 即可一并恢复。

         **FSDP GRPO**\ （``examples/agent/searchr1/config/train_qwen2.5_fsdp.yaml``）：开启动态 rollout batch 与轨迹打包，避免多轮对话重复计算共享前缀。

         .. code-block:: bash

            rlinf train searchr1/train_qwen2.5_ppo \
              rollout.model.model_path=./Qwen2.5-3B-Instruct 'data.train_data_paths=["./Search-R1-Data/train.jsonl"]'
            rlinf train searchr1/train_qwen2.5_fsdp \
              rollout.model.model_path=./Qwen2.5-3B-Instruct 'data.train_data_paths=["./Search-R1-Data/train.jsonl"]'

         **导出 Hugging Face checkpoint：** 将 ``<megatron_ckpt_dir>``、``<middle_file_dir>`` 与 ``<hf_output_dir>`` 替换为你的 actor checkpoint、中间文件与输出目录（Megatron 转换完成后，从原始模型目录复制 tokenizer JSON 文件）：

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

         **独立评测**\ （使用 ``examples/agent/searchr1/config/eval_qwen2.5.yaml``）：

         .. code-block:: bash

            rlinf eval searchr1/eval_qwen2.5 \
              rollout.model.model_path=./hf_model 'data.val_data_paths=["./Search-R1-Data/eval.jsonl"]'

   .. tab-item:: 3. GLM-4.7-Flash
      :sync: searchr1-glm

      先完成标签页 1。GLM-4.7-Flash（MoE，激活参数约 3B）用 GLM 对话模板渲染消息列表。请先将 Search-R1-Data 中按 Qwen 模板预渲染的 prompt 转为 ``[{"role": "system", ...}, {"role": "user", ...}]`` 格式，并保存为 ``./Search-R1-Data/searchr1_train_glm.jsonl``\ （保留 ``solutions`` 字段；关闭思考模式时去掉 ``<think>`` 提示句）。

      **1. 下载模型与数据**

      .. code-block:: bash

         hf download zai-org/GLM-4.7-Flash --local-dir ./GLM-4.7-Flash
         hf download --repo-type dataset RLinf/Search-R1-Data --local-dir ./Search-R1-Data

      **2. 启动训练（单机 8×A100-80G）**

      运行 ``examples/agent/searchr1/config/train_glm4.7_flash.yaml``\ （直接加载 Hugging Face 权重，无需转换）：

      .. code-block:: bash

         rlinf train searchr1/train_glm4.7_flash \
           rollout.model.model_path=./GLM-4.7-Flash \
           'data.train_data_paths=["./Search-R1-Data/searchr1_train_glm.jsonl"]'

      .. dropdown:: 两节点 server 模式（2×8 A100）与并行说明

         按 :doc:`多机训练指南 </rst_source/guides/multi_node>` 搭建 2 个节点的 Ray 集群（每个节点设置不同的 ``RLINF_NODE_RANK``），并在 node 0 启动常驻检索服务（标签页 1）。在 head 节点启动 ``examples/agent/searchr1/config/train_glm4.7_flash_2node_server.yaml``\ （``cluster.num_nodes: 2``），将 ``127.0.0.1`` 替换为 ``hostname -I`` 查到的 node 0 IP：

         .. code-block:: bash

            rlinf train searchr1/train_glm4.7_flash_2node_server \
              rollout.model.model_path=./GLM-4.7-Flash \
              'data.train_data_paths=["./Search-R1-Data/searchr1_train_glm.jsonl"]' \
              env.train.endpoint=http://127.0.0.1:8000

         **Tokenizer 与 parser：** ``agentloop.agentic_tokenizer`` 需要与 ``rollout.sglang.tool_call_parser`` 保持一致（均为 ``glm47``）。

         **并行约束：** ``rollout.cuda_graph_max_bs`` 不能小于单 rank 并发数 ``max_running_requests``。两节点运行时，每台节点分配相同的 rollout 卡数且 TP×PP 能被单机卡数整除，DP > 1 时开启 ``enable_dp_attention: True``；如果 RoCE/IB 跨机卡住，按子网限定 ``NCCL_IB_HCA``。

   .. tab-item:: 4. 异步训练
      :sync: searchr1-async

      在 **2 个 8×A100-80G 节点**\ （``cluster.num_nodes: 2``）上重叠运行 rollout 与训练：node 0 运行 Megatron actor，node 1 运行 SGLang server rollout。先在两台机器完成标签页 1 与 **GLM-4.7-Flash** 的下载，在 node 0 启动常驻检索服务（标签页 1），并按 :doc:`多机训练指南 </rst_source/guides/multi_node>` 搭建 Ray 集群。

      **启动训练（2×8 A100 异步）**

      在 head 节点启动 ``examples/agent/searchr1/config/train_glm4.7_flash_2node_async.yaml``，将 ``127.0.0.1`` 替换为 ``hostname -I`` 查到的 node 0 IP：

      .. code-block:: bash

         rlinf train searchr1/train_glm4.7_flash_2node_async \
           rollout.model.model_path=./GLM-4.7-Flash \
           'data.train_data_paths=["./Search-R1-Data/searchr1_train_glm.jsonl"]' \
           env.train.endpoint=http://127.0.0.1:8000

      缓冲、staleness、暂停模式与断点续训调优见 :doc:`异步 Agent RL </rst_source/guides/async_agentic>`；使用 Session Server（含单机 8 卡 FSDP2 示例）见 :doc:`Session Server </rst_source/guides/session_server>`。

可视化与结果
------------

运行 ``tensorboard --logdir ./logs`` 查看 reward 与步耗时曲线，W&B / SwanLab 配置与指标定义见 :doc:`训练指标 </rst_source/reference/metrics>`。

.. list-table:: **Search-R1 参考实验结果**
   :header-rows: 1
   :widths: 24 16 14 14 32

   * - 配置
     - 硬件
     - 平均步时
     - 吞吐
     - 主要结果
   * - Qwen2.5-3B（GRPO）
     - 8×H100
     - 提速 55%
     - —
     - reward 曲线与原版（133 s/步）一致；8×A800（batch 1024）上 PPO 与 GRPO 表现相当。
   * - GLM-4.7-Flash（同步）
     - 8×A100-80G
     - 约 870 s
     - —
     - 100 步（400 次更新，512×4）内 reward 从 0.28 升至 0.54，平均轮数 1.7 → 2.0。
   * - GLM-4.7-Flash（同步）
     - 2×8 A100-80G
     - 278.6 s
     - 1159 tok/s
     - reward 0.25–0.47，``ratio_abs`` 0.052–0.062（第 2–19 步，128×4）。
   * - GLM-4.7-Flash（异步）
     - 2×8 A100-80G
     - **139.0 s**
     - **2024 tok/s**
     - **吞吐提升 1.75 倍**，staleness 1.3–1.4，reward 0.26–0.42，``ratio_abs`` 0.053–0.063。

.. raw:: html

   <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;">
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/searchr1.png" style="width: 100%;"/><p><em>Qwen2.5-3B-Instruct 在 RLinf 中的 reward 与步时</em></p></div>
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/qwen_searchr1_ppo_grpo_reward.png" style="width: 100%; max-width: 410px;"/><p><em>Qwen2.5-3B GRPO（橙）与 PPO（蓝）对比（8×A800）</em></p></div>
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_reward.png" style="width: 100%;"/><p><em>GLM-4.7-Flash 轨迹 reward（8×A100，400 次更新）</em></p></div>
     <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_step_time.png" style="width: 100%;"/><p><em>GLM-4.7-Flash 同步与异步步时对比（2×8 A100）</em></p></div>
   </div>

.. dropdown:: 更多训练曲线与异步上限实验图

   .. raw:: html

      <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;">
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/searchr1_orig_impl_time.png" style="width: 100%;"/><p><em>原版 Search-R1 单步耗时</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_length.png" style="width: 100%;"/><p><em>GLM-4.7-Flash 序列总长度</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_time.png" style="width: 100%;"/><p><em>GLM-4.7-Flash 每 rollout 步耗时</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_turn.png" style="width: 100%;"/><p><em>GLM-4.7-Flash 每条轨迹轮数</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_reward_walltime.png" style="width: 100%;"/><p><em>异步 reward 随实际运行时间变化</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_reward_step.png" style="width: 100%;"/><p><em>异步每步轨迹 reward</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_ratio_abs.png" style="width: 100%;"/><p><em>异步训推 logprob 差（ratio_abs）</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_cap_step_time.png" style="width: 100%;"/><p><em>in-flight 上限 77 vs 160：步时</em></p></div>
        <div style="flex: 1 1 30%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/glm_searchr1_async_cap_staleness.png" style="width: 100%;"/><p><em>in-flight 上限 77 vs 160：staleness</em></p></div>
        <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/qwen_searchr1_async_buffer_step_time.png" style="width: 100%;"/><p><em>Qwen2.5-1.5B 缓冲上限 1×B vs 2×B：步时（11 s vs 3.94 s）</em></p></div>
        <div style="flex: 1 1 45%; text-align: center;"><img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/search_r1/qwen_searchr1_async_buffer_size.png" style="width: 100%;"/><p><em>Qwen2.5-1.5B 缓冲上限 1×B vs 2×B：缓冲大小</em></p></div>
      </div>
