用 SGLang 评测 GR00T N1.5
=======================================

概览
----------------

在 LIBERO-Spatial 上用 SGLang 或 Hugging Face 评测 GR00T N1.5。两套配置都对每项任务评测 50 次。

**前置条件：** 按照 :doc:`安装指南 </rst_source/start/installation>` 安装 ``rlinf-cli``，然后在 RLinf 仓库根目录运行命令。两个后端共用同一份 checkpoint，只需下载一次。

安装与运行
----------------

.. tab-set::

   .. tab-item:: SGLang

      RLinf 以可编辑模式安装 ``FxxxxU/sglang`` 的 ``cf565faf`` 版本。安装后，用下面两条 Git 命令将同一目录快进到 ``205811f9``，添加 GR00T N1.5 推理和 PPO rollout 支持。

      **1. 安装**

      .. code-block:: bash

         rlinf install embodied --engine sglang --env libero --venv .venv-sglang && source .venv-sglang/bin/activate
         git -C .venv-sglang/sglang-cosmos3 fetch --no-tags https://github.com/chenchaoxu7575/sglang.git 205811f97120a7fb6a201a586fd0db4d1de514d0
         git -C .venv-sglang/sglang-cosmos3 merge --ff-only FETCH_HEAD

      **2. 下载模型**

      .. code-block:: bash

         hf download RLinf/RLinf-Gr00t-SFT-Spatial --local-dir ./assets/gr00t-spatial

      **3. 启动评测**

      .. code-block:: bash

         rlinf eval libero_spatial_gr00t_eval_sglang --venv .venv-sglang \
           rollout.model.model_path="$PWD/assets/gr00t-spatial"

   .. tab-item:: Hugging Face

      用 GR00T N1.5 训练环境运行 Hugging Face 基线。

      **1. 安装**

      .. code-block:: bash

         rlinf install embodied --model gr00t --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      .. code-block:: bash

         hf download RLinf/RLinf-Gr00t-SFT-Spatial --local-dir ./assets/gr00t-spatial

      **3. 启动评测**

      .. code-block:: bash

         rlinf eval libero_spatial_gr00t_eval_hf --venv .venv \
           rollout.model.model_path="$PWD/assets/gr00t-spatial"

评测 PPO checkpoint 时，保留指向基础模型的 ``rollout.model.model_path``，在两条评测命令末尾都加上 ``runner.ckpt_path=/path/to/checkpoints/global_step_N/actor/model_state_dict/full_weights.pt``，并指定同一个权重文件。

比较两次评测结束时的 ``success_once`` 值。PPO 训练步骤见 :doc:`GR00T <../../examples/embodied/gr00t>`。
