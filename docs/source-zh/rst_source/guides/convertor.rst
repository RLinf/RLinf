Checkpoint 转换
=================

RLinf 提供 Megatron-LM 和 FSDP checkpoint 转换脚本，支持将 ``.distcp`` 或 ``.pt`` 格式的 checkpoint 文件转换为 ``.safetensors`` 格式。

FSDP 转换脚本
----------------------

FSDP Checkpoint 文件结构
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FSDP checkpoint 文件结构如下：

.. code-block:: text

   experiment_name/checkpoints/
   ├── global_step_10/
   │   └── actor/
   │       ├── dcp_checkpoint/
   │       │   ├── __0_0.distcp
   │       │   ├── __1_0.distcp
   │       │   ├── __2_0.distcp
   │       │   └── __3_0.distcp
   │       └── model_state_dict/
   │           └── full_weights.pt
   └── global_step_20/
       └── …

如果 checkpoint 目录里已有 ``actor/model_state_dict/full_weights.pt``，直接把 ``runner.ckpt_path`` 指向它用于评估，或继续转换为 safetensors 格式。开启 EMA 时，这个文件存放平均权重；完整权重导出配置项见 :doc:`resume`。


将 DCP 分片转换为权重文件
~~~~~~~~~~~~~~~~~~~~~~~~~

目录中缺少 ``model_state_dict/full_weights.pt``\ （例如临时 checkpoint 或关闭了 ``actor.fsdp_config.save_full_model_weights``）时，先从 ``dcp_checkpoint/`` 提取当前模型权重。这个脚本仅支持 DCP 分片，不支持按 rank 保存的文件和 EMA 分片。

在仓库根目录执行以下命令，将 ``<dcp_path>`` 替换为 ``dcp_checkpoint/`` 目录，``<output_path>`` 替换为目标 ``.pt`` 文件路径：

.. code-block:: bash

   python rlinf/utils/ckpt_convertor/fsdp_convertor/convert_dcp_to_pt.py \
       --dcp_path <dcp_path> --output_path <output_path>



pt 格式转换到 safetensors 格式
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **直接传入训练配置运行转换（推荐）**

在仓库根目录下，通过命令行直接传入训练配置（``convertor.train_config_path``）、权重路径和输出目录：

.. code-block:: bash

   python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
       convertor.train_config_path=/path/to/train_config.yaml \
       convertor.ckpt_path=/path/to/model_state_dict/full_weights.pt \
       convertor.save_path=/path/to/save

如需只导出 LoRA adapter 权重而不合并到基础模型，追加 ``convertor.merge_lora_weighs=False``。

2. **查看保存的 safetensors 文件**

脚本运行结束后，Hugging Face 格式的模型文件保存在 ``convertor.save_path`` 目录下。

.. dropdown:: 可选：手动编辑独立转换配置 YAML

   如果手头没有训练配置 YAML，可编辑 FSDP 转换器 ``config`` 目录下的 ``fsdp_model_convertor.yaml``\ （完整路径见下方命令），确认 ``defaults``、``convertor.save_path``、``convertor.merge_lora_weighs``、``convertor.ckpt_path``、``model.model_type``、``model.model_path`` 和 ``model.is_lora``：

   .. code-block:: yaml

      defaults:
        - model/openvla_oft@model
        - override hydra/job_logging: stdout

      convertor:
        save_path: /path/to/save
        merge_lora_weighs: True
        ckpt_path: /path/to/model_state_dict/full_weights.pt

      model:
        model_type: "openvla_oft"
        model_path: "/path/to/Openvla-oft-SFT-libero-goal-traj1/"
        is_lora: True

   然后使用该配置运行转换脚本：

   .. code-block:: bash

      python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
          --config-path "$(pwd)/rlinf/utils/ckpt_convertor/fsdp_convertor/config" \
          --config-name fsdp_model_convertor

   如果自定义模型需要特殊保存逻辑，可在 FSDP 转换工具中注册对应的保存辅助函数。


Megatron 转换脚本
---------------------

使用 Megatron-Bridge 且 ``actor.megatron.save_hf_ckpt: true`` 时，定期保存已将 Hugging Face 模型文件直接写入 ``actor/hf_checkpoint/``。只有在关闭自动导出、转换临时 checkpoint 或未使用 Megatron-Bridge 时，才需要手动转换。

Megatron checkpoint 文件结构如下：

.. code-block:: text

   logs/grpo-1.5b/checkpoints/
   ├── global_step_50/
   │   ├── actor/
   │   │   ├── iter_0000050/
   │   │   │   ├── mp_rank_00/
   │   │   │   │   ├── distrib_optim.pt
   │   │   │   │   └── model_optim_rng.pt
   │   │   │   └── mp_rank_01/                 
   │   │   │       ├── distrib_optim.pt
   │   │   │       └── model_optim_rng.pt
   │   │   └── latest_checkpointed_iteration.txt
   │   └── data/
   │       └── data.pt                         
   └── global_step_100/
       └── …


按以下三步将 Megatron actor checkpoint 转换为 Hugging Face 格式：

1. **设置路径并将 Megatron 分片权重转为中间格式**\ （按实际训练配置调整 ``--model``、``--tp-size``、``--ep-size`` 和 ``--pp-size``）：

   .. code-block:: bash

      CKPT_PATH_MG=/path/to/results/run_name/checkpoints/global_step_xx/actor
      CKPT_PATH_HF=/target/path/to/huggingface_checkpoint
      CKPT_PATH_ORIGINAL_HF=/path/to/DeepSeek-R1-Distill-Qwen-1.5B
      CKPT_PATH_MF="${CKPT_PATH_HF}_middle_file"

      python -m rlinf.utils.ckpt_convertor.megatron_convertor.convert_mg_to_middle_file \
          --load-path "${CKPT_PATH_MG}" --save-path "${CKPT_PATH_MF}" \
          --model DeepSeek-R1-Distill-Qwen-1.5B --tp-size 2 --ep-size 1 --pp-size 1 \
          --te-ln-linear-qkv true --te-ln-linear-mlp_fc1 true \
          --te-extra-state-check-none true --use-gpu-num 0 --process-num 16

2. **将中间格式导出为 Hugging Face 权重**：

   .. code-block:: bash

      python -m rlinf.utils.ckpt_convertor.megatron_convertor.convert_middle_file_to_hf \
          --load-path "${CKPT_PATH_MF}" --save-path "${CKPT_PATH_HF}" \
          --model DeepSeek-R1-Distill-Qwen-1.5B --use-gpu-num 0 --process-num 16

3. **清理临时文件并从基础模型目录复制配置与 tokenizer JSON 文件**：

   .. code-block:: bash

      rm -rf "${CKPT_PATH_MF}" && rm -f "${CKPT_PATH_HF}"/*.done
      shopt -s extglob
      cp "${CKPT_PATH_ORIGINAL_HF}"/!(*model.safetensors.index).json "${CKPT_PATH_HF}"
