Checkpoint Conversion
=====================

RLinf provides Megatron-LM and FSDP checkpoint convertor scripts, supporting converting from ``.distcp`` or ``.pt`` format checkpoint files to ``.safetensors`` format.

FSDP Convertor Script
----------------------

FSDP Checkpoint File Structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The FSDP checkpoint file structure is as follows:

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

If the checkpoint includes ``actor/model_state_dict/full_weights.pt``, set ``runner.ckpt_path`` to that file for evaluation or convert it to safetensors. With EMA enabled, this file holds the averaged weights. See :doc:`resume` for full-weight export settings.


Convert DCP Shards to a Weight File
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When ``model_state_dict/full_weights.pt`` is not present (for example, in temporary checkpoints or when ``actor.fsdp_config.save_full_model_weights`` is ``false``), extract the live model weights from ``dcp_checkpoint/`` first. This script supports DCP actor shards only (not rank-local or EMA shards).

From the repository root, replace ``<dcp_path>`` with the ``dcp_checkpoint/`` directory and ``<output_path>`` with the output ``.pt`` file path:

.. code-block:: bash

   python rlinf/utils/ckpt_convertor/fsdp_convertor/convert_dcp_to_pt.py \
       --dcp_path <dcp_path> --output_path <output_path>



Converting pt Format to safetensors Format
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Run the convertor with your training config (recommended)**

From the repository root, pass the resolved training config (``convertor.train_config_path``), checkpoint path, and output directory directly via CLI overrides:

.. code-block:: bash

   python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
       convertor.train_config_path=/path/to/train_config.yaml \
       convertor.ckpt_path=/path/to/model_state_dict/full_weights.pt \
       convertor.save_path=/path/to/save

Pass ``convertor.merge_lora_weighs=False`` if you want to save only the LoRA adapter weights instead of merging them into the base model.

2. **View saved safetensors files**

After the script finishes, the Hugging Face format model files are written under ``convertor.save_path``.

.. dropdown:: Optional: standalone YAML configuration (manual)

   If you do not have the training config YAML, edit ``fsdp_model_convertor.yaml`` (in the FSDP convertor ``config`` directory shown in the command below) and verify ``defaults``, ``convertor.save_path``, ``convertor.merge_lora_weighs``, ``convertor.ckpt_path``, ``model.model_type``, ``model.model_path``, and ``model.is_lora``:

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

   Then run the convertor with that config:

   .. code-block:: bash

      python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
          --config-path "$(pwd)/rlinf/utils/ckpt_convertor/fsdp_convertor/config" \
          --config-name fsdp_model_convertor

   If a custom model needs special export logic, register a matching save helper in the FSDP checkpoint convertor utilities.


Megatron Convertor Script
--------------------------

When using Megatron-Bridge with ``actor.megatron.save_hf_ckpt: true``, periodic saves already export Hugging Face model files to ``actor/hf_checkpoint/``. Convert manually only for temporary checkpoints, when ``save_hf_ckpt`` is ``false``, or when Megatron-Bridge is not used.

The Megatron checkpoint file structure is as follows:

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


Convert a Megatron actor checkpoint to Hugging Face format in three steps:

1. **Set paths and convert Megatron shards to an intermediate format** (adjust ``--model``, ``--tp-size``, ``--ep-size``, and ``--pp-size`` to match your training config):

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

2. **Convert the intermediate format to Hugging Face weights**:

   .. code-block:: bash

      python -m rlinf.utils.ckpt_convertor.megatron_convertor.convert_middle_file_to_hf \
          --load-path "${CKPT_PATH_MF}" --save-path "${CKPT_PATH_HF}" \
          --model DeepSeek-R1-Distill-Qwen-1.5B --use-gpu-num 0 --process-num 16

3. **Clean up temporary files and copy tokenizer/config JSON files from the base checkpoint**:

   .. code-block:: bash

      rm -rf "${CKPT_PATH_MF}" && rm -f "${CKPT_PATH_HF}"/*.done
      shopt -s extglob
      cp "${CKPT_PATH_ORIGINAL_HF}"/!(*model.safetensors.index).json "${CKPT_PATH_HF}"

