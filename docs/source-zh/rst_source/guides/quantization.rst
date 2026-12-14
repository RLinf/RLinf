在 CALVIN 上对 OpenPI π₀.₅ 做量化感知训练
=============================================

把 OpenPI π₀.₅ 量化到 NVFP4 后，模型预测的动作可能会有偏差。量化感知训练（QAT）让模型在微调时就用 NVFP4 控制机器人，根据任务完成情况调整权重，逐步适应量化误差。

本例在 CALVIN 场景 D 中微调模型，再评测机器人能连续完成多少个子任务。每条序列包含五个子任务，其中任意一项失败，评测就转到下一条序列。

准备环境和模型
--------------

示例使用单机 8 卡，支持的 NVIDIA GPU 架构为 SM100、SM103、SM120 和 SM121。

按 :ref:`CALVIN 安装说明 <calvin-installation>` 配置并激活 OpenPI 环境。下文所有命令都在 RLinf 仓库根目录运行。

安装本地的 RLinf 和 FlashInfer，再下载 π₀.₅ 的监督微调（SFT）权重。

.. code-block:: bash

   uv pip install --no-deps -e .
   uv pip install 'flashinfer-python==0.7.1'

   hf download RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT \
     --revision ffe18938a37d3855c9ff50d6220d39bcd6434f15 \
     --local-dir "$PWD/models/calvin-pi05"

在场景 D 中微调 π₀.₅
-----------------------

将训练和采样的模型路径都指向刚下载的 SFT 权重。下面的命令用 PPO 训练 200 轮，每轮在 64 个环境中采样 8 次，每 100 轮保存一次 checkpoint。

.. code-block:: bash

   SFT_DIR="$PWD/models/calvin-pi05"
   python examples/embodiment/train_embodied_agent.py \
     --config-name calvin_d_d_ppo_openpi_pi05_qat \
     actor.model.model_path="$SFT_DIR" \
     rollout.model.model_path="$SFT_DIR" \
     runner.max_epochs=200 \
     runner.logger.log_path="$PWD/results" \
     runner.logger.experiment_name=calvin_qat

评测连续任务完成率
----------------------

评测第 200 轮的模型时，将 ``--pretrained_path`` 指向训练生成的 checkpoint 目录，``--norm_stats_path`` 指向原始 SFT 目录中的 ``norm_stats.json``\ 。评测脚本在加载时将浮点权重量化到 NVFP4。

评测默认使用所选精度的内置配置。如果训练时改过 ``qat.targets``\ ，请在各组量化评测中用 ``--quantization_targets`` 指定相同的目标。多个目标用空格分隔，含通配符的名称用引号括起来。

.. code-block:: bash

   SFT_DIR="$PWD/models/calvin-pi05"
   QAT_DIR="$PWD/results/calvin_qat/checkpoints/global_step_200"
   NORM="$SFT_DIR/InternRobotics/InternData-Calvin_ABC/norm_stats.json"

   python -m toolkits.standalone_eval_scripts.openpi.calvin_eval \
     --config_name pi05_calvin \
     --pretrained_path "$QAT_DIR" \
     --norm_stats_path "$NORM" \
     --inference_precision nvfp4 \
     --exp_name calvin_qat \
     --num_save_videos 0

默认评测 1,000 条序列，每个子任务最多执行 480 步。在 ``logs/calvin_qat.log`` 末尾查看以下两项指标。

以下日志摘自一次独立评测。评测所用的模型在双机 16 卡上训练了 200 轮，每轮在 128 个环境中采样 4 次。

.. code-block:: text

   results/avg_num_subtasks: 4.64
   results/avg_success_len_5: 0.841

这次评测中，机器人平均每条序列完成 4.64 个子任务。1,000 条序列中有 841 条完成了全部五项，成功率为 84.1%。

.. dropdown:: 对比 SFT 和 RL 模型的训练后量化效果

   用同一个脚本直接量化原始 SFT 权重，得到训练后量化（PTQ）的基线。脚本会从 SFT 目录读取归一化参数。

   .. code-block:: bash

      python -m toolkits.standalone_eval_scripts.openpi.calvin_eval \
        --config_name pi05_calvin \
        --pretrained_path "$PWD/models/calvin-pi05" \
        --inference_precision nvfp4 \
        --exp_name calvin_ptq \
        --num_save_videos 0

   另一组基线先用 BF16 做强化学习，再量化到 NVFP4。下载 RLinf 发布的 `Flow-SDE 权重 <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE>`_\ ，评测时沿用原始 SFT 模型的归一化参数。

   .. code-block:: bash

      SFT_DIR="$PWD/models/calvin-pi05"
      RL_DIR="$PWD/models/calvin-pi05-rl"
      NORM="$SFT_DIR/InternRobotics/InternData-Calvin_ABC/norm_stats.json"

      hf download RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE model.safetensors \
        --revision 712bd3da6f8a92be8004ccf53078af70cc945bc7 \
        --local-dir "$RL_DIR"

      python -m toolkits.standalone_eval_scripts.openpi.calvin_eval \
        --config_name pi05_calvin \
        --pretrained_path "$RL_DIR" \
        --norm_stats_path "$NORM" \
        --inference_precision nvfp4 \
        --exp_name calvin_rl_ptq \
        --num_save_videos 0

   两组 PTQ 结果分别写入 ``logs/calvin_ptq.log`` 和 ``logs/calvin_rl_ptq.log``\ 。要用同一套 RLinf 评测流程做 BF16 对照，请显式指定 ``--inference_precision bf16`` 并更换 ``--exp_name``\ 。省略精度参数会切换到原版 OpenPI。
