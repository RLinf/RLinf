在昇腾 950 上用 FP8 训练投影层
=======================================================

FSDP actor 可以用 FP8 计算部分线性层。这个选项默认关闭。开启后，参数和检查点仍沿用原来的格式，rollout 可以直接加载同步过来的权重。

从能跑通的 BF16 配置开始
----------------------------

安装与 PyTorch 和 CANN 环境匹配的 ``torchao`` 和 ``torchao-ascend``。优化器选 Adam 或 AdamW，优化器状态用 FP32。FSDP1 还需要设置 ``use_orig_params: true``。请关闭 CPU 卸载、AMP 自动混合精度、梯度缩放、Liger 算子和 PEFT LoRA。

在 ``actor.fsdp_config`` 下添加以下配置：

.. code-block:: yaml

   low_precision:
     enabled: true
     recipe: mxfp8

完整示例见 ``examples/sft/config/qwen2_5_vl_sft_vlm_low_precision.yaml``。也可以把 ``recipe`` 换成 ``mxfp8_hybrid`` 或 ``hifp8``。

检查哪些层用了 FP8
----------------------

启动后，查看 actor 日志中选中的投影层数量和跳过其他层的原因。线性层的输入维度和输出维度都必须是 64 的倍数。

如果没有符合条件的层，训练会停止。

调整计算范围
------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - ``low_precision`` 下的选项
     - 作用
   * - ``include``
     - 用通配符匹配模块名。列表为空时，选中所有符合条件的层。
   * - ``exclude``
     - 跳过匹配的模块。即使显式选中输出头和视觉编码器，也会跳过这些层。
   * - ``module_preset``
     - Cosmos3 Nano 和 Edge 选用 ``cosmos3_generation``。只想对注意力层启用 FP8 时，选用 ``cosmos3_generation_attention``。上下文并行度保持为 1。
   * - ``apply_to_nft_reference_model``
     - NFT 缓存的参考模型默认与 actor 使用相同的 FP8 配方。设为 ``false`` 可保留参考模型原来的精度。

对比两次 Qwen SFT 训练
----------------------------

按 :doc:`../examples/embodied/sft_vlm` 准备 Qwen2.5-VL 模型和 Robo2VLM 数据集。
在 FP8 示例配置中填好以下路径：

- ``actor.model.model_path`` 指向模型目录。
- ``data.train_data_paths`` 指向训练集。
- ``data.val_data_paths`` 指向验证集。

.. code-block:: bash

   rlinf train examples/sft/config/qwen2_5_vl_sft_vlm_low_precision.yaml

再把 ``low_precision.enabled`` 设为 ``false``，用 BF16 跑一遍。修改 ``runner.experiment_name``，分开保存两次训练的日志。
两次训练使用相同的随机种子、批大小和卡数。预热后，对比损失、验证集准确率和单步耗时。
