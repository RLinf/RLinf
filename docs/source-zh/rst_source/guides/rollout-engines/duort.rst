DuoRT 具身推理后端
==================

`DuoRT <https://github.com/duort-project/duort>`_ 是面向双系统 VLA 模型（如 π₀.₅、GR00T、SmolVLA、LingBot-VLA）的通用 CUDA Graph 推理与 rollout 引擎。在 RLinf 中，DuoRT 作为进程内 rollout 后端接入 OpenPI π₀.₅ 工作流：环境交互、观测变换、FSDP actor 训练和分桶权重同步由 RLinf 管理，DuoRT 在 GPU 上将视觉语言主干（Slow）与流匹配动作专家（Fast）解耦执行，支持两种用法：

- **PPO 训练加速**：在每个 rollout worker 内采样 Flow-SDE 动作轨迹并导出池化后的 VLM 特征，每轮更新后将新权重原位写入静态 CUDA Graph 显存缓冲区。
- **独立评测与实时控制（RTC）**：支持 BF16 或 FP8 批量同步评测，也支持在 RTC 评测中将动作执行与异步 Slow-Fast 重规划重叠运行。

准备工作
--------

需要一台配备 NVIDIA GPU 的 Linux 机器，安装与 PyTorch 匹配的 CUDA 工具链和 Python 3.10 及以上版本（推荐 Python 3.12）。GPU 计算能力需达到 8.0 及以上；开启 ``fast_precision: fp8`` 需要 RTX 4090、H100 等 Ada 或 Hopper 架构 GPU。每个 DuoRT rollout worker 独占 1 张 GPU。默认 PPO 配置（64 个并行环境、``micro_batch_size: 128``）已使用 RLinf PI0.5 LIBERO SFT checkpoint 在 2 张 NVIDIA H100 80 GB GPU 上完成验证；单卡或较小显存机器请相应调低 ``env.train.total_num_envs``、``actor.micro_batch_size`` 和 ``rollout.duort.max_batch_size``。

.. _duort-installation-zh:

安装环境
--------

在 RLinf 仓库根目录下，将 RLinf、OpenPI、LIBERO 和 DuoRT 安装到同一个虚拟环境并激活：

.. code-block:: bash

   bash requirements/install.sh \
     --python 3.12 \
     --install-rlinf \
     embodied \
     --model openpi \
     --env libero \
     --engine duort
   source .venv/bin/activate

这条命令按顺序完成两步：

1. 按 Hugging Face rollout 的方式安装 RLinf、OpenPI 和 LIBERO。
2. 基于当前虚拟环境已安装的 PyTorch 编译 DuoRT 的 C++/CUDA 调度器，保留原有 OpenPI 与 RLinf 依赖版本不变，并在安装末尾完成 ``duort`` 导入自检。

准备 Checkpoint
---------------

在仓库根目录下下载 PI0.5 LIBERO SFT checkpoint：

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

启动时可在命令行直接传入 ``actor.model.model_path=./RLinf-Pi05-LIBERO-SFT``，也可以修改 ``examples/embodiment/config/libero_spatial_ppo_openpi_pi05_duort.yaml`` 中的 ``actor.model.model_path``。FSDP actor 与 DuoRT 读取同一目录中的权重和归一化统计量。其他 PI0.5 checkpoint 见 :doc:`OpenPI 强化学习 <../../examples/embodied/pi0>`。

如果要从 RL 训练保存的 checkpoint 继续运行，再将 ``runner.ckpt_path`` 设为对应的 ``.pt`` 文件，使每个 DuoRT 引擎在首轮 rollout 前加载与 actor 一致的 policy 和 value head 权重。

配置后端
--------

示例配置 ``examples/embodiment/config/libero_spatial_ppo_openpi_pi05_duort.yaml`` 通过以下配置项启用 DuoRT：

.. code-block:: yaml

   defaults:
     - hybrid_engines/duort@rollout.duort

   algorithm:
     recompute_logprobs: True
     importance_sampling_fix: True
     importance_sampling_clip: 1.0

   rollout:
     rollout_backend: duort
     duort:
       fast_precision: bf16
       max_batch_size: null

``rollout.duort`` 下的主要配置项如下（默认值定义在 ``examples/embodiment/config/hybrid_engines/duort.yaml``）：

.. list-table::
   :header-rows: 1
   :widths: 26 18 56

   * - 配置项
     - 默认值
     - 作用
   * - ``fast_precision``
     - ``bf16``
     - Fast 动作专家的计算精度。PPO 训练时保持 ``bf16`` 以贴近 BF16 actor 的轨迹似然；在 Ada 或 Hopper GPU 上做高吞吐评测时可切为 ``fp8``。
   * - ``max_batch_size``
     - ``null``
     - 单个 DuoRT 引擎并发流上限。设为 ``null`` 时自动按该 worker 分配到的 LIBERO 环境数初始化；设为更小的正整数时，超出部分会自动拆成多个微批执行。
   * - ``slow_batch_size``
     - ``8``
     - Slow 调度器单次 VLM 微切片（micro-slice）的最大批大小。
   * - ``rtc_async_slow``
     - ``False``
     - 在 RTC 评测中让 ``replan`` 请求直接复用最新缓存的 VLM 特征执行 Fast 去噪，同时由后台微切片并发刷新 Slow VLM。

对齐 Rollout 与 Actor 的概率
----------------------------

DuoRT 与 FSDP actor 共享同一份权重、Flow-SDE 噪声调度和单步转移公式，但底层调用了不同的融合 attention 与 GEMM 算子。actor 对 DuoRT 采出的动作轨迹重新评估时，算子归约顺序差异会带来微小的 BF16 对数概率偏差。

开启 ``recompute_logprobs`` 后，actor 会在每次 PPO 更新前用自己的前向传播重算采样动作的对数概率作为参考基准。配合 ``importance_sampling_fix`` 与 ``importance_sampling_clip`` 按裁剪后的 actor/rollout 概率比对样本加权，即可修正算子差异带来的概率偏差。训练时请同时保留这三个 ``algorithm`` 配置项，详细说明见 :doc:`PPO <../../reference/algorithms/ppo>`。

运行 PPO 训练
-------------

在仓库根目录下启动 LIBERO-Spatial 同步 PPO 训练：

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh \
     libero_spatial_ppo_openpi_pi05_duort \
     actor.model.model_path=./RLinf-Pi05-LIBERO-SFT

启动脚本会拉起 FSDP actor、DuoRT rollout worker 和 LIBERO 环境 worker。每个训练步结束后，RLinf 将更新后的 actor 权重分桶广播并原位写入 DuoRT 的固定显存缓冲区，无需重新捕获 CUDA Graph。

启动器会将日志和 TensorBoard 文件写入 ``logs/<timestamp>-libero_spatial_ppo_openpi_pi05_duort/``。关注 ``env/success_once`` 查看任务成功率，关注 ``train/actor/importance_sampling_weight``\ （正常稳定在 ``1.0`` 附近）确认 rollout 与 actor 数值一致；完整指标定义见 :doc:`训练指标 <../../reference/metrics>`。

运行独立评测与实时控制
----------------------

在 LIBERO-Spatial 上用 DuoRT 运行同步批量评测：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_openpi_pi05_eval \
     env.eval.total_num_envs=128 \
     rollout.rollout_backend=duort \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT \
     +rollout.duort.max_batch_size=16

在 Ada 或 Hopper 架构 GPU 上，可在命令末尾追加 ``+rollout.duort.fast_precision=fp8`` 开启 FP8 Fast 推理。

运行异步实时控制（RTC）评测时，``bootstrap`` 步等待最新 VLM 特征就绪，后续 ``replan`` 步直接复用缓存的 VLM 特征执行去噪。启动命令如下：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_eval_pi05_RTC \
     rollout.rollout_backend=duort \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT \
     rollout.model.openpi.rtc_enabled=False \
     +rollout.duort.rtc_async_slow=True

评测结束后，终端会输出最终指标表（包含 ``eval/success_once``、``eval/success_at_end`` 和 ``eval/num_trajectories``），日志保存在 ``logs/<timestamp>-<config-name>/``。

.. note::

   ``evaluations/libero/libero_spatial_eval_pi05_RTC.yaml`` 默认将各组件放在 GPU ``1`` 上；单卡机器可在上述命令末尾追加 ``'~cluster.component_placement' '+cluster.component_placement={actor:0,env:0,rollout:0}'``。RTC 流水线机制与评测协议见 :doc:`实时控制（RTC） <../rtc>` 与 :doc:`LIBERO 评测 <../../evaluations/guides/libero>`。
