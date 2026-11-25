GR00T N1.5 SGLang 评测
======================

在 LIBERO 上评测 RLinf 的 GR00T N1.5 checkpoint，模型由 SGLang 提供服务，不走 HuggingFace rollout。适合只做推理评测的场景，例如评测 `RLinf-Gr00t-SFT-Spatial <https://huggingface.co/RLinf/RLinf-Gr00t-SFT-Spatial>`_。

工作原理
----------------------------------------

每个 rollout worker 在自己的 GPU 上启动一个 SGLang server。每一步，rollout worker 把所有环境的相机图像、机器人状态和任务指令放进一个请求发给 server。模型侧的处理都在 server 内完成，包括用 checkpoint 自带的统计量做反归一化，返回的动作可以直接交给仿真器执行。

安装
----------------------------------------

安装 LIBERO 环境和带 ``diffusion`` extra 的 SGLang：

.. code-block:: bash

   bash requirements/install.sh embodied --model sglang --env libero
   source .venv/bin/activate

然后在同一个环境里，从源码安装带 GR00T N1.5 pipeline 的 SGLang 0.5.19。

运行 LIBERO-Spatial
----------------------------------------

下载 checkpoint：

.. code-block:: bash

   hf download RLinf/RLinf-Gr00t-SFT-Spatial --local-dir /path/to/RLinf-Gr00t-SFT-Spatial

在 ``evaluations/libero/libero_spatial_gr00t_eval_sglang.yaml`` 里指向它：

.. code-block:: yaml

   rollout:
     model:
       model_path: /path/to/RLinf-Gr00t-SFT-Spatial

然后运行：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_gr00t_eval_sglang

这份配置并行运行 100 个环境，每个环境跑 5 个 episode，正好覆盖 LIBERO-Spatial 的 10 个任务、每个任务 50 个 trial。运行结束时打印成功率，日志写到 ``logs/<时间戳>-<config>/eval_embodiment.log``。

如需和 HuggingFace rollout 对比，在 :doc:`GR00T <../../examples/embodied/gr00t>` 的 GR00T 环境里运行环境设置相同的配置：

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_gr00t_eval_hf

关键配置
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 字段
     - 说明
   * - ``rollout.model.model_path``
     - RLinf GR00T N1.5 checkpoint 目录。
   * - ``env.eval.total_num_envs``
     - 并行运行的环境数，按 GPU 数量和显存调整。

检查结果
----------------------------------------

在 ``eval_embodiment.log`` 里确认依次出现：

1. ``Launching sglang server (server_type=embodied) ...``
2. ``sglang server ready at http://...``
3. 汇总：``success_once``、``success_at_end``、``num_trajectories``

LIBERO 如何统计轨迹，见 :ref:`libero-eval-config`。

常见问题
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 现象
     - 处理
   * - ``sglang version ... is not supported``
     - RLinf 最高支持 SGLang 0.5.19。没有 git tag 的源码 checkout 会报告 ``0.0.0.devN``，请从带 release tag 的 checkout 安装。
   * - server 没有选中 GR00T pipeline
     - 在配置里保留 ``pipeline_class_name: GR00TN15Pipeline``，并确认 ``model_path`` 指向含 ``config.json`` 的 checkpoint 目录。
   * - LIBERO 渲染报错
     - ``run_eval.sh`` 默认用 EGL 渲染；机器不支持 EGL 时，设 ``MUJOCO_GL=osmesa``、``PYOPENGL_PLATFORM=osmesa``。
