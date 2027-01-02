离线回放 DM1-Flash 的 PiperX 样例
=========================================

概览
----

用 RLinf 的独立评测脚本，检查 vLLM-Omni 的 OpenPI 服务与同一设备上的直接推理结果是否一致。两次推理都使用 Dexmal 提供的 PiperX 合成观测，随机种子固定为 42。评测期间请断开机器人控制端。

.. grid:: 1 3 3 3
   :gutter: 2

   .. grid-item-card:: 观测
      :text-align: center

      PiperX 合成样例

   .. grid-item-card:: 动作块
      :text-align: center

      50 × 14

   .. grid-item-card:: 通过条件
      :text-align: center

      绝对误差 ≤ 0.00001

安装与运行
----------

RLinf 环境准备步骤见 :doc:`安装 </rst_source/start/installation>`。请在 RLinf 仓库根目录运行以下命令。

.. tab-set::

   .. tab-item:: 昇腾 950DT
      :sync: ascend

      请使用包含 `PR #13195 <https://github.com/vllm-project/vllm-omni/pull/13195>`_ 中 DM1-Flash 实现的 vLLM-Omni 版本。部分昇腾 950DT 环境运行原版视觉编码器时会触发 ``aclnnInplaceCopy`` 的 ``EZ1001`` 错误。此时请使用 `NPU 运行指南 <https://github.com/Taoxu-unihannover/vllm-omni/blob/8278dc099c1c94d7365935cffa64be842a2907c5/recipes/Dexmal/DM1-Flash-NPU.md>`_ 对应的修复版本并按指南准备环境，再安装 NumPy、Pillow 和 `OpenPI 客户端 <https://github.com/Physical-Intelligence/openpi/tree/main/packages/openpi-client>`_。

      直接推理和服务端推理应使用相同的模型权重、设备和计算精度。脚本会新建参考文件，若文件已存在则退出。

      .. code-block:: bash

         export MODEL="$PWD/dm1-flash"
         hf download Dexmal/DM1-Flash --revision 2a7f293546d01119acc4af112e8034aa9ce34a82 --local-dir "$MODEL"
         export EVAL=toolkits/standalone_eval_scripts/dm1_flash/piperx_eval.py
         python "$EVAL" reference --checkpoint "$MODEL" --device npu:0 --output reference.npy

      在另一个终端按上述指南启动服务，模型目录请填写第一步使用的绝对路径。服务就绪后，回到第一个终端执行回放。

      .. code-block:: bash

         python "$EVAL" replay --checkpoint "$MODEL" --reference reference.npy \
           --endpoint ws://127.0.0.1:8000/v1/realtime/robot/openpi

   .. tab-item:: CPU

      若已将服务返回的动作保存为 float32 格式的 NumPy 数组，只需安装 NumPy 即可离线核对。此时脚本只比较动作数值，不连接服务，也不检查服务支持的模式。

      .. code-block:: bash

         python toolkits/standalone_eval_scripts/dm1_flash/piperx_eval.py compare --reference reference.npy --actions served.npy

核对结果
--------

脚本依次读取头部、左腕和右腕相机的 RGB 图像。双臂状态按先左后右排列，每侧包含 6 个关节角（弧度）和夹爪开度（米）。服务应只声明支持非思考模式，收到思考模式请求时应返回错误且不包含动作。

脚本回放两次。两次结果之间以及各自与参考结果之间的绝对误差都不能超过 0.00001。每次检查 50 步、每步 14 维的全部 700 个数值。每侧机械臂的目标包含工具中心点的绝对位置（米）、旋转向量（弧度）和夹爪开度（0 至 0.07 米）。若误差超限，脚本会指出具体步数、机械臂和字段。
