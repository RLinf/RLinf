在装有 CANN 8.5.0 和 NNAL 的昇腾 910B 主机上安装 RLinf。请按实际安装目录修改两个 ``set_env.sh`` 路径。``--no-root`` 会跳过系统软件包安装。

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git && cd RLinf
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   pip install rlinf-cli
   rlinf install --platform ascend --no-root agentic --venv .venv-ascend

RLinf 会为每个 worker 设置可见的 NPU。单机训练示例沿用 HCCL 默认设置。若集群限制了网络端口，请使用管理员分配的 HCCL 端口范围。

.. note::

   本实验性示例在昇腾 910B 上使用 SGLang engine 后端，SGLang server 后端与昇腾 A3 硬件尚未验证。
