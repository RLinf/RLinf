在已配置 CANN 8.5.0 和 NNAL 的昇腾 910B 主机上安装（若 ``set_env.sh`` 路径不同，请替换为实际路径）；``--no-root`` 会跳过系统软件包安装：

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git && cd RLinf
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   pip install rlinf-cli
   rlinf install --platform ascend --no-root agentic --venv .venv-ascend
   source .venv-ascend/bin/activate

.. note::

   本实验性示例在昇腾 910B 上使用 SGLang engine 后端，SGLang server 后端与昇腾 A3 硬件尚未验证。
