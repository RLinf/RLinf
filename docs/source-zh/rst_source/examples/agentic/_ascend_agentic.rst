在已配置 CANN 8.5.0 和 NNAL 的昇腾 910B 机器上安装。从仓库根目录运行以下命令，创建独立环境；``--no-root`` 会跳过系统软件包安装：

.. code-block:: bash

   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   bash requirements/install.sh --platform ascend --no-root agentic --venv .venv-ascend
   source .venv-ascend/bin/activate

如果 CANN 或 NNAL 安装路径不同，请替换为实际路径。

.. note::

   这些示例目前为实验性支持，使用 SGLang engine backend。SGLang server backend 和 A3 硬件暂未验证。
