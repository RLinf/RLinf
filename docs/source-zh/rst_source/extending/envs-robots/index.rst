新增 Env 与真机
===============

按需要扩展的层次选择入口：新增任务或模拟器 Env、实现自定义沙箱后端、接入新真机硬件，或在已支持真机上定义新任务。

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: 新增 Env
      :link: ../new_env
      :link-type: doc

      接入单实例 Python 任务、批量模拟器或外部 OpenEnv 服务，完成注册并供训练调用。

   .. grid-item-card:: 沙箱后端
      :link: ../new_sandbox
      :link-type: doc

      实现自定义隔离运行后端，提供命令执行、工作区文件读写与生命周期管理。

   .. grid-item-card:: 真机硬件
      :link: ../new_robot
      :link-type: doc

      从本地单个零部件起步，逐步组合整机并配置跨机远程 placement。

   .. grid-item-card:: 真机任务
      :link: ../new_task
      :link-type: doc

      在 RLinf 已支持的真机硬件上定义新任务。

.. toctree::
   :hidden:

   新增 Env <../new_env>
   沙箱后端 <../new_sandbox>
   真机硬件 <../new_robot>
   真机任务 <../new_task>
