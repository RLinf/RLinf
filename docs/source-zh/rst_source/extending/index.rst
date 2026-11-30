扩展
====

请选择与改动范围相匹配的扩展点。如果 RLinf 已支持目标真机，只需修改奖励、复位流程或成功条件，请新增真机任务；如果需要接入传感器、执行器或整台机器人，请扩展 robotics。接入新硬件时，应先在本机验证单个零部件，再配置远程部署。模型扩展依次从 FSDP、Megatron、SGLang 读到 SFT；涉及后端集成或权重传输时，再进入最后的高级集成。

.. grid:: 1 2 2 3
   :gutter: 2

   .. grid-item-card:: 扩展概览
      :link: overview
      :link-type: doc

      了解各类扩展涉及的模块及其组合关系。

   .. grid-item-card:: 新环境
      :link: new_env
      :link-type: doc

      实现一个 RL 环境，并加入环境注册表。

   .. grid-item-card:: 新增真机任务
      :link: new_task
      :link-type: doc

      在 RLinf 已支持的真机上新增一个任务。

   .. grid-item-card:: 新机器人
      :link: new_robot
      :link-type: doc

      从本地零部件开始，完成机器人组合和远程部署。

   .. grid-item-card:: FSDP 新模型
      :link: new_model_fsdp
      :link-type: doc

      在 FSDP 后端上添加 HuggingFace 模型。

   .. grid-item-card:: Megatron 新模型
      :link: new_model_megatron
      :link-type: doc

      在 Megatron+SGLang 后端上添加 HuggingFace 模型。

   .. grid-item-card:: SGLang 具身模型
      :link: sglang_embodied_model
      :link-type: doc

      使用 SGLang 后端接入具身模型，支持模拟器评测与 RL rollout。

   .. grid-item-card:: 新 SFT 模型
      :link: new_model_sft
      :link-type: doc

      将新模型接入 SFT 训练流程。

   .. grid-item-card:: FlexRLT 与可插拔组件
      :link: flexrlt
      :link-type: doc

      为 FlexRLT 注册其他 VLA、actor/critic head 或更新规则。ManiSkill 的运行步骤在示例页。

   .. grid-item-card:: 高级集成
      :link: advanced-integrations/index
      :link-type: doc

      添加 Megatron-Bridge、权重同步与 session server 工作流。

.. toctree::
   :hidden:

   扩展概览 <overview>
   新环境 <new_env>
   新增真机任务 <new_task>
   新机器人 <new_robot>
   FSDP 新模型 <new_model_fsdp>
   Megatron 新模型 <new_model_megatron>
   SGLang 具身模型 <sglang_embodied_model>
   新 SFT 模型 <new_model_sft>
   FlexRLT 与可插拔组件 <flexrlt>
   高级集成 <advanced-integrations/index>
