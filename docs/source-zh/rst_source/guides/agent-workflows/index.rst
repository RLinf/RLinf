Agentic 工作流
==============

本组指南介绍如何开启多轮异步 RL，并用 session server 把轨迹留在 rollout 节点本地。多轮 Agent 训练的控制面与数据面架构设计，详见 :doc:`Session Server 架构 <../../concepts/session_server_architecture>`。

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: 异步 Agent RL
      :link: ../async_agentic
      :link-type: doc

      让多轮 rollout 与训练并行重叠，调整准入上限、staleness 边界与权重同步暂停模式。

   .. grid-item-card:: Session Server
      :link: ../session_server
      :link-type: doc

      在 rollout 节点本地暂存轨迹 payload，通过 SGLang 路由并对外暴露 OpenAI chat completions 接口。

.. toctree::
   :hidden:

   异步 Agent RL <../async_agentic>
   Session Server <../session_server>
