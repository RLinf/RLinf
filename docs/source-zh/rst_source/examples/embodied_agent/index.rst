具身智能体
==========

RLinf 中的具身智能体（Embodied Agent）让推理型视觉语言模型（VLM）以多轮调用工具的方式，通过在线强化学习在物理或仿真环境中完成机器人任务。具身智能体实践将模拟器、控制器或技能库封装为有状态工具 worker，直接复用 RLinf 的 :doc:`Session Server 数据面 <../../concepts/session_server_architecture>`，把多轮相机画面与轨迹数据留在采样节点本地，同时复用异步 rollout buffer、policy 滞后控制、DAPO 零方差组过滤和跨机权重同步。

实践示例
--------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: VLM-as-Policy（LIBERO + Qwen3.8-27B）
      :link: vlm_as_policy
      :link-type: doc

      在 LIBERO 上通过异步 GRPO 与无状态 SGLang Router 架构，直接将 ``Qwen3.8-27B`` 训练为多轮机器人 policy。

   .. grid-item-card:: VLM Planner（规划中）

      将推理 VLM 训练为高层具身规划大脑，拆解长程任务并按阶段调用底层机器人技能。

何时使用具身智能体
------------------

OpenVLA、π₀ 等反应式 VLA 模型以 10–50 Hz 的频率输出连续动作块，每步推理耗时基本固定，适合同步 rollout 流水线。

推理型 VLM 每轮会先在 ``<think>`` 中生成长度不一的推理链，不同轨迹的交互轮数也差异显著。将机器人模拟器封装为带 ``open``、``step`` 和 ``close`` 接口的有状态环境工具后，具身推理智能体即可直接运行在与文本、代码智能体一致的分离式异步控制面与数据面上——通过 ``SGLangRouterWorker``、内容寻址 ``/media/<sha256>`` URL 与 SGLang 多模态预处理缓存复用跨轮 KV/GDN 前缀缓存，并由采样节点本地 payload channel 承载多视角图像数据，避免涌入头节点。

后续阅读
--------

- :doc:`vlm_as_policy`：安装环境、下载模型并启动 LIBERO + Qwen3.8-27B 的 VLM-as-Policy 训练。
- :doc:`../../concepts/session_server_architecture`：了解控制面 / 数据面分离架构与单组多轮生命周期。
- :doc:`../../guides/session_server`：配置 session server 端口、payload 分片、媒体 URL 缓存与路由策略。
- :doc:`../../guides/async_agentic`：调整在途与缓冲准入上限、滞后上限与权重同步暂停模式。

.. toctree::
   :hidden:
   :maxdepth: 2

   VLM-as-Policy <vlm_as_policy>
