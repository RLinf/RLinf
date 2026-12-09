新增 Agent
==========

RLinf 支持两种 Agent 接入方式：在框架内编写白盒 Agent，或直接通过 API 接入已有的黑盒 Agent。两条路径都复用 Runner、Rollout Buffer 与 session server，无需修改分布式运行时（架构见 :doc:`Session Server 架构 <../../concepts/session_server_architecture>`）。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/agent_extension_overview_zh.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: 沿用 RLinf 三层架构展开新 Agent 接入层：左侧高亮白盒与黑盒两种自定义路径，其余控制面、数据面与训练层保持内置折叠

   自定义白盒与黑盒 Agent 在 RLinf 三层运行时中的接入位置。

选择接入路径
------------

.. list-table::
   :header-rows: 1
   :widths: 20 56 24

   * - Agent 类型
     - 说明与示例
     - 接入路径
   * - **白盒 Agent**
     - 在 RLinf 内部实现多轮交互与工具调用，直接控制每轮提示词、工具解析、有状态工具（\ ``has_session=True``\ ，如代码沙箱或有状态环境）与 token 掩码。
     - :doc:`白盒 Agent <../new_agent>`
   * - **黑盒 Agent**
     - 独立在外部编排、仅通过 OpenAI 兼容 API（\ ``/v1/chat/completions``\ ）调用模型的 Agent，无需改写原有流程（例如 OpenAI SDK、AutoGen 或自有框架实现的 Agent）。
     - :doc:`黑盒 Agent <../openai_agent>`

.. toctree::
   :hidden:

   白盒 Agent <../new_agent>
   黑盒 Agent <../openai_agent>
