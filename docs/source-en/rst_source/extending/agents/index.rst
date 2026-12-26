Add an Agent
============

RLinf supports two ways to bring an agent into RL training—pick the path based on whether you build the agent inside RLinf or connect an existing one over API. Both paths reuse RLinf's runner, rollout buffer, and session server without changing the distributed runtime (see :doc:`Session Server Architecture <../../concepts/session_server_architecture>`).

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/agent_extension_overview_v2_en.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: Three-plane RLinf architecture aligned with Session Server Architecture, highlighting the custom agent layer (white-box and black-box paths) in purple while built-in buffer, session server, SGLang router and servers, and actor components stay in neutral gray

   Where custom white-box and black-box agent code plugs into RLinf's shared three-plane runtime.

Choose an Integration Path
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 56 24

   * - Agent Type
     - What It Is & Examples
     - Integration Path
   * - **White-Box Agent**
     - Multi-turn logic and tool execution live inside RLinf, giving direct control over prompts, tool parsing, stateful tools (``has_session=True``, such as code sandboxes or environments), and token masks.
     - :doc:`White-Box Agent <../new_agent>`
   * - **Black-Box Agent**
     - An external agent that talks to the model only through the OpenAI Chat API (``/v1/chat/completions``), keeping its own orchestration unchanged (for example an OpenAI SDK, AutoGen, or existing production agent).
     - :doc:`Black-Box Agent <../openai_agent>`

.. toctree::
   :hidden:

   White-Box Agent <../new_agent>
   Black-Box Agent <../openai_agent>
