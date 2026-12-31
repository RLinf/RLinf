Embodied Agents
===============

Embodied agents in RLinf train reasoning vision-language models (VLMs) as multi-turn, tool-calling robot agents with online reinforcement learning. Each embodied recipe hosts simulators and closed-loop controllers behind RLinf's unified environment server runtime and runs rollouts on top of RLinf's :doc:`Session Server data plane <../../concepts/session_server_architecture>`, keeping heavy multi-turn camera frames and token histories on the rollout nodes while reusing RLinf's async rollout buffer, closed-loop multi-env task quotas, staleness bounds, DAPO group filtering, and cross-node weight sync.

Examples
--------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: RUA White-Box Agent (LIBERO / RoboDojo + Qwen3.8-27B)
      :link: rua_whitebox_agent
      :link-type: doc

      Train ``Qwen3.8-27B`` as a white-box Robot-Use Agent (RUA) on LIBERO and dual-arm RoboDojo with async GRPO, closed-loop multi-env quotas, and stateless SGLang router serving.

   .. grid-item-card:: VLM Planner (Planned)

      Train a reasoning VLM as a high-level embodied brain that decomposes long-horizon tasks and invokes low-level robot skills.

When to Use an Embodied Agent
-----------------------------

Reactive VLA models such as OpenVLA or π₀ emit dense continuous action chunks at 10–50 Hz with a fixed inference cost per step, which fits a synchronous rollout pipeline.

Reasoning VLMs produce variable-length ``<think>`` chains and variable episode turn counts across parallel simulators. Hosting each simulator behind the environment server and exposing transparent perception and closed-loop motion tools lets a white-box Robot-Use Agent (RUA) run on the same disaggregated asynchronous control and data plane as text and code agents—with content-addressed media URLs and SGLang's multimodal preprocess cache preserving cross-turn KV/GDN prefix caches through the stateless router while local rollout payload channels keep multi-view images off Node 0.

Next Steps
----------

- :doc:`rua_whitebox_agent`: install, download checkpoints, and launch Stage 1–3 RUA white-box agent training on LIBERO and RoboDojo.
- :doc:`../../concepts/session_server_architecture`: understand the control-plane / data-plane split and multi-turn group lifecycle.
- :doc:`../../guides/session_server`: configure session server ports, payload shards, disk offload, media URL caching, and routing policies.
- :doc:`../../guides/async_agentic`: tune in-flight and buffer admission limits, staleness bounds, and weight-sync pause modes.

.. toctree::
   :hidden:
   :maxdepth: 2

   RUA White-Box Agent <rua_whitebox_agent>
