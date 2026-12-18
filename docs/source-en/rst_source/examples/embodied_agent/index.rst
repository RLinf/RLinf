Embodied Agents
===============

Embodied agents in RLinf train reasoning vision-language models (VLMs) as multi-turn, tool-calling robot agents with online reinforcement learning. Each embodied recipe wraps the simulator, controller, or skill library as a stateful tool worker on top of RLinf's :doc:`Session Server data plane <../../concepts/session_server_architecture>`, keeping heavy multi-turn camera frames and token histories on the rollout nodes while reusing RLinf's async rollout buffer, staleness bounds, DAPO group filtering, and cross-node weight sync.

Examples
--------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: VLM-as-Policy (LIBERO + Qwen3.8-27B)
      :link: vlm_as_policy
      :link-type: doc

      Train ``Qwen3.8-27B`` directly as a multi-turn robot policy on LIBERO with async GRPO and stateless SGLang router serving.

   .. grid-item-card:: VLM Planner (Planned)

      Train a reasoning VLM as a high-level embodied brain that decomposes long-horizon tasks and invokes low-level robot skills.

When to Use an Embodied Agent
-----------------------------

Reactive VLA models such as OpenVLA or π₀ emit dense continuous action chunks at 10–50 Hz with a fixed inference cost per step, which fits a synchronous rollout pipeline.

Reasoning VLMs produce variable-length ``<think>`` chains and variable episode turn counts across parallel simulators. Wrapping the simulator as a stateful environment tool (``open``, ``step``, ``close``) lets embodied reasoning agents run on the same disaggregated asynchronous control and data plane as text and code agents—with content-addressed ``/media/<sha256>`` URLs and SGLang's multimodal preprocess cache preserving cross-turn KV/GDN prefix caches through ``SGLangRouterWorker`` while local rollout payload channels keep multi-view images off Node 0.

Next Steps
----------

- :doc:`vlm_as_policy`: install, download checkpoints, and launch the LIBERO + Qwen3.8-27B VLM-as-Policy run.
- :doc:`../../concepts/session_server_architecture`: understand the control-plane / data-plane split and multi-turn group lifecycle.
- :doc:`../../guides/session_server`: configure session server ports, payload shards, media URL caching, and routing policies.
- :doc:`../../guides/async_agentic`: tune in-flight and buffer admission limits, staleness bounds, and weight-sync pause modes.

.. toctree::
   :hidden:
   :maxdepth: 2

   VLM-as-Policy <vlm_as_policy>
