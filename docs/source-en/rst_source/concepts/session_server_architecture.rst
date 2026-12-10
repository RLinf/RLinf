Session Server Architecture
===========================

The session server is RLinf's multi-turn trajectory data plane: it fronts SGLang rollout servers over HTTP (``/generate`` and OpenAI-compatible ``/v1/chat/completions``), pins sibling trajectories to the same rollout server for KV prefix reuse, and stores heavy trajectory payloads locally on rollout nodes instead of routing them through the head node.

Conceptually, the session server data plane is independent of execution scheduling and placement: a synchronous or collocated runner can use the same HTTP proxy and local payload channels. The built-in configuration (``session_server.enable: true``) wires the session server into the disaggregated asynchronous runner (``runner.async_mode: true``) with Megatron or FSDP actors for multi-turn text, tool-calling, and multimodal embodied VLM agents, which is the end-to-end flow shown below. To connect other actor backends, stateful environments, or a synchronous/custom runner to the same data plane, see :ref:`Reusing the Data Plane in Other Runners <session-server-custom-runner>`.

End-to-End Architecture
-----------------------

In RLinf's built-in asynchronous setup, actor training and rollout generation run on disjoint GPU groups so sampling continues while the actor updates weights. The head and actor nodes handle scheduling and policy updates (control plane and training), while rollout nodes handle inference, multi-turn task interaction, and local payload storage (rollout and data plane).

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/session_server_architecture_en.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: End-to-end session server training architecture showing control plane rollout buffer, rollout and data plane with agent loop, session server, router, SGLang servers, and actor training with weight sync

   Control-plane and data-plane flow for multi-turn training with the session server.

One training cycle moves through seven steps:

1. **Task dispatch and admission control.** The rollout buffer reads prompts or initial states from the dataset and dispatches task groups while in-flight and buffered group counts stay below their limits.
2. **Multi-turn agent interaction.** Each group runs parallel episode tasks inside the agent loop on rollout nodes. On each turn, the agent loop sends a generation request through the session server, then executes any tool call or environment step in the tool worker while training runs concurrently.
3. **Cache-aware routing and inference.** The session server forwards each turn through the shared SGLang router to the group's pinned rollout server so sibling trajectories and successive turns reuse the KV prefix cache, then replies to the agent loop first while writing the turn's tokens, logprobs, and weight version asynchronously to local payload channels.
4. **Metadata commit and group filtering.** When every trajectory in a group finishes, the session server sends lightweight metadata (rewards, token counts, weight versions, and a payload reference) to the rollout buffer. The buffer drops equal-reward or overly stale groups and deletes their local payloads directly on the rollout-side payload channel.
5. **Accepted batch delivery.** Once enough accepted groups accumulate, the buffer hands their metadata batch to the actor.
6. **On-demand payload fetch and policy update.** The actor pulls accepted payloads directly from the rollout-side payload channels, balances load across data-parallel ranks, assembles training sequences, and updates the policy.
7. **Weight synchronization.** After each optimizer step, the runner pauses generation on the rollout servers, syncs the new weights from the actor, resumes generation, and updates the loaded weight versions on the rollout buffer and every session server.

Multi-Turn Group Lifecycle
--------------------------

Each task group runs through four phases from session open to actor fetch or local drop:

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/session_server_lifecycle_en.svg
   :align: center
   :width: 100%
   :class: no-dark-invert
   :alt: Sequence of one multi-turn group through session open, repeated tool-calling turns with async payload writes, session close and metadata commit, and actor fetch or local drop

   Lifecycle of one multi-turn group from session open to on-demand actor fetch or local payload cleanup.

Pinning every trajectory in a group to one session server and one rollout server lets sibling trajectories and successive turns reuse the same KV prefix cache. Replying before writing each turn overlaps payload serialization with tool or environment latency, and deleting dropped keys locally keeps discarded groups off the actor network.

Adapting a New Training Task
----------------------------

The runner, rollout buffer, session server, payload channels, rollout servers, and actor are shared across tasks. Supporting a new multi-turn task leaves that runtime intact; you only supply the task-specific interaction layer and configuration:

.. list-table::
   :header-rows: 1
   :widths: 24 14 62

   * - Layer
     - Scope
     - Responsibility
   * - **Agent Loop**
     - Required
     - Formats task prompts, drives the per-episode multi-turn loop (token-ID or OpenAI chat completions), invokes tools or environments, and returns the trajectory reward.
   * - **Tool / Env Worker**
     - Optional
     - Wraps external tools or stateful sandboxes and environments in isolated worker processes so I/O does not block generation.
   * - **Dataset & Config**
     - Required
     - Provides task prompts or initial states, enables ``runner.async_mode: true`` and ``session_server.enable: true``, sets ``agentloop.task_name``, and assigns disjoint GPU placements for actor and rollout.

The built-in configuration supports Megatron and FSDP actors with multi-turn text, tool-calling, and multimodal embodied VLM agents (including content-addressed ``/media/<sha256>`` URL caching through ``SGLangRouterWorker`` and optional rollout-side payload disk spilling); see :doc:`Add an Agent <../extending/agents/index>` for the white-box and black-box code interfaces. When a workflow needs a different execution schedule, keep the same data plane and wire it into another runner as described next.

.. _session-server-custom-runner:

Reusing the Data Plane in Other Runners
---------------------------------------

Supporting a new task leaves the built-in async runner unchanged. To run a different execution loop—such as a synchronous or collocated runner, a custom multi-stage schedule, or a stateful environment workflow with its own runner—wire the session server HTTP proxy and local payload channels directly into that runner.

Any runner that drives the session server maintains two invariants:

1. **Unique group identity.** Every rollout request carries a unique group ID and task name so session servers can key sessions and local payloads per group.
2. **Complete batches with local cleanup.** When a group is aborted or filtered out (for example, by equal-reward filtering), the runner removes its local payload key and admits a replacement prompt so the actor still receives a full batch.

The runner coordinates the session server across four phases:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Phase
     - Coordinator Responsibilities
   * - **1. Launch**
     - Launch the session server worker groups round-robin across rollout nodes and one shared SGLang router on the first rollout node, then create local payload channels per session server.
   * - **2. Startup**
     - After rollout servers are ready, register their URLs with the router, start each session server against the router and payload channels, pass the session server URLs to the agent loop, push initial loaded weight versions after the first sync, and start sampling.
   * - **3. Per-step loop**
     - Pass the payload channels to actor training while watching the session server handles so a server crash aborts the run; push updated weight versions after every weight sync and collect session server metrics each step.
   * - **4. Shutdown**
     - Stop every session server and wait for in-flight handlers to finish before stopping the shared router.

For a working end-to-end reference, inspect how the Search-R1 entry script (``examples/agent/searchr1/train.py``) launches the session server worker groups and shared router for the built-in async runner. Before full training on a custom runner, enable ``session_server.verify_assembly: true`` for a few steps to confirm field-by-field parity against the direct path and verify that queued local payloads drain without leaking.

Where to Go Next
----------------

- **Configure and tune runs:** See :doc:`Agentic Workflows <../guides/agent-workflows/index>` for :doc:`Async Agentic RL <../guides/async_agentic>` and :doc:`Session Server <../guides/session_server>`.
- **Scale rollout capacity live:** See :ref:`Dynamic Rollout Scaling <dynamic-rollout-scaling>` to add or remove rollout instances without restarting training.
- **Implement a new agent task:** Follow :doc:`Add an Agent <../extending/agents/index>` to build a white-box agent loop or connect a black-box OpenAI API agent.
- **Browse end-to-end recipes:** Start from :doc:`Agentic RL <../examples/agentic/agents/index>` for runnable multi-turn agent configurations.
