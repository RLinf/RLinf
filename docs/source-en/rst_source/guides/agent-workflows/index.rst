Agentic Workflows
=================

Use these guides to run asynchronous multi-turn RL and keep trajectory payloads on rollout nodes with the session server. For the shared control-plane and data-plane architecture behind multi-turn agent training, see :doc:`Session Server Architecture <../../concepts/session_server_architecture>`.

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: Async Agentic RL
      :link: ../async_agentic
      :link-type: doc

      Overlap multi-turn rollout and actor training, tune admission limits and staleness bounds, and pick a weight-sync pause mode.

   .. grid-item-card:: Session Server
      :link: ../session_server
      :link-type: doc

      Keep trajectory payloads on rollout nodes, route groups through SGLang, and expose an OpenAI chat completions endpoint.

.. toctree::
   :hidden:

   Async Agentic RL <../async_agentic>
   Session Server <../session_server>
