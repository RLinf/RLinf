Rollout Backends
================

Pick these guides when selecting or tuning a rollout engine: switching SGLang and vLLM versions, running a standalone SGLang router/server, calling inference over HTTP, or accelerating embodied VLA rollouts with PhyAI, DuoRT, and ApxInf.

.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card:: SGLang & vLLM Versions
      :link: ../version
      :link-type: doc

      Select compatible SGLang, vLLM, and PyTorch versions for your environment.

   .. grid-item-card:: SGLang Server & Routing
      :link: ../sglang_server
      :link-type: doc

      Serve LLMs and embodied policies through RLinf's SGLang server and router.

   .. grid-item-card:: Inference HTTP Client
      :link: ../inference_http_client
      :link-type: doc

      Send asynchronous rollout requests to external or remote inference servers.

   .. grid-item-card:: PhyAI Rollout Backend
      :link: phyai
      :link-type: doc

      Accelerate π₀.₅ policy inference on LIBERO with PhyAI for PPO training or standalone HTTP evaluation.

   .. grid-item-card:: DuoRT Rollout Backend
      :link: duort
      :link-type: doc

      Accelerate VLA rollouts with DuoRT's decoupled Slow-Fast CUDA-Graph engine for PPO training with in-place weight updates and asynchronous RTC evaluation.

   .. grid-item-card:: ApxInf Rollout Backend
      :link: ../apxinf
      :link-type: doc

      Run in-process Rust/CUDA rollouts for OpenPI π₀.₅ evaluation on LIBERO.

.. toctree::
   :hidden:

   SGLang & vLLM Versions <../version>
   SGLang Server & Routing <../sglang_server>
   Inference HTTP Client <../inference_http_client>
   PhyAI Rollout Backend <phyai>
   DuoRT Rollout Backend <duort>
   ApxInf Rollout Backend <../apxinf>
