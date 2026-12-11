Rollout 后端与服务
==================

需要切换或调优推理引擎时查阅本组指南：管理 SGLang 与 vLLM 版本、部署 SGLang 推理服务、以 HTTP 客户端接入外部推理，或用 PhyAI、DuoRT、ApxInf 加速具身 VLA policy rollout。

.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card:: SGLang 与 vLLM 版本选择
      :link: ../version
      :link-type: doc

      选择与当前 PyTorch 和任务兼容的 SGLang / vLLM 版本。

   .. grid-item-card:: SGLang 服务与路由
      :link: ../sglang_server
      :link-type: doc

      通过 RLinf 的 SGLang 服务与路由层承载 LLM 或具身模型推理。

   .. grid-item-card:: 异步 HTTP 推理客户端
      :link: ../inference_http_client
      :link-type: doc

      以异步 HTTP 方式对接外部或远程推理服务。

   .. grid-item-card:: PhyAI 具身推理后端
      :link: phyai
      :link-type: doc

      使用 PhyAI 加速 LIBERO 上 π₀.₅ 的 policy 推理，支持 PPO 训练和独立 HTTP 服务评测。

   .. grid-item-card:: DuoRT 具身推理后端
      :link: duort
      :link-type: doc

      使用 DuoRT 双系统 CUDA Graph 引擎加速具身 VLA rollout，支持原位权重热更新的 PPO 训练与异步 RTC 评测。

   .. grid-item-card:: ApxInf 具身评测后端
      :link: ../apxinf
      :link-type: doc

      在 LIBERO 上用进程内 Rust/CUDA 后端加速 OpenPI π₀.₅ 评测。

.. toctree::
   :hidden:

   SGLang 与 vLLM 版本选择 <../version>
   SGLang 服务与路由 <../sglang_server>
   异步 HTTP 推理客户端 <../inference_http_client>
   PhyAI 具身推理后端 <phyai>
   DuoRT 具身推理后端 <duort>
   ApxInf 具身评测后端 <../apxinf>
