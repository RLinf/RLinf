Guides
======

Follow these guides in the order you scale a run: get logging and checkpoints right, expand to multiple nodes, diagnose bottlenecks and speed up throughput, run multi-turn agentic workflows, and customize rollout backends when needed.

Where Are You in Your Run?
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 42 24

   * - Current Goal
     - What You Will Set Up
     - Start Here
   * - Run, monitor, and manage a training job
     - Logging, resume, checkpoint conversion, LoRA, multi-env training, Qwen3.5 multi-turn visual Agent RL
     - :doc:`Configure & Run <configure/index>`
   * - Scale beyond one GPU or one machine
     - Multi-node Ray, heterogeneous clusters, cloud-edge, placement, 5D parallelism, dynamic scheduling
     - :doc:`Scale to a Cluster <launch-scale/index>`
   * - Training is slow or GPUs sit idle
     - Profiling first, then pipeline mode, decoupled envs, observation compression, RTC, FUSCO
     - :doc:`Profile & Speed Up <performance/index>`
   * - Run asynchronous multi-turn agent RL
     - Async Agentic RL admission & staleness tuning, session server data plane, OpenAI chat endpoint
     - :doc:`Agentic Workflows <agent-workflows/index>`
   * - Switch or serve a dedicated rollout engine
     - SGLang & vLLM versions, SGLang server, HTTP inference client, PhyAI, ApxInf
     - :doc:`Rollout Backends <rollout-engines/index>`

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: 1. Configure & Run
      :link: configure/index
      :link-type: doc

      Track metrics, resume runs, convert checkpoints, enable LoRA, train across multiple environments, and set up Qwen3.5 visual Agent RL.

   .. grid-item-card:: 2. Scale to a Cluster
      :link: launch-scale/index
      :link-type: doc

      Launch across nodes, heterogeneous CPU/GPU clusters, cloud-edge links, 5D parallelism, and dynamic scheduling.

   .. grid-item-card:: 3. Profile & Speed Up
      :link: performance/index
      :link-type: doc

      Profile bottlenecks first, then enable pipelining, decoupled envs, observation compression, RTC, or FUSCO.

   .. grid-item-card:: 4. Agentic Workflows
      :link: agent-workflows/index
      :link-type: doc

      Run asynchronous multi-turn RL with the rollout buffer and keep trajectory payloads on rollout nodes with the session server.

   .. grid-item-card:: 5. Rollout Backends
      :link: rollout-engines/index
      :link-type: doc

      Choose SGLang or vLLM versions, run SGLang servers and HTTP clients, or accelerate embodied rollout with PhyAI and ApxInf.

Looking for teleoperation, data collection, or two-node robot launch? See :doc:`Real-World Workflows <../examples/real_world_workflows_index>`.
