Session Server
==============

The session server keeps multi-turn trajectories on the rollout nodes. The buffer worker on node 0 receives group metadata, and the actor fetches each turn’s inputs, responses, and logprobs to build training sequences. The session server fronts HTTP rollout servers (through a shared router or direct server endpoints) and exposes an OpenAI-compatible ``/v1/chat/completions`` endpoint.

For multi-turn image tasks, see :ref:`Send Images from a Custom Agent <session-server-images>`. For background, see :doc:`Session Server Architecture <../concepts/session_server_architecture>` and :doc:`Async Agentic RL <async_agentic>`. For embodied SGLang evaluation and RL (which run over ``session_server.transport: channel``), see :doc:`Embodied Rollout Model (SGLang) <../extending/sglang_embodied_model>`.

When to Use It
--------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Item
     - Summary
   * - **When to enable**
     - Trajectories share long prefixes, groups have large payloads (for example long contexts or large group sizes), node 0 memory is tight, or your agents call the OpenAI chat completions API.
   * - **Keep default when**
     - For agentic tasks: you use a synchronous or evaluation runner, need ``pause_mode: drain``, or run small jobs that do not need extra server processes. Embodied SGLang training and evaluation enable the session server automatically over ``transport: channel``.
   * - **What starts**
     - For agentic tasks: HTTP session servers on rollout nodes, per-server payload channels, and an optional shared router. For embodied SGLang tasks: channel-based session servers (``transport: channel``, no HTTP server) with an optional router.

Enable and Launch
-----------------

The setup below applies to **agentic** tasks (embodied SGLang runs enable the session server automatically over ``transport: channel``). Add ``session_server.enable: true`` to an asynchronous agentic config:

.. code-block:: yaml

   session_server:
     enable: true

Startup config validation for agentic tasks requires asynchronous mode (``runner.async_mode: true``), HTTP transport (``session_server.transport: http``), a server rollout backend (``backend_type: server``), ``retract`` or ``in_place`` pause mode, and the auto-scheduler disabled.

SGLang sessions need ``rollout.detokenize: true`` to use stop strings or a positive ``min_new_tokens``. When detokenization is off, SGLang sessions ignore the configured minimum and reject a positive minimum supplied per turn. Use ``stop_token_ids`` to stop generation without a tokenizer.

Managed vLLM servers keep their tokenizer active. Setting ``rollout.detokenize: false`` leaves their ``stop`` and ``min_new_tokens`` defaults in effect.

With vLLM, ``rollout.pause_mode: in_place`` resumes in-flight requests after a weight update using cached keys and values from the previous weights. Use ``retract`` to recompute them.

Backend Support
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Capability
     - SGLang (``server``)
     - vLLM 0.34.0 (``server``, CUDA 13)
   * - **Install**
     - ``rlinf install agentic`` (includes ``sglang_router``)
     - ``rlinf install agentic --engine vllm --vllm 0.34.0``
   * - **Actor backend**
     - Megatron or FSDP
     - FSDP (``algorithm.kl_beta: 0``, ``algorithm.reinpp_kl_beta: 0``)
   * - **Agent entrypoints**
     - Token-ID ``generate``, multimodal turns, and OpenAI ``/v1/chat/completions``
     - Token-ID text ``generate`` only (default ``agentloop.agentic_tokenizer``)
   * - **Routing**
     - Shared SGLang router (``rollout.router.enable: true``)
     - Direct server URLs (``rollout.router.enable: false``)
   * - **Placement & weight sync**
     - Disaggregated; RLinf P2P weight sync
     - Disaggregated (NCCL WTE) or single-node TP=PP=1 collocated (CUDA IPC WTE); each instance fits on one node
   * - **Rollout logprobs**
     - Full support, including ``topk_log_probs``
     - ``topk_log_probs: 0``; policy temperature ``1.0`` allows per-turn sampling overrides, while other values in ``[0.01, 2]`` require matching temperature without truncation, penalties, or token masks

Example: Search-R1
~~~~~~~~~~~~~~~~~~

``examples/agent/searchr1/config/train_qwen2.5_async_session_server.yaml`` inherits ``train_qwen2.5_async.yaml`` (Megatron actor on node 0, 8 TP1 SGLang rollout instances on node 1) and enables the Session Server with ``rollout.router.policy: manual``.

Start a 2-node Ray cluster (:doc:`multi_node`) and the retrieval server (:doc:`Search-R1 </rst_source/examples/agentic/searchr1/index>`), then launch from the head node with your local paths:

.. code-block:: bash

   rlinf train searchr1/train_qwen2.5_async_session_server \
     'data.train_data_paths=["./Search-R1-Data/train.jsonl"]' \
     rollout.model.model_path=./Qwen2.5-3B-Instruct \
     tools.search.server_addr=0.0.0.0:8000

For a single-node 8-GPU run without multi-node Ray setup, use ``examples/agent/searchr1/config/train_qwen2.5_fsdp_async_session_server.yaml`` (FSDP2 actor on GPUs 0–3, 4 TP1 SGLang rollout instances on GPUs 4–7):

.. code-block:: bash

   rlinf train searchr1/train_qwen2.5_fsdp_async_session_server \
     'data.train_data_paths=["./Search-R1-Data/train.jsonl"]' \
     rollout.model.model_path=./Qwen2.5-3B-Instruct \
     tools.search.server_addr=localhost:8000

For vLLM 0.34.0 on CUDA 13, ``examples/agent/searchr1/config/train_qwen2.5_fsdp_async_vllm.yaml`` inherits the GPU placement, paths, and retrieval server address from ``train_qwen2.5_fsdp_async_session_server.yaml``.

In the base YAML, replace the ``/path/to/...`` placeholders in ``rollout.model.model_path`` and ``data.train_data_paths`` with the model directory and training file paths. Set ``tools.search.server_addr`` to the retrieval server address (for example, ``localhost:8000``), then launch training.

.. code-block:: bash

   rlinf train searchr1/train_qwen2.5_fsdp_async_vllm

How It Works
------------

The session server splits scheduling (**control plane**) from trajectory storage (**data plane**); see :doc:`Session Server Architecture <../concepts/session_server_architecture>` for the full diagram and lifecycle:

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Plane
     - Traffic
     - Owners
   * - **Control**
     - Group metadata (rewards, weight versions, token counts, payload refs)
     - Buffer worker (admission, dropping, hand-off) & runner (training, weight sync)
   * - **Data**
     - Generate requests and recorded turn payloads
     - Session server, rollout engines, optional router, and payload channels (until the actor fetches them)

Each group flows through four steps:

1. **Open:** The agent loop opens one session per trajectory, pinning all sessions of a group to the same session server.

2. **Generate:** The session server forwards each turn to the rollout backend, records tokens, logprobs, and weight version, replies to the agent first, and writes to the payload channel in the background.

3. **Close:** The agent loop closes each trajectory, reports rewards, and records kept token lengths (for example, Search-R1 cuts at ``</search>``).

4. **Deliver:** Once the group completes, metadata goes to the buffer worker; at hand-off, the actor fetches the payloads and assembles training sequences.

Control calls (pause, resume, and weight sync) stay off the router path: rollout workers manage generation pauses while weights transfer directly from the actor to each rollout engine.

With disaggregated vLLM, RLinf assigns each rollout instance to one FSDP actor rank. Each sender broadcasts every weight bucket to all the model ranks of its assigned instances in a separate NCCL group. All FSDP ranks participate in weight gathers and error checks, including ranks without an instance.

For example, with two actor ranks and three TP=2 instances, actor 0 updates instances 0 and 1 while actor 1 updates instance 2. Both TP ranks of each instance receive the same broadcast. With a single instance, only actor 0 sends.

.. note::

   **Failure semantics:** Only connection failures to the router or rollout server are retried (before reaching an engine). An isolated payload write failure or timeout voids and drops that single group; a generate timeout, engine abort, or crashed payload channel stops the run.

.. _session-server-images:

Send Images from a Custom Agent
-------------------------------

With an FSDP or Megatron-Bridge Qwen3-VL / Qwen3.5-VL actor and an HTTP session server, call ``generate_multimodal`` from the first turn, even if it contains only text. Send only the new ``text`` and any new ``image_data`` each turn. The server retains previous images and replies. Leave ``session_server.verify_assembly=false``.

For multi-turn training, we recommend SGLang 0.5.22 and passing the new text's ``input_ids`` on every turn. This lets the server reuse the exact token IDs the model sampled. Include one placeholder per image and leave expansion to the processor.

Agents without a tokenizer can omit ``input_ids`` and send ``text`` alone. The session server encodes each turn's text delta and appends it to earlier rollout token IDs, preserving earlier sampled tokens. Set ``rollout.detokenize=true`` if your agent reads decoded text instead of ``output_ids``. For black-box OpenAI agents sending base64 ``image_url`` messages, see :doc:`Black-Box Agent </rst_source/extending/openai_agent>`.

This example sends a Base64-encoded image (``image_b64``) in ``run_session_trajectory``, then asks about the object's color. Render ``first_text`` with the chat template, including the question and ``<|vision_start|><|image_pad|><|vision_end|>``. Choose the follow-up text based on whether the first reply already ends with a stop token.

.. code-block:: python

   from rlinf.data.multimodal_episode import render_incremental_user_delta

   async def ask(text, images=None):
       return await self.session_proxy.generate_multimodal(
           binding.group_id,
           binding.session_id,
           text=text,
           input_ids=self.tokenizer.encode(text, add_special_tokens=False),
           image_data=images,
       )

   first = await ask(first_text, [image_b64])
   followup, after_eos = render_incremental_user_delta(
       self.tokenizer, {"role": "user", "content": "What color is it?"}, {}
   )
   ended = first["output_ids"][-1:] == [self.tokenizer.eos_token_id]
   reply = await ask(after_eos if ended else followup)
   text = self.tokenizer.decode(reply["output_ids"], skip_special_tokens=True)
   reward = float(text.strip() == answer.strip())
   return None, {}, reward

The runner closes the session and reports the reward. All turns form a single training sequence. If you need ``extra_fields_train``, replace the empty dictionary with a mapping such as ``{"extra_fields_train": {"idx_to_sub_traj": [0]}}``. Supply one value per field.

.. dropdown:: Troubleshoot mismatched images or token IDs

   - Send new images in the order of their markers in ``text``. Swapping two images' token counts can leave the total length unchanged.
   - Use the same resize and normalization settings for rollout and training.
   - SGLang 0.5.12.post1 can re-tokenize earlier replies even when you pass ``input_ids``. Compare individual token IDs because the total length may stay the same.
   - If a reply contains an image or video placeholder ID from the model configuration, the session server drops that group so the actor cannot mistake a reply token for a visual feature.

.. _session-server-disk-offload:

Offload Large Payloads to Disk
------------------------------

Multi-turn image trajectories or large per-token tensors can fill rollout-node memory when several groups buffer ahead of training. Set ``session_server.disk_offload.dir`` to offload large blobs to disk once queued payload memory crosses a watermark:

.. code-block:: yaml

   session_server:
     enable: true
     disk_offload:
       dir: /mnt/shared/rlinf_offload

While queued and in-flight payloads stay below ``session_server.disk_offload.max_memory_bytes`` (per server), turns remain in memory on the payload channel. Above that limit, the session server writes large images, top-K logprob tables, and tensor blobs of at least ``session_server.disk_offload.min_offload_bytes`` asynchronously to per-group temporary files, including for groups already in progress. Once actor training frees enough memory, later turns return to memory.

Choose the storage mode that matches your cluster filesystem:

- **Shared filesystem** (``shared_storage: true``, default): Mount the same directory on rollout, actor, and buffer worker nodes, such as Lustre or GPFS. Actors read blobs directly from disk and delete each file after reading; the buffer worker deletes dropped groups directly.
- **Local disk** (``shared_storage: false``): Write to node-local storage such as NVMe on rollout nodes. Actors fetch offloaded blobs from the rollout node's session server and delete them on read; the buffer worker deletes dropped groups over HTTP.

Set ``disk_offload.compression`` to ``"lz4"`` or ``"zstd"`` to reduce disk usage, and set ``disk_offload.max_disk_bytes`` to cap active offload space per server with backpressure. See the configuration reference below and :ref:`session-server-metrics` to monitor disk usage.

Choose a Routing Policy
-----------------------

When the shared router is enabled, set ``rollout.router.policy`` to control how the router assigns requests to rollout servers. ``cache_aware`` routing does not always balance load well: when tasks share a long system or instruction prefix (such as Search-R1), prefix matching keeps sending new groups to whichever server cached that prefix first, creating a severe hotspot while other servers sit nearly idle.

- ``manual`` (default): picks the least-loaded server for a group's first request and pins later turns of that group to the same server. **Keep this default whenever prompts share a common prefix.**
- ``cache_aware``: picks the server whose KV cache best matches the prefix. Use it only when prompts have diverse prefixes across groups.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/agentic_rl/async/session_server_router_load.png
   :align: center
   :width: 90%
   :alt: Paired boxplots of running requests per rollout instance comparing balanced manual routing against a severe instance 5 hotspot under cache_aware routing

   Per-instance running requests at prefill (Qwen2.5-1.5B, 12 rollout instances, 64 × 4 per step; boxes show P25–P75, diamonds show means, whiskers show min–max). Under ``cache_aware``, shared-prefix matching piles load onto instance 5 (mean 27.5, P75 56, max 79) while the other 11 instances average 4.7–5.6; under ``manual``, load stays balanced across all 12 instances (mean 6.1–7.3, P75 9–12, max 22–29).

With a single rollout instance, the router still works and logs a warning because it only adds a hop.

Multi-Node Deployment
---------------------

- **Network scope (SGLang):** Rollout engines listen on ``0.0.0.0`` so the router can reach remote nodes. Off-host requests are limited to ``/generate``, ``/health``, ``/server_info``, and ``/model_info``; other control endpoints return HTTP 403 remotely (loopback stays unrestricted).

- **Network scope (vLLM):** Single-node servers listen only on loopback, while multi-node NCCL servers listen on their Ray node IP and filter requests by TCP peer IP. Local requests are unrestricted, and only local clients can pause or resume generation or query the weight version. All remote hosts can call ``/v1/completions``, but each server accepts remote weight updates only from the node hosting its assigned actor rank.

- **Idle connections:** Clients must close idle HTTP connections before servers do. Config validation enforces this via ``keep_alive_s`` and ``engine_keep_alive_s``; keep the defaults unless needed.

.. warning::

   Export the same ``NCCL_IB_HCA`` value in both the shell running ``ray start`` and the shell launching ``train.py``. RLinf propagates the ``train.py`` process environment to workers.

   When running vLLM weight transfer, deploy on trusted hosts in an isolated network: weight transfer enables vLLM development routes, CUDA IPC accepts serialized Python objects, and peer-IP filtering grants access at the host level.

Monitoring and Reference
------------------------

.. _session-server-metrics:

Metrics to Watch
~~~~~~~~~~~~~~~~

Reported every step under ``rollout/session_server/`` (counts/times are per-step; bytes/queues are snapshots):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Metric
     - How to read it
   * - ``forward_count``, ``forward_time_total_s``, ``forward_time_avg_s``
     - Forwarded generate requests and total/mean latency (mean is reported only when ``forward_count > 0``).
   * - ``prefix_continuous``, ``prefix_rewritten``, ``prefix_underreported``
     - Turn prefix continuity. ``prefix_underreported`` must stay 0; token-ID agents should keep ``prefix_rewritten`` at 0 (chat agents may raise it).
   * - ``payload_write_failed``
     - Groups voided by payload write failures (should stay 0).
   * - ``pending_payload_bytes``
     - In-flight payload bytes. If near ``max_pending_payload_bytes``, raise the budget or add ``num_servers`` / ``payload_shards``.
   * - ``retained_history_bytes``, ``media_store_bytes``
     - Stateless multimodal turn history and content-addressed ``/media/<sha256>`` image bytes retained for live sessions (both return to 0 once active groups close).
   * - ``payload_queued_groups``, ``payload_queued_bytes``
     - Queued payload data. ``payload_queued_groups`` should track ``rollout/buffer/size``; a growing gap indicates leaked payloads.
   * - ``chat_reasoning_responses``, ``chat_tool_call_responses``, ``chat_tool_call_parse_failed``
     - Chat completions responses with parsed reasoning, tool calls, or unparseable tool-call blocks.
   * - ``offloaded_bytes``, ``offloaded_blobs_count``
     - Per-step bytes written to disk and offloaded blob count when ``session_server.disk_offload.dir`` is set.
   * - ``offloaded_disk_bytes``, ``offloaded_groups_active``
     - Live bytes and active offloaded group files on disk; both return to 0 once buffered groups drain.

Configuration and Limits
~~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: Verify Text-Only Trajectories

   Use ``session_server.verify_assembly=true`` only for text agents that send token IDs through ``generate``. Before training, the actor compares the assembled fields against the direct channel path and reports any mismatch by field name. Run this check for a few steps during setup because it reduces throughput.

.. dropdown:: Configuration reference (session_server & rollout.router)

   ``session_server``:

   .. list-table::
      :header-rows: 1
      :widths: 34 16 50

      * - Key
        - Default
        - Description
      * - ``enable``
        - ``False`` (agentic) / ``True`` (embodied SGLang)
        - Enable the session server data plane (auto-enabled when omitted and required to stay ``True`` for embodied SGLang runs).
      * - ``transport``
        - ``http`` (agentic) / ``channel`` (embodied)
        - Caller transport: ``http`` (required for agentic tasks and ``/v1/chat/completions``); ``channel`` (required for embodied tasks).
      * - ``num_servers``
        - ``1`` (agentic) / ``null`` (embodied)
        - Number of session servers placed round-robin over rollout nodes; ``null`` launches one server per rollout node.
      * - ``node_group``
        - ``null``
        - Optional Ray node group name restricting session server placement.
      * - ``payload_shards``
        - ``1``
        - Payload channel processes per server; raise if payload writes become CPU-bound.
      * - ``port``
        - ``8030``
        - Base port (server ``i`` uses ``port + i``).
      * - ``generate_timeout_s``
        - ``600``
        - Per-request timeout including weight-sync pauses; exceeding fails the run.
      * - ``max_concurrent_requests``
        - ``null``
        - Per-server cap on concurrent encoding and backend HTTP calls for embodied SGLang tasks (``>= 1``; ``null`` auto-derives a limit from the rollout worker count and data-parallel size, at least 2). Unused by agentic tasks, which bound concurrency via ``rollout_buffer.max_inflight_groups``.
      * - ``http_max_retries`` / ``http_retry_backoff_s``
        - ``0`` (train) / ``5`` (eval); ``1.0`` s
        - Retry limit and backoff for embodied backend HTTP calls; RL training keeps ``http_max_retries: 0``.
      * - ``per_task.<task>.generate_timeout_s``
        - ``generate_timeout_s``
        - Per-task override for the generate timeout.
      * - ``payload_put_timeout_s``
        - ``300``
        - Timeout for one payload write; exceeding voids the group.
      * - ``max_pending_payload_bytes``
        - 512 MiB
        - Backpressure budget for background writes; past it, replies wait for writes to finish.
      * - ``keep_alive_s``
        - ``5``
        - Idle HTTP keep-alive for the session server in whole seconds.
      * - ``engine_keep_alive_s``
        - ``120``
        - Rollout server idle HTTP keep-alive in whole seconds. For direct connections (including vLLM), set it above 4 s. With the SGLang router, set it above ``rollout.router.pool_idle_timeout_secs`` (default 50 s).
      * - ``verify_assembly``
        - ``False``
        - Field-by-field assembly check against the direct-channel path (text-only agents using ``generate``).
      * - ``topk_log_probs``
        - ``0``
        - Per-token top-K candidate logprobs collected from the engine for agentic score centering (``0`` disables collection and is required for vLLM).
      * - ``chat_template_kwargs``
        - ``{}``
        - Fixed chat template kwargs for ``/v1/chat/completions`` (for example ``clear_thinking``).
      * - ``use_media_urls``
        - ``True``
        - Serve historical multimodal turn images via content-addressed ``GET /media/<sha256>`` URLs (paired with ``rollout.sglang.mm_preprocess_cache_size_mb`` and ``trust_mm_content_hashes: True`` for O(1) cross-turn preprocess cache hits through the shared SGLang router).
      * - ``max_media_store_bytes``
        - 8 GiB
        - Memory cap in bytes for cached ``/media/<sha256>`` image blobs (positive integer or ``null`` for unbounded). Requests that would exceed this cap return HTTP 503.
      * - ``max_image_cache_bytes``
        - 2 GiB
        - Per-actor-rank CPU memory cap in bytes for the read-side multimodal image preprocessing LRU cache (``0`` disables caching, ``null`` removes the byte cap). Set ``data.pixel_dtype`` (for example, ``bf16`` or ``fp16``) to halve cached and transferred pixel tensor memory.
      * - ``merge_continuous_turns``
        - ``"auto"``
        - Merge consecutive turns that extend the previous prefix into one training sequence: ``"auto"`` merges multimodal trajectories only, ``True`` merges all continuous turns, and ``False`` trains each turn separately.
      * - ``suppress_visual_special_tokens``
        - ``False``
        - Apply ``-100.0`` logit bias to visual special tokens during sampling (incompatible with ``algorithm.score_centering: true`` and ``session_server.verify_assembly: true``).
      * - ``disk_offload.dir``
        - ``null``
        - Directory for per-group temporary offload files (agentic HTTP session servers only; ``null`` disables disk offload).
      * - ``disk_offload.shared_storage``
        - ``True``
        - Read and delete offloaded files directly on a shared filesystem mounted across rollout, actor, and buffer worker nodes (``True``), or fetch and delete local-disk files over the session server HTTP port (``False``).
      * - ``disk_offload.max_memory_bytes``
        - 4 GiB
        - Per-server in-memory byte watermark (queued plus in-flight) before disk offload begins (``0`` offloads every eligible blob immediately).
      * - ``disk_offload.min_offload_bytes``
        - 64 KiB
        - Minimum single-blob or top-K table size eligible for disk offload; smaller items stay in memory.
      * - ``disk_offload.max_disk_bytes``
        - ``0``
        - Per-server disk cap for active offload files, in bytes (``0`` disables the cap); writes wait for space to free before timing out.
      * - ``disk_offload.io_threads``
        - ``4``
        - Background worker threads per pool (write and read/control) per server for disk offload (``>= 1``).
      * - ``disk_offload.compression``
        - ``"none"``
        - Blob compression codec: ``"none"``, ``"lz4"``, or ``"zstd"`` (incompressible blobs fall back to raw storage).

   ``rollout.router`` (separate from ``router_server_args`` in :doc:`SGLang Server & Routing <sglang_server>`):

   .. list-table::
      :header-rows: 1
      :widths: 34 16 50

      * - Key
        - Default
        - Description
      * - ``enable``
        - ``True`` (agentic) / ``False`` (embodied)
        - Launch the shared SGLang router (required for SGLang agents, disabled for vLLM; embodied tasks require a router build with embodied routes when enabled).
      * - ``type``
        - ``sglang``
        - Router backend type (must be ``sglang``).
      * - ``node_group``
        - ``null``
        - Optional Ray node group name restricting router placement.
      * - ``policy``
        - ``manual`` (agentic) / ``round_robin`` (embodied)
        - ``manual`` or ``cache_aware`` for agentic; ``round_robin``, ``random``, ``manual``, or ``cache_aware`` for embodied.
      * - ``assignment_mode``
        - ``min_load``
        - How ``manual`` picks an engine for a new group.
      * - ``request_timeout_secs``
        - ``1800`` (agentic) / ``600`` (embodied)
        - Router request timeout (must be ``>=`` every generate timeout).
      * - ``max_idle_secs``
        - ``600``
        - How long the router remembers a group-to-engine binding after its last request.
      * - ``disable_health_check``
        - ``True``
        - Must stay ``True`` (router health probes generate tokens).
      * - ``disable_retries``
        - ``True``
        - Prevents the router from silently resampling requests.

.. dropdown:: Limitations

   .. list-table::
      :header-rows: 1
      :widths: 28 72

      * - Area
        - Limitation
      * - Runner & backend
        - Agentic tasks require the async runner with SGLang or vLLM (embodied SGLang tasks use ``transport: channel`` in synchronous RL and standalone evaluation). To wire another runner, see :ref:`Reusing the Data Plane in Other Runners <session-server-custom-runner>`.
      * - Multimodal actor
        - Built-in multimodal session server training supports FSDP actors and Megatron-Bridge Qwen3-VL / Qwen3.5-VL actors (set ``actor.optim.overlap_grad_reduce: False`` when vision modules are unfrozen); other Megatron models fail fast on multimodal payloads.
      * - Chat streaming
        - No token-by-token streaming: ``stream: true`` returns the full turn in one chunk followed by ``[DONE]``.
      * - Chat parameters
        - Does not support ``tool_choice: required``, named functions, or ``response_format``; ignores ``seed``.
      * - Assembly check
        - ``session_server.verify_assembly`` supports only text agents using ``generate`` and rejects chat completions and multimodal requests.
      * - Extra fields & logging
        - Only ``extra_fields_train`` is accepted; ``agentloop.print_outputs`` prints only when ``verify_assembly`` is enabled.
      * - Fault tolerance
        - If a session server exits, the run terminates without automatic restart.
      * - Payload disk offload
        - ``session_server.disk_offload.dir`` supports agentic HTTP session servers only; offloaded files are temporary and removed on shutdown.

Related Extensions
------------------

- **Connect a black-box OpenAI API agent:** See :doc:`Black-Box Agent </rst_source/extending/openai_agent>` to point ``AsyncOpenAI`` at ``/sessions/<session id>/v1/chat/completions``.
- **Reuse the data plane in another runner:** See :ref:`Reusing the Data Plane in Other Runners <session-server-custom-runner>` when building a runner other than the built-in async runner.
