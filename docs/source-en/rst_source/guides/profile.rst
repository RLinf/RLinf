Performance Profiling
=====================

RLinf offers complementary tools for understanding performance, aimed at
different levels:

- **GPU profiling** (``cluster.profiling``): low-level, system profiling of
  *individual* worker processes. It wraps selected worker groups with a
  backend-specific profiler (``nsys``/``rocprof-sys``/``xprofiler``) to capture
  accelerator kernels, memory traffic, NVTX ranges, and CPU activity. Use it to
  answer "what is one device/process doing, kernel by kernel?".
- **PyTorch Profiler** (``use_profiler`` + ``profiler``): in-process operator
  traces for CPU, CUDA, and Ascend NPU, shared by Megatron, FSDP, and HF
  rollout workers. Record a few listed steps to answer "what do the kernels and
  AI Core metrics of this step look like?". See `PyTorch Profiler`_ below.
- **Tracing** (``cluster.tracer``): a lightweight, high-level timeline of RLinf's
  own timed sections *across all workers and the runner* — steps, phases, and
  worker RPCs such as ``generate``, ``run_training``, and ``interact``. It has
  negligible overhead and answers "how do the stages across workers overlap, and
  where is the critical path?". See `Tracing`_ below.
- **Hardware statistics** (``cluster.hardware_stats``): per-worker sampling of
  device load — AI Core utilization on Ascend and memory occupancy — aggregated
  per training step under the ``hw/`` metric namespace. It answers "how busy
  are the compute cards over a step?" at negligible overhead. See
  `Hardware Statistics`_ below.
- **Process metrics** (``runner.perf_monitor``): per-step CPU time, average
  cores, memory, and allocator usage for FSDP and SFT actors, Reasoning
  actors and PPO critics, HF rollout, and env workers. See `Process Metrics`_
  below.

The tools are independent and can be enabled together. The rest of this page
covers GPU profiling first, then PyTorch Profiler, tracing, hardware statistics,
and process metrics.

RLinf supports wrapping selected worker groups with a backend-specific profiler
command. The backend is selected by the required ``backend`` field:

- ``nsight`` — NVIDIA Nsight Systems (``nsys profile``)
- ``rocprof_sys`` — AMD ROCm Systems Profiler (``rocprof-sys-python``)
- ``xprofiler`` — Kunlunxin XProfiler (``xprofiler``)

All backends share the same common fields (``enabled``, ``worker_groups``,
``steps``, ``output_dir``). Backend-specific options live under their own keys.


How To Enable It
------------------------------

Add the profiling preset to ``defaults`` in your YAML:

.. code-block:: yaml

   defaults:
     - hybrid_engines/fsdp@actor.fsdp_config
     - weight_syncer/patch_syncer@weight_syncer
     - profile/default@cluster.profiling

The corresponding config file is ``examples/embodiment/config/profile/default.yaml``.
To switch backends, override ``cluster.profiling.backend`` in your main YAML or on
the Hydra CLI (see the backend-specific sections below).


Common Fields
------------------------------

These fields apply to every profiling backend:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Field
     - Default
     - Description
   * - ``backend``
     - *(required)*
     - Profiling backend: ``"nsight"``, ``"rocprof_sys"``, or ``"xprofiler"``.
   * - ``enabled``
     - ``true``
     - Master switch. Set to ``false`` to disable without removing the config.
   * - ``worker_groups``
     - ``null``
     - List of worker group names to profile. ``null`` means no workers are profiled.
   * - ``steps``
     - ``null``
     - Training step indices to gate profiling around. ``null`` means full worker lifetime.
   * - ``output_dir``
     - *(auto-derived)*
     - Directory for profiling output. When omitted, defaults to ``<log_path>/<experiment_name>/profiling/``.


The ``enabled`` Flag
------------------------------

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       enabled: false

When ``enabled: false``:

- Workers are not wrapped with a profiler command.
- No output directory is created.
- The rest of the config can stay in place for later reuse.


Output Directory
------------------------------

By default, reports are written under:

.. code-block:: text

   runner.logger.log_path/runner.logger.experiment_name/profiling/

For example:

.. code-block:: text

   ../results/libero_spatial_ppo_openpi/profiling/

To override, set ``output_dir`` explicitly:

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       output_dir: /path/to/profiles/my_run


How To Override Worker Groups
------------------------------

Override ``worker_groups`` directly in the main YAML:

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       worker_groups: [ActorGroup, RolloutGroup]

If ``worker_groups`` is omitted or ``null``, no worker is profiled.

One subtle point: ``ChannelWorker`` instances are not children of
``ActorGroup`` or ``RolloutGroup`` ranks. ``Channel.create(name)`` launches a
separate worker group whose group name is usually ``Env``, ``Rollout``, or
``Actor``. Profiling ``ActorGroup`` does not automatically include the ``Actor``
channel worker. Add those channel group names explicitly if you want channel-side
traces.

For the built-in embodied runners:

- ``ActorGroup``: actor compute workers
- ``RolloutGroup``: rollout compute workers
- ``EnvGroup``: environment compute workers
- ``Actor``: the channel worker behind ``Channel.create("Actor")``
- ``Rollout``: the channel worker behind ``Channel.create("Rollout")``
- ``Env``: the channel worker behind ``Channel.create("Env")``


How To Profile Only Specific Training Steps
-------------------------------------------

By default, profiling covers the entire worker lifetime. ``steps`` restricts
collection to specific training steps:

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       enabled: true
       steps: [3]            # only profile global step 3

Multiple steps:

.. code-block:: yaml

   cluster:
     profiling:
       steps: [3, 10, 50]

Hydra CLI:

.. code-block:: bash

   python ... '+cluster.profiling.steps=[3]'

When ``steps`` is set:

- For the ``nsight`` backend, RLinf automatically injects
  ``capture-range=cudaProfilerApi`` and ``capture-range-end=stop`` into
  ``options``.
- The embodied runner calls ``torch.cuda.profiler.start()`` before each listed
  step and ``torch.cuda.profiler.stop()`` after it.
- The resulting trace covers only those steps.
- For ``xprofiler``, device activity is captured for the full worker lifetime.
  Setting ``steps`` marks each listed step with a step NVTX range and enables
  worker NVTX annotations only during those steps.


NVIDIA: Nsight Systems (``backend: nsight``)
---------------------------------------------

Default Preset
~~~~~~~~~~~~~~

The built-in ``profile/default`` preset looks like this:

.. code-block:: yaml

   backend: nsight
   enabled: true
   worker_groups: [ActorGroup, RolloutGroup, EnvGroup, Actor, Rollout, Env]
   options:
     t: cuda,cudnn,cublas,nvtx,osrt
     sample: process-tree
     cpuctxsw: process-tree
     cudabacktrace: all
     osrt-threshold: 1000
   flags: []

Overriding ``nsys profile`` Options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``options`` maps to ``nsys profile`` flags that take values; ``flags`` emits
bare flags:

.. code-block:: yaml

   cluster:
     profiling:
       backend: nsight
       options:
         t: cuda,cudnn,cublas,nvtx,osrt
         sample: process-tree
         backtrace: fp
         capture-range: cudaProfilerApi
         capture-range-end: stop
       flags: [python-backtrace]

Rendering rules:

- Single-character keys → ``-t cuda,...``
- Multi-character keys → ``--backtrace=fp``
- ``flags`` entries → ``--python-backtrace``

Useful options:

- ``t``: traced APIs (``cuda``, ``cudnn``, ``cublas``, ``nvtx``, ``osrt``)
- ``sample``: CPU sampling mode
- ``backtrace``: CPU backtrace method (``lbr``, ``fp``, ``dwarf``)
- ``cpuctxsw``: CPU thread scheduling trace
- ``cudabacktrace``: CUDA API backtraces (adds overhead)
- ``capture-range`` / ``capture-range-end``: scope collection to NVTX or CUDA profiler API ranges

Compute-Path NVTX Annotations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RLinf decorates the hot path of actor, rollout, and env workers with
``@Worker.timer("...")``. The decorator records RLinf timer metrics and opens an
accelerator-specific profiling range through ``AcceleratorUtil.profiling_range``.
For the ``nsight`` backend these ranges appear as labelled NVTX intervals in the
timeline and in ``nsys stats --report nvtx_sum``.

The profiling range is emitted only while a profiling window is active. When
profiling is off, ``Worker.timer`` still records timing metrics and the
accelerator profiling range falls back to a no-op.

Built-in annotations:

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Worker group
     - NVTX label
     - What it covers
   * - Actor
     - ``actor/recv_traj``
     - Receiving a trajectory batch from the rollout / env side
   * - Actor
     - ``actor/compute_adv``
     - Advantage / return computation
   * - Actor
     - ``actor/run_training``
     - Policy / value optimization step (forward + backward + optimizer)
   * - Actor
     - ``actor/sync_model_to_rollout``
     - Weight broadcast from actor to rollout workers
   * - Rollout
     - ``rollout/recv_obs``
     - Pulling observations from the env channel
   * - Rollout
     - ``rollout/predict``
     - Single-step policy forward pass
   * - Rollout
     - ``rollout/generate``
     - Multi-step generation / unroll
   * - Rollout
     - ``rollout/generate_epoch``
     - A full rollout epoch
   * - Rollout
     - ``rollout/send_actions``
     - Sending actions back to env workers
   * - Rollout
     - ``rollout/send_traj``
     - Shipping completed trajectories to the actor side
   * - Rollout (async)
     - ``rollout/poll_weight_sync`` / ``rollout/request_weight_sync``
     - Async weight-sync handshake with the actor
   * - Env
     - ``env/recv_actions``
     - Receiving the next-action batch from the rollout side
   * - Env
     - ``env/step`` / ``env/bootstrap_step``
     - One simulator step (and the warm-up step at episode start)
   * - Env
     - ``env/interact`` / ``env/interact_once``
     - The full env interaction loop (and a single sub-iteration of it)
   * - Env
     - ``env/send_obs`` / ``env/send_rollout_trajectories``
     - Pushing observations / completed rollouts downstream

Decorating your own worker method:

.. code-block:: python

   from rlinf.scheduler.worker import Worker

   class MyWorker(Worker):
       @Worker.timer("my_worker/my_phase")
       def my_phase(self, batch):
           ...

Ad-Hoc Profiling Ranges
~~~~~~~~~~~~~~~~~~~~~~~

For one-off in-function annotations:

.. code-block:: python

   from rlinf.scheduler.hardware import AcceleratorUtil

   class MyWorker(Worker):
       def my_phase(self, batch):
           with AcceleratorUtil.profiling_range(
               self._accelerator_type, "my_worker/inner_phase"
           ):
               run_inner_phase(batch)

``AcceleratorUtil.profiling_range`` dispatches to the current accelerator
backend. It is a no-op when the accelerator has no registered profiling range
implementation or when profiling is not active.


AMD: ROCm Systems Profiler (``backend: rocprof_sys``)
-------------------------------------------------------

Minimal Configuration
~~~~~~~~~~~~~~~~~~~~~

Configure ``rocprof_sys`` inline in your run config:

.. code-block:: yaml

   backend: rocprof_sys
   enabled: true
   worker_groups: [ActorGroup, RolloutGroup, EnvGroup]
   args:
     T: hip           # trace HIP API calls

RLinf wraps each matching worker's Python interpreter with:

.. code-block:: text

   rocprof-sys-python [args] -- <python_interpreter>

Overriding ``rocprof-sys-python`` Arguments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``args`` maps to ``rocprof-sys-python`` flags that take values:

.. code-block:: yaml

   cluster:
     profiling:
       backend: rocprof_sys
       args:
         T: hip,hsa,rccl     # single-char key → -T hip,hsa,rccl
         output-format: json  # multi-char key  → --output-format=json

Rendering rules:

- Single-character keys → ``-T hip,hsa,rccl``
- Multi-character keys → ``--output-format=json``

Injecting Environment Variables
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``env`` to pass extra environment variables to profiled workers:

.. code-block:: yaml

   cluster:
     profiling:
       backend: rocprof_sys
       env:
         ROCPROFSYS_SAMPLING_FREQ: "100"

RLinf automatically derives ``ROCPROFSYS_OUTPUT_PATH`` and
``ROCPROFSYS_OUTPUT_PREFIX`` from ``output_dir``; values provided in ``env``
take precedence.


Kunlunxin: XProfiler (``backend: xprofiler``)
----------------------------------------------

Minimal Configuration
~~~~~~~~~~~~~~~~~~~~~

Before starting Ray and launching training, ensure that the ``xprofiler``
executable is available on each node's ``PATH``. Enable ``xprofiler`` in your
training configuration:

.. code-block:: yaml

   cluster:
     profiling:
       backend: xprofiler
       enabled: true
       worker_groups: [ActorGroup]

RLinf launches the selected workers with ``xprofiler``. By default, it
saves a trace file (``.json``) and a performance report (``.csv``) for
each worker in ``output_dir``.

XProfiler captures device activity throughout the worker's lifetime.
The ``steps`` parameter controls only which training steps receive NVTX
annotations. By default, RLinf annotates all training steps. To investigate
specific steps, list their indices in ``steps``. For example, setting
``steps: [3]`` annotates only the fourth training step and the operations
within it.

Overriding ``xprofiler`` Arguments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following fields are specific to ``xprofiler``.

.. list-table::
   :header-rows: 1
   :widths: 18 24 58

   * - Field
     - RLinf default
     - Description
   * - ``options``
     - ``xpu: all``, ``r: 500``
     - Specify command-line options that require values.

       Available options:

       - ``xpu`` specifies the devices to profile. It supports a single
         device (``"0"``), multiple devices (``"0,1"``), or all devices
         visible to the worker (``all``).
       - ``r`` sets the trace time resolution (ns).
       - ``b`` sets the trace buffer size (MB).
       - ``cpu-sampling-interval`` sets the CPU sampling interval (ns).
       - ``e`` and ``report-csv-file`` specify the output paths for the trace
         file and the CSV performance report, respectively. By default,
         RLinf generates both paths under ``output_dir``.

       To disable a default flag, set ``report``, ``xputx``, or ``cpu`` to
       ``false`` in ``options``. For example, ``cpu: false`` disables CPU
       monitoring.
   * - ``flags``
     - ``report``, ``xputx``, and ``cpu`` enabled
     - Specify command-line flags that require no values. Flag names must
       not overlap with option names in ``options``.

       Default flags:

       - ``report`` collects performance statistics and exports a CSV report.
       - ``xputx`` captures XPUTX events to record NVTX annotations.
       - ``cpu`` enables CPU monitoring.

       Optional flags:

       - ``s`` traces kernel execution on the SSE.
       - ``A`` traces XRE API calls on the CPU.
       - ``gzip`` compresses the output files.
   * - ``socket_dir``
     - ``/tmp``
     - Set the parent directory for per-worker temporary socket directories.
       RLinf creates an ``xp.XXXXXX`` subdirectory for each worker, and
       ``<socket_dir>/xp.XXXXXX/xprofiler.sock`` must be shorter than 108
       bytes (at most 82 bytes for ``socket_dir``).
   * - ``library_path``
     - ``null``
     - Set the absolute path to the NVTX compatibility library ``libxpuToolsExt.so``.
   * - ``env``
     - ``null``
     - Set extra environment variables for profiled workers, such as
       ``LD_LIBRARY_PATH``. Do not rely on ``env`` to locate ``xprofiler``:
       ``xprofiler`` must already be on each node's ``PATH`` when Ray starts.

RLinf automatically manages ``--socket-path`` and the internal socket
environment variables. Use ``socket_dir`` to set the socket directory and
``library_path`` to specify the NVTX compatibility library. Do not override
them manually.

Custom configuration example:

.. code-block:: yaml

   cluster:
     profiling:
       backend: xprofiler
       enabled: true
       worker_groups: [ActorGroup]
       options:
         xpu: "0"
         b: 512
         cpu: false
       flags: [s]

Notes
~~~~~

If multiple workers share an XPU, run XProfiler on only one of them at a time.

- If multiple worker groups share the same XPUs, specify only one group in
  ``worker_groups`` at a time.

  .. code-block:: yaml

     cluster:
       num_nodes: 1
       component_placement:
         actor,env,rollout: "0-1"
       profiling:
         backend: xprofiler
         enabled: true
         worker_groups: [ActorGroup]

- If each worker group uses a separate set of XPUs, you can profile multiple
  groups simultaneously.

  .. code-block:: yaml

     cluster:
       num_nodes: 1
       component_placement:
         actor: "0-1"
         rollout: "2-3"
         env: "4-5"
       profiling:
         backend: xprofiler
         enabled: true
         worker_groups: [ActorGroup, RolloutGroup, EnvGroup]


PyTorch Profiler
------------------------------

RLinf's in-process profiler supports CPU, CUDA, and Ascend NPU. It selects a
backend (``torch.profiler`` on CPU/CUDA, ``torch_npu.profiler`` on NPU) so all
components share one config, one schedule, and one output convention.

Coverage:

.. list-table::
   :header-rows: 1
   :widths: 28 30 42

   * - Component
     - Config
     - Backend and mode
   * - Megatron actor/critic
     - ``use_profiler`` and ``profiler`` under ``actor.megatron`` or
       ``critic.megatron``
     - CUDA, schedule mode. On Ascend the NPU backend is wired, but the Megatron
       stack is not ported yet, so only CUDA is supported today.
   * - FSDP supermimic
     - ``actor.use_profiler`` + ``actor.profiler``
     - CUDA and NPU, schedule mode.
   * - FSDP embodied actor
     - ``actor.use_profiler`` + ``actor.profiler``
     - CUDA and NPU, step-window mode. Each training update records one window.
   * - HF rollout
     - ``rollout.use_profiler`` + ``rollout.profiler``
     - CUDA and NPU, step-window mode.
   * - SGLang/vLLM rollout
     - —
     - Not supported; those engines run their profiler in a separate process.

``profiler`` fields:

.. list-table::
   :header-rows: 1
   :widths: 22 24 54

   * - Field
     - Default
     - Description
   * - ``output_dir``
     - required or derived
     - Trace directory. Set it for Megatron and FSDP supermimic. When omitted,
       the FSDP embodied actor and HF rollout use
       ``<log_path>/<experiment_name>/profiling/actor`` and ``.../rollout``.
   * - ``activities``
     - ``["cpu", "cuda"]``
     - Activities to collect: ``"cpu"``, ``"cuda"``, or ``"npu"``. On the NPU
       backend ``"cuda"`` is mapped to NPU with one warning; on the torch backend
       ``"npu"`` raises an error at startup.
   * - ``device``
     - ``"auto"``
     - Backend: ``"auto"``, ``"cuda"``, ``"npu"``, or ``"cpu"``. ``auto``
       selects NPU for NPU workers, CUDA for other accelerator workers, and CPU
       otherwise.
   * - ``steps``
     - ``null``
     - Steps to record. ``null`` selects schedule mode; a non-empty list of
       non-negative ints selects step-window mode.
   * - ``max_calls``
     - ``null``
     - Cap on recorded windows in step-window mode. Rollout records one window
       per training step, so use this only to limit the total number of windows.
   * - ``profiler_level``
     - ``"Level1"``
     - ``torch_npu`` ``ProfilerLevel`` member name (NPU only).
   * - ``aic_metrics``
     - ``"PipeUtilization"``
     - ``torch_npu`` ``AiCMetrics`` member name (NPU only).
   * - ``record_shapes``
     - ``false``
     - Record operator input shapes.
   * - ``profile_memory``
     - ``true``
     - Record memory allocation.
   * - ``with_stack``
     - ``false``
     - Record Python call stacks for operators.
   * - ``with_flops``
     - ``true``
     - Estimate FLOPs. Dropped with a warning when the ``torch_npu`` version
       does not accept it.
   * - ``with_modules``
     - ``false``
     - Associate operators with the ``nn.Module`` hierarchy.
   * - ``export_tensorboard``
     - ``true``
     - Write TensorBoard-format traces (schedule mode).
   * - ``export_chrome_trace``
     - ``true``
     - Write a Chrome trace JSON file (schedule mode).
   * - ``chrome_filename_prefix``
     - ``"chrome_trace"``
     - Prefix of the Chrome trace file.
   * - ``schedule_warmup``
     - ``1``
     - Warmup steps per cycle (schedule mode).
   * - ``schedule_active``
     - ``3``
     - Recorded steps per cycle (schedule mode).
   * - ``schedule_repeat``
     - ``2``
     - Number of cycles (schedule mode).

Unknown keys and invalid ``steps`` or ``max_calls`` values fail at construction.

Two modes
~~~~~~~~~~~~~~~~~~

**Schedule mode** (``steps: null``): the profiler repeats the configured
warmup and recording cycle; the wait length is derived from the micro-batch
count. Megatron and FSDP supermimic use this mode. Output goes to
``<output_dir>/tensorboard/fwd`` and ``.../fwd_bwd``, or to
``<output_dir>/fwd`` and ``.../fwd_bwd`` when Chrome export is selected instead
of TensorBoard.

**Step-window mode** (``steps`` non-empty): the worker records one window around
each selected training update (FSDP embodied actor) or rollout step (HF
rollout). Each recorded window writes under
``<output_dir>/rank<rank>/step<step>`` so several steps do not overwrite each
other. In async or decoupled runs, rollout ``steps`` refer to the weight version
the worker is serving, which can differ from the runner's global step between
syncs.

Ascend NPU output
~~~~~~~~~~~~~~~~~~

On Ascend, ``torch_npu`` writes the trace itself; open ``trace_view.json`` in
the step directory with MindStudio Insight or TensorBoard. Characters that
``torch_npu`` rejects, such as ``:`` in timestamped log directories, are
replaced with an underscore. Keep async profiling windows short and avoid
``with_stack: true`` for long runs.

Preset and enabling
~~~~~~~~~~~~~~~~~~~

The preset ``examples/embodiment/config/profile/profiler.yaml`` holds the
common fields with NPU-oriented defaults. Add it to ``defaults``:

.. code-block:: yaml

   defaults:
     - profile/profiler@actor.profiler
     - profile/profiler@rollout.profiler

After adding the preset to ``defaults``, enable the switches and list the steps
to record in your YAML:

.. code-block:: yaml

   actor:
     use_profiler: true
     profiler:
       steps: [1]
   rollout:
     use_profiler: true
     profiler:
       steps: [1]
       max_calls: 1

Or enable them from the Hydra CLI:

.. code-block:: bash

   rlinf train libero_goal_grpo_openvlaoft \
       +actor.use_profiler=true actor.profiler.steps=[3,10] \
       +rollout.use_profiler=true rollout.profiler.steps=[3,10]

The preset uses ``activities: ["cpu", "npu"]``. On CUDA set
``activities: ["cpu", "cuda"]``; requesting an activity the resolved backend
does not support fails at startup. Profiling adds overhead and writes large
traces, so record a few steps.


Recommended Workflow
------------------------------

NVIDIA first pass:

- Start with ``profile/default@cluster.profiling``.
- Keep ``enabled: true`` and use the preset as-is for both CUDA-side and CPU
  runtime visibility.
- Avoid ``capture-range: nvtx`` until you have confirmed the target workers
  emit NVTX ranges.
- Use ``steps: [3]`` to limit trace size on long runs.

AMD first pass:

- Configure ``rocprof_sys`` inline:

  .. code-block:: yaml

     cluster:
       profiling:
         backend: rocprof_sys
         enabled: true
         worker_groups: [ActorGroup, RolloutGroup, EnvGroup]
         args:
           T: hip

- Verify ``rocprof-sys-python`` is on ``PATH`` in each worker's environment.
- Check ``output_dir`` for ``.json`` or binary trace files after the run.

Kunlunxin first pass:

- Configure ``xprofiler`` inline:

  .. code-block:: yaml

     cluster:
       profiling:
         backend: xprofiler
         enabled: true
         worker_groups: [ActorGroup]
         steps: [3]

- Before starting Ray, check that ``xprofiler`` is on each node's ``PATH``.
  Use ``steps`` to select the training steps to investigate.
- After the run, check each worker's ``.json`` and ``.csv`` files in ``output_dir``.

Ascend first pass:

- Add both profiler presets to ``defaults``, set ``steps`` to the step you
  want to inspect, and enable ``actor.use_profiler`` and
  ``rollout.use_profiler``.
- Enable ``cluster.hardware_stats`` when you also want device load.


Tracing
------------------------------

Whereas GPU profiling zooms into one process, tracing gives the big picture: it
records the execution timeline of RLinf's own timed sections across the runner
and all Ray workers (environment, rollout, actor, etc.), and exports it in the
Chrome Trace format for interactive visualization. It has negligible overhead and
is the fastest way to see how stages overlap and where the critical path is.

How It Works
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. When tracing is enabled, the cluster launches the **tracer**, a scheduler
   manager (a single Ray actor on node rank 0), alongside the other managers
   (``WorkerManager``, ``NodeManager``, …) at startup.
2. Every worker and the driver reach it autonomously via ``Tracer.get_proxy()``,
   exactly like the other managers — there is no per-process client, buffer, or
   background thread.
3. Every timed section — the runner's ``ScopedTimer`` sections (e.g. ``step``,
   ``generate_rollouts``) and workers' ``Worker.timer`` sections (e.g.
   ``run_training``, ``interact``, ``predict``) — emits a trace event that is sent
   directly to the tracer manager, which appends it to a JSONL trace file.

Enabling Tracing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because the tracer is a cluster manager, it is configured under ``cluster.tracer``;
no separate server process needs to be started:

.. code-block:: yaml

   cluster:
     tracer:
       enable: true
       output_file: null    # defaults to <log_path>/<experiment_name>/trace/trace_events.jsonl

Or directly from the Hydra CLI:

.. code-block:: bash

    python3 examples/embodiment/train_embodied_agent.py \
        --config-name libero_spatial_ppo_openpi_pi05 \
        +cluster.tracer.enable=true

When ``output_file`` is not set, trace events are written to
``runner.logger.log_path/runner.logger.experiment_name/trace/trace_events.jsonl``
on node rank 0.

Adding Custom Spans
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Timed sections are traced automatically. In workers, ``@Worker.timer(...)`` and
``with self.worker_timer(...)`` emit trace events by default; pass
``trace=False`` to opt a timer out of tracing. For trace-only instrumentation,
``Tracer`` exposes ``trace_begin`` / ``trace_end``, the ``trace_span`` context
manager, and the ``trace_func`` decorator:

.. code-block:: python

   from rlinf.scheduler import Tracer

   with Tracer.trace_span("data_preprocess", cat="actor"):
       preprocess()

All tracing APIs are no-ops when tracing is disabled, so they are safe to leave
in code paths that also run without tracing.

Visualizing Traces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once your run completes or during execution, you can visualize the trace data:

1. Locate the output JSONL file (e.g., ``trace_events.jsonl``).
2. Use ``jq`` to convert the JSON Lines format into a single JSON array
   (Perfetto requires this):

   .. code-block:: bash

       jq -s . trace_events.jsonl > trace_events.json

3. Open a Chrome-based browser and navigate to
   `Perfetto UI <https://ui.perfetto.dev/>`_ or ``chrome://tracing``.
4. Click **Open trace file** and select your converted ``trace_events.json``
   file.

You will see an interactive Gantt chart visualizing execution layers, actor
wait times, and system bottlenecks, with each process labeled by its worker name
(e.g. ``ActorGroup:0``) or ``driver``.


Hardware Statistics
------------------------------

``cluster.hardware_stats`` samples each compute worker's device in a background
thread and reports windowed aggregates (mean, max, min) under the ``hw/`` metric
namespace once per logging step. Use it to check whether actor, rollout, or
critic workers keep the accelerators busy. Sampling is off by default and runs
in a background thread. The metrics themselves are defined in
:doc:`../reference/metrics`.

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Field
     - Default
     - Description
   * - ``enable``
     - ``false``
     - Master switch. Sampling starts only when this is ``true``.
   * - ``interval``
     - ``1.0``
     - Seconds between samples on each worker. Values below ``0.05`` are raised to ``0.05``.
   * - ``worker_groups``
     - ``"all"``
     - Worker labels to sample: ``"all"``, one label, or a list. Valid labels are ``actor``, ``rollout``, ``env``, ``reward``, ``critic``, ``actor_inference``, and ``critic_inference``; matching is case-insensitive.

Embodied runs sample the ``actor``, ``rollout``, ``env``, ``reward``, and
``critic`` groups.

SFT runs sample the ``actor`` group.

Reasoning and agent runs also expose ``actor_inference`` and
``critic_inference``.

In a collocated run the inference aliases reuse the ``actor`` and ``critic``
groups. A shared group is sampled once and the same window is published under
every selected label, so selecting only an alias still records its metrics
under that alias; selecting both labels publishes the same window twice. With
dedicated inference groups the aliases are separate groups and can be selected
directly.

Minimal configuration:

.. code-block:: yaml

   cluster:
     hardware_stats:
       enable: true

Or from the Hydra CLI:

.. code-block:: bash

   rlinf train libero_spatial_ppo_openpi \
       +cluster.hardware_stats.enable=true

Sample only the actor and critic groups at a faster cadence:

.. code-block:: yaml

   cluster:
     hardware_stats:
       enable: true
       interval: 0.5
       worker_groups: [actor, critic]

Reading utilization on Ascend NPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Utilization is read through DCMI (``libdcmi.so`` under ``$ASCEND_HOME_PATH/driver``
or ``/usr/local/Ascend/driver``), falling back to the ``npu-smi`` CLI when the
library is missing or returns an error. When neither is available — for example
in a container without the driver mount — utilization is omitted and only the
memory metrics are reported. A failed probe never raises.

Memory occupancy is read through ``torch_platform``. Only utilization needs a
vendor probe, so a non-Ascend run (or an Ascend run without DCMI or
``npu-smi``) still reports ``hw/<label>/mem/*``.

On Ascend the sampler also reports absolute card HBM as ``hbm_used_gib`` and
``hbm_total_gib``. It reports ``mem/*`` but omits the allocator-level
``mem_allocated_gib`` and ``mem_reserved_gib``.

Where to Read the Metrics
~~~~~~~~~~~~~~~~~~~~~~~~~

The console table and ``metrics.log`` print ``hw/`` values under the
``Hardware`` category once per logging step.

TensorBoard writes to ``<log_path>/tensorboard/``. With
``runner.per_worker_log: true``, the global log lands in ``tensorboard/all/``
and per-rank logs land in
``<log_path>/worker_logs/<worker_group_name>/rank_<i>/tensorboard/``. WandB
and SwanLab report the same ``hw/`` metrics.

.. warning::

   On Ascend, if ``hw/`` reports memory but no ``util``, neither DCMI nor
   ``npu-smi`` answered; check that the container mounts the Ascend driver or
   run on the host. CUDA and other backends without a vendor probe report only
   memory metrics, so a missing ``util`` is expected there. A missing
   ``samples`` key means the window collected nothing, which happens when the
   sampler thread was not started or every sample failed.

Process Metrics
---------------

Set ``runner.perf_monitor: true`` to record per-step CPU time, average CPU
cores, process RSS, and torch allocator memory. FSDP embodied actors, SFT
actors, Reasoning actors, PPO critics, HF rollout, and env workers report
these metrics. In collocated Reasoning runs, the shared actor and critic groups
are also published under the inference aliases. The env worker's CPU time
includes its simulator and rendering children; the actor and rollout workers
count only their own process. RSS is summed over the process tree in each
case. :doc:`../reference/metrics` lists the metric names and aggregation rules.

.. code-block:: yaml

   runner:
     perf_monitor: true

Complete observability configuration
------------------------------------

Enable process metrics, per-rank logs, hardware sampling, and tracing together
to collect a full performance picture in one run:

.. code-block:: yaml

   runner:
     perf_monitor: true
     per_worker_log: true
   cluster:
     hardware_stats:
       enable: true
       interval: 0.5
       worker_groups: [actor, rollout]
     tracer:
       enable: true
