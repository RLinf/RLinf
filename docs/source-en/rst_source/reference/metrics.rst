Training Metrics
================

RLinf logs scalar metrics through :doc:`MetricLogger <../guides/logger>` under five core namespaces: ``train/``, ``rollout/``, ``env/``, ``eval/``, and ``time/``. This page defines each namespace once and lists what to watch when debugging a run.

Enabling hardware-stat sampling adds one more namespace, ``hw/``.

.. tip::

   For embodied tasks, track **``env/success_once``** (training) and **``eval/success_once``** (validation). Under sparse rewards, per-step ``env/reward`` is normalized by episode length and is less direct than episodic success rate.

``train/``
----------

Policy and value optimization statistics logged every actor update (on-policy PPO / GRPO).

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Metric
     - Meaning
     - What to watch
   * - ``train/actor/approx_kl``
     - Approximate KL divergence between old and updated policy.
     - Spikes above ``0.05``–``0.1`` indicate overly aggressive updates; lower learning rate or clip bounds.
   * - ``train/actor/clip_fraction``
     - Fraction of tokens or actions whose importance ratio was clipped.
     - Sustained values above ``0.3`` mean the policy is moving too fast per epoch.
   * - ``train/actor/dual_clip_fraction``
     - Fraction of entries hitting the dual-clip bound ``clip_ratio_c`` (both synchronous PPO/GRPO and Async PPO; ``0.0`` when disabled).
     - Persistent high fraction signals overly large policy shifts.
   * - ``train/actor/clipped_ratio``
     - Mean clipped probability ratio.
     - Should remain close to ``1.0``.
   * - ``train/actor/conditional_kl_mean``
     - Mean per-chunk conditional KL from rollout to current policy when ``algorithm.kl_clip_target`` is enabled.
     - Persistently far above ``kl_clip_target`` indicates aggressive updates; lower actor learning rate or tighten update epochs.
   * - ``train/actor/kl_clip_tightened_fraction``
     - Fraction of valid action chunks whose clip bounds were narrowed by ``algorithm.kl_clip_target``.
     - Near ``1.0`` means most chunks exceed the target KL; near ``0.0`` means the target is rarely active.
   * - ``train/actor/kl_clip_extra_fraction``
     - Fraction of valid action chunks clipped only because of the KL-narrowed bounds.
     - Typically stays bounded by ``clip_fraction`` and ``kl_clip_tightened_fraction``.
   * - ``train/actor/grad_norm``
     - Actor gradient norm before clipping.
     - Repeated spikes or ``NaN`` point to numerical instability or bad reward scaling.
   * - ``train/actor/kl_stop/first_kl``
     - Mean conditional KL on the probe batch after the first optimizer step of the round (when ``algorithm.kl_stop.enabled`` is ``true``).
     - Values already above ``algorithm.kl_stop.target_kl`` mean a single optimizer step exceeds the target; lower actor learning rate or raise ``target_kl``.
   * - ``train/actor/kl_stop/last_kl``
     - Mean conditional KL on the probe batch after the last optimizer step of the round.
     - Compare with ``first_kl`` to see how much the policy moved across the round.
   * - ``train/actor/kl_stop/probe_count``
     - Total number of valid stochastic action chunks scored across actor ranks.
     - ``0`` means no valid probe chunks were found, so KL early stopping did not run for that round.
   * - ``train/actor/kl_stop/steps_used``
     - Number of optimizer steps executed in the round before stopping or reaching the budget.
     - Consistently ``1`` indicates the target is hit on the first step; equal to the full budget means early stopping did not trigger.
   * - ``train/actor/kl_stop/stopped``
     - ``1`` if KL reached ``target_kl`` during the round, ``0`` otherwise.
     - Sustained ``0`` means ``target_kl`` is looser than normal update drift.
   * - ``train/actor/kl_stop/used_frac``
     - Fraction of scheduled optimizer steps executed in the round (``steps_used / step_budget``).
     - Drops below ``1.0`` when early stopping trims redundant updates.
   * - ``train/actor/lr``
     - Current actor learning rate.
     - Confirm warmup and decay schedule match the config.
   * - ``train/actor/policy_loss``
     - PPO / GRPO policy gradient objective.
     - Can oscillate; judge progress by reward and ``env/success_once`` rather than loss alone.
   * - ``train/critic/value_loss``
     - Huber value-function loss.
     - Should decrease steadily early in training; flat or exploding loss hurts advantage quality.
   * - ``train/critic/value_clip_ratio``
     - Fraction of value predictions clipped against previous estimates.
     - Very high values suggest ``value_clip`` is too tight or critic learning rate is too high.
   * - ``train/critic/explained_variance``
     - Fraction of return variance explained by the critic (closer to ``1.0`` is better).
     - Values near or below ``0`` mean the critic is not fitting returns yet.
   * - ``train/entropy_loss``
     - Policy entropy (when entropy computation is enabled).
     - Rapid drop toward ``0`` signals entropy collapse and premature convergence.
   * - ``train/loss``
     - Total combined loss (actor + critic + entropy regularization).
     - Watch for ``NaN`` / ``Inf``; interpret individual components above.

``rollout/``
------------

Batch-level reward and advantage statistics collected from rollout before optimization.

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Metric
     - Meaning
     - What to watch
   * - ``rollout/rewards``
     - Mean reward across rollout chunks or completions.
     - Should trend upward over steps; flat zero means the policy never reaches reward signal.
   * - ``rollout/advantages_mean``
     - Mean advantage in the batch.
     - Close to ``0.0`` when advantage normalization is enabled.
   * - ``rollout/advantages_max``
     - Maximum advantage in the batch.
     - Extreme outliers can destabilize updates if normalization is disabled.
   * - ``rollout/advantages_min``
     - Minimum advantage in the batch.
     - Check symmetry with ``advantages_max`` to verify reward distribution.
   * - ``rollout/loss_mask_fraction``
     - Fraction of active (unmasked) tokens or steps in the batch.
     - Near ``0`` indicates truncated or degenerate rollouts.

``env/``
--------

Task-level signals reported by training environment workers.

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Metric
     - Meaning
     - What to watch
   * - ``env/success_once``
     - **Primary embodied signal.** Unnormalized episodic success rate.
     - Should trend steadily upward; compare against ``eval/success_once`` to check generalization.
   * - ``env/episode_len``
     - Mean number of environment steps per episode.
     - Often decreases as the policy solves tasks faster.
   * - ``env/return``
     - Sum of rewards over an episode.
     - Near zero under sparse rewards until episodes succeed.
   * - ``env/reward``
     - Step-level reward averaged over episode length.
     - Diluted by episode length; use ``env/success_once`` for sparse-reward tasks.

``eval/``
---------

Periodic validation metrics logged whenever ``runner.val_check_interval`` triggers evaluation (or during standalone evaluation).

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Metric
     - Meaning
     - What to watch
   * - ``eval/success_once``
     - Episodic success rate on the evaluation environment or task split.
     - Primary model-selection metric; gap vs. ``env/success_once`` shows overfitting or exploration noise.
   * - ``eval/return``
     - Mean episodic return during evaluation.
     - Tracks dense-reward task progress cleanly without exploration noise.
   * - ``eval/episode_len``
     - Mean evaluation episode length.
     - Shorter length alongside higher success indicates cleaner execution.
   * - ``eval/num_trajectories``
     - Total trajectories aggregated across evaluation workers.
     - Confirm it matches expected ``eval`` worker and episode counts.

``time/``
---------

Wall-clock durations (in seconds) collected by runner and worker timers to diagnose system bottlenecks.

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Metric
     - Meaning
     - What to watch
   * - ``time/step``
     - Total wall-clock duration of one global training step.
     - End-to-end throughput indicator; compare sum of stages against ``time/step`` to verify pipeline overlap.
   * - ``time/sync_weights`` / ``time/update_rollout_weights``
     - Weight synchronization from actor to rollout workers.
     - High cost suggests suboptimal placement or overly frequent syncs.
   * - ``time/generate_rollouts``
     - Combined rollout generation and environment interaction phase.
     - Dominant share means env stepping or rollout inference is the bottleneck.
   * - ``time/cal_adv_and_returns``
     - Advantage and return computation duration.
     - Usually small; spikes indicate host-device sync overhead.
   * - ``time/actor_training``
     - Actor forward, backward, and optimizer update phase.
     - High share suggests increasing actor GPUs or tuning ``micro_batch_size``.
   * - ``time/eval``
     - Validation round duration when evaluation runs.
     - Adjust ``val_check_interval`` if evaluation dominates wall time.
   * - ``time/env/*``, ``time/rollout/*``, ``time/actor/*``, ``time/reward/*``
     - Per-component worker breakdown aggregated across ranks (and per rank when ``runner.per_worker_log: True``).
     - Pinpoint straggler ranks or imbalanced GPU placement.

``hw/``
-------

Accelerator load sampled by each worker in the background while ``cluster.hardware_stats.enable`` is on, aggregated over the sampling window and reported once per logging step. Metrics are grouped by the worker label that owns the device (such as ``actor``, ``rollout``, or ``critic``), so ``hw/actor/util/mean`` is the actor group's AI Core utilization. :doc:`../guides/profile` covers the configuration and the full list of labels.

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Metric
     - Meaning
     - What to watch
   * - ``hw/<label>/util/mean`` / ``/max`` / ``/min``
     - AI Core (NPU) utilization percentage over the sampling window.
     - A low mean with a high ``max`` means the device sits idle most of the step; check data loading or rollout batching.
   * - ``hw/<label>/mem/mean`` / ``/max`` / ``/min``
     - Device memory occupancy percentage, computed as ``(total - free) / total``.
     - Approaching 100% risks out-of-memory; compare with ``mem_reserved_gib`` to see allocator caching.
   * - ``hw/<label>/hbm_used_gib/mean`` / ``/max`` / ``/min`` and ``hbm_total_gib/mean`` / ``/max`` / ``/min``
     - Absolute HBM usage and capacity in GiB (Ascend, from DCMI or ``npu-smi``). Capacity is constant within a window, so its ``max`` and ``min`` equal ``mean``.
     - Compare ``hbm_used_gib/max`` against card capacity across steps; this is the card-level HBM view, separate from the per-process allocator metrics below.
   * - ``hw/<label>/mem_allocated_gib/mean`` / ``/max`` / ``/min`` and ``hw/<label>/mem_reserved_gib/mean`` / ``/max`` / ``/min``
     - Memory held by live tensors and reserved by the caching allocator, in GiB.
     - A large gap between reserved and allocated is allocator fragmentation, not live usage.
   * - ``hw/<label>/samples``
     - Number of raw samples collected on one rank; the group aggregate sums it across ranks.
     - Check it against ``interval`` and the step duration; the key is absent when no rank collected a sample.

Each ``mean/max/min`` triple is computed per rank and then reduced across ranks: ``max`` and ``min`` take the extreme, ``mean`` averages, and ``samples`` sums. When several ranks share a device, each rank contributes its own samples. A worker group exposed under several labels is drained once and published under each selected label.

With ``runner.per_worker_log: True`` each rank's own aggregate is logged too. Utilization needs a vendor probe (DCMI or ``npu-smi`` on Ascend); backends without one report only the memory metrics.

Process metrics (``runner.perf_monitor: True``)
-----------------------------------------------

When ``runner.perf_monitor`` is enabled, FSDP embodied actors, SFT actors, Reasoning actors, PPO critics, HF rollout, and env workers sample process resources on every step. Memory values are in GiB, CPU time in seconds, and ``cpu_cores`` is CPU time divided by wall-clock time.

The env worker's CPU time covers its whole process tree (including simulator and rendering children); actor and rollout count only their own process. RSS is the resident memory of the process tree in each case. Reasoning critics in PPO runs report the same metric shapes under ``train/critic/``.

In collocated Reasoning runs, the shared actor and critic groups are also published through the ``train/actor_inference/`` and ``train/critic_inference/`` aliases. SGLang/vLLM rollout workers do not report these metrics.

.. list-table::
   :header-rows: 1
   :widths: 34 36 30

   * - Metric
     - Meaning
     - What to watch
   * - ``train/actor/mem_allocated_gb`` / ``train/actor/mem_reserved_gb`` / ``train/actor/mem_peak_gb``
     - Actor allocator memory in GiB; ``train/actor/mem_peak_gb`` is the peak since the start of the step.
     - Large gaps between reserved and allocated indicate allocator caching; rising peak can precede OOM.
   * - ``train/actor/mem_cpu_rss_gb`` / ``train/actor/cpu_time_s`` / ``train/actor/cpu_cores``
     - Actor process RSS, CPU seconds consumed during training, and average CPU cores used.
     - Low ``cpu_cores`` with long step time points at device or synchronization stalls.
   * - ``rollout/memory/allocated_gb`` / ``reserved_gb`` / ``peak_gb`` / ``cpu_rss_gb``
     - Rollout worker allocator memory and process RSS in GiB.
     - Watch ``rollout/memory/peak_gb`` against the device capacity during long rollouts.
   * - ``rollout/cpu_time_s`` / ``cpu_cores``
     - Rollout process CPU seconds and average cores over the generate phase.
     - High CPU with low device utilization indicates host-side data preparation or inference overhead.
   * - ``env/cpu_time_s`` / ``cpu_cores`` / ``cpu_rss_gb``
     - Environment worker process-tree CPU seconds, average cores, and RSS in GiB.
     - Rising ``env/cpu_rss_gb`` across steps can reveal simulator or rendering leaks; high ``env/cpu_cores`` means env stepping is CPU-bound.

When several worker steps are buffered between logging points, each rank's scalar process metrics are averaged over those steps and ``*_peak_gb`` takes their maximum; the per-rank values are then reduced across ranks with the same rule. With ``runner.per_worker_log: True`` the same metrics are also logged per rank under ``worker_logs/``. Ascend hardware utilization remains in the ``hw/`` namespace; process metrics do not sample device HBM.

Off-Policy and SAC
------------------

Logged by ``EmbodiedSACFSDPPolicy`` and ``AsyncEmbodiedSACFSDPPolicy`` (including CrossQ and RLPD):

.. list-table::
   :header-rows: 1
   :widths: 30 36 34

   * - Metric
     - Meaning
     - What to watch
   * - ``train/sac/critic_loss``
     - Bellman regression loss over Q-networks.
     - Diverging critic loss indicates Q-value overestimation; check ``tau``, ``gamma``, or LayerNorm/BRN.
   * - ``train/sac/actor_loss``
     - Maximum-entropy policy loss.
     - Track alongside ``train/sac/critic_loss`` and ``env/success_once``.
   * - ``train/sac/alpha`` / ``train/sac/alpha_loss``
     - Learned entropy temperature and its optimization loss.
     - If ``alpha`` collapses to ``0`` or explodes, tune ``target_entropy`` or ``initial_alpha``.
   * - ``train/actor/entropy``
     - Policy action entropy.
     - Should settle near ``-target_entropy`` under automatic tuning.
   * - ``train/critic/lr`` / ``train/critic/grad_norm``
     - Critic optimizer learning rate and gradient norm.
     - Watch for gradient spikes during high-UTD updates.
   * - ``train/replay_channel_qsize``
     - Queued trajectories waiting on the async actor channel.
     - Growing queue means actor updates lag behind rollout collection.

Async PPO Staleness
-------------------

Logged by ``compute_decoupled_ppo_actor_loss`` during :doc:`Async PPO <algorithms/async_ppo>` runs:

.. list-table::
   :header-rows: 1
   :widths: 30 36 34

   * - Metric
     - Meaning
     - What to watch
   * - ``train/actor/proximal_approx_kl``
     - Approximate KL between current policy and proximal anchor.
     - Primary optimization-step size check (analogous to ``approx_kl``).
   * - ``train/actor/behav_approx_kl``
     - Approximate KL between proximal anchor and behavior policy that collected the batch.
     - Sustained high values mean rollout data is too stale; lower ``staleness_threshold``.
   * - ``train/actor/behav_clip_fraction``
     - Fraction of samples filtered by ``behave_weight_threshold``.
     - High drop rates mean stale samples are being discarded instead of trained on.
   * - ``train/actor/average_version`` / ``train/actor/current_version``
     - Mean behavior-policy version of the training batch vs. current actor version.
     - Gap ``current_version - average_version`` directly measures policy staleness in steps.

Reasoning and Agentic
---------------------

Logged by reasoning and agentic runners (``reasoning_runner.py``, ``agent_runner.py``, ``async_agent_runner.py``):

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - Metric
     - Meaning
     - What to watch
   * - ``actor/training/*`` / ``critic/training/*``
     - Per-minibatch actor and critic training metrics (losses, KL, clip fraction, grad norm).
     - Same stability checks as ``train/actor/*`` and ``train/critic/*`` above.
   * - ``rollout/equal_reward_group_ratio`` / ``rollout/zero_reward_group_ratio``
     - Fraction of prompt groups with identical or all-zero rewards.
     - High ratios mean GRPO gets little learning signal; check sampling temperature or prompt difficulty.
   * - ``rollout/data_staleness/mean`` / ``rollout/data_staleness/max``
     - Version lag of completed groups in asynchronous agentic rollouts.
     - Keep bounded to avoid off-policy drift in async agent training.
   * - ``rollout/buffer/size`` / ``rollout/inflight_groups``
     - Pending groups in the async rollout buffer and active in-flight prompt groups.
     - Diagnose rollout-to-actor backpressure or under-utilized rollout workers.
   * - ``time/rollout``, ``time/reward``, ``time/actor/training``, ``time/actor/inference``, ``time/critic/training``
     - Per-stage wall-clock times for LLM generation, reward scoring, reference/old logprob inference, and training.
     - Guide GPU split between rollout, inference, and training workers.

See :doc:`Logger <../guides/logger>` to configure logging backends (TensorBoard, Weights & Biases, SwanLab) and ``runner.logger``.
