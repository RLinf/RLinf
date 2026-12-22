Training Robot-Use Agents with RLinf on AMD Instinct MI325X
===========================================================

Last updated: 12/22/2026.

*A Single-Node Reinforcement Learning Recipe for Fast-RUA: From 4B to 27B*

One server with eight AMD Instinct MI325X GPUs can run robot simulation, multimodal rollouts, policy updates and independent evaluation together. Starting from `Fast-RUA-4B-SFT <https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT>`__, we used `RLinf <https://github.com/RLinf/RLinf>`__ to train a planner on multi-turn interactions in LIBERO. The only reward was whether the robot completed the task. After reinforcement learning, the planner succeeded more often on its first attempt in new initial states across all four task suites.

We allocated **four GPUs to training, two to rollout and one to visual segmentation**, leaving the eighth for evaluation. For a separate 27B replay, we switched to a **6+1+1** layout. With enough memory per GPU and a schedule that distributes long trajectories across workers, we ran forward and backward passes on sequences of more than 35,000 tokens without truncating the interaction history.

1. How a robot-use agent learns from outcomes
---------------------------------------------

“Open the middle drawer” involves several decisions. The robot must identify the right handle, choose an approach angle, close the gripper and check whether the drawer moves with the arm. If the gripper misses, the next image can tell the planner whether to reposition or keep pulling.

.. raw:: html

   <div style="text-align: center;">
     <video controls loop muted playsinline preload="metadata" width="100%"
            poster="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-rl-demo.en.jpg">
       <source src="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-rl-demo.en.mp4" type="video/mp4">
       Your browser does not support the video tag.
     </video>
   </div>

*Fast-RUA-4B-RL completed the task in nine turns. These LIBERO-Goal keyframes follow tool calls, not elapsed time.*

Many vision-language-action (VLA) models predict a sequence of arm movements from images and instructions. `Fast-RUA <https://github.com/roboterax/Fast-RUA>`__ gives the planner a different interface. The vision-language model writes Python to locate the handle, move the arm and close the gripper. The harness executes those calls and returns new camera images and tool results.

This robot-use agent (RUA) design makes it possible to train the planner with agentic reinforcement learning while keeping the low-level controller fixed. Each tool call connects a model decision to an observation. A sequence of these interactions forms a trajectory.

Supervised fine-tuning (SFT) teaches the planner how to use the tools. Reinforcement learning asks **which sequence of decisions is more likely to succeed from the same starting state?** We held the tools and observation format fixed. LIBERO judged the outcome, so we needed no separate reward for taking another look, retrying a grasp or choosing a particular action order.

2. Running rollout, training and evaluation on one node
-------------------------------------------------------

Rollout workers keep several multimodal sessions active at once. Training workers process the entire history of each attempt. With up to 30 planner replies and a context limit of 65,536 tokens, a few long trajectories can determine whether a batch fits.

We chose `AMD Instinct MI325X <https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html>`__ for its **256 GB of HBM3E per GPU**. FSDP2 shards model state across workers, but intermediate tensors for a single trajectory can still reside on one device. The memory available on that device determines how much interaction history the worker can process.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-architecture.en.png
   :alt: Four training GPUs, two rollout GPUs, one segmentation GPU and one evaluation GPU
   :align: center
   :width: 100%

   *Figure 1. The 4+2+1 training layout leaves the eighth GPU free to evaluate checkpoints independently.*

In small-batch profiling, two SGLang replicas produced trajectory groups at roughly the rate four training GPUs consumed them. A dedicated GPU kept SAM3 segmentation requests from competing with rollout. The eighth GPU evaluated each saved checkpoint while training continued.

How RLinf turns interactions into policy updates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Multimodal Session Server.** Each trajectory has its own session. The harness receives executable code, while the session retains the sampled token IDs and their log probabilities. Each turn appends only new observations. This token-in-token-out interface keeps training targets aligned with rollout probabilities even when parsing a tool call changes its textual representation.

**Asynchronous rollout.** Some attempts succeed immediately. Others require more observations and retries. SGLang continues sampling while the actor trains, and a queue absorbs variation in episode length. The recipe accepts a group only if its oldest policy version is at most two updates behind the actor.

**Distributed training and weight synchronization.** Four GPUs shard model state with FSDP2 and update the policy together. RLinf synchronizes the new weights to both rollout replicas. To handle varying image shapes on ROCm, we also expressed the visual patch projection as an equivalent matrix multiplication, described in `RLinf #2126 <https://github.com/RLinf/RLinf/pull/2126>`__.

3. From supervised fine-tuning to reinforcement learning at 4B
--------------------------------------------------------------

We trained the Qwen3.5-4B-based planner with Group Relative Policy Optimization (GRPO). Each update used 32 initial states and eight independent attempts per state, for 256 trajectories. Success earned 1 and failure earned 0. GRPO compared attempts within each group. We used BF16 computation, a learning rate of 1 × 10⁻⁶ and a policy clipping threshold of 0.2.

For each task we split 50 initial states into 35 for training, five for checkpoint selection and ten for final evaluation. Both models had one attempt from each identical evaluation state. This measures generalization to new layouts of familiar tasks.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-results.en.png
   :alt: Training rewards, checkpoint selection and first-attempt success by LIBERO suite
   :align: center
   :width: 100%

   *Figure 2. Left: batch success and the trailing five-update mean. Center: validation success for the SFT baseline and checkpoints saved every five updates. Right: first-attempt success on 100 held-out states per suite. Long denotes LIBERO-10.*

**Selecting a checkpoint.** Mean training success rose from 16.5% over the first five updates to 36.3% over the last five. Validation success rose from 39.5% for SFT to 52.5% at update 20, then fell to 48.0% at update 25. We selected the checkpoint at update 20, after 5,120 training trajectories.

Across 400 paired initial states from 40 LIBERO tasks, SFT succeeded on 37.8% (151/400) and RL on 49.8% (199/400). The paired difference was 12.0 percentage points (95% confidence interval: +6.6 to +17.4). Both models used the same tools, sampling parameters and 30-turn limit.¹

.. list-table:: First-attempt success on 100 held-out states per suite
   :header-rows: 1

   * - Suite
     - SFT
     - RL
   * - Spatial
     - 19%
     - 32%
   * - Object
     - 73%
     - 79%
   * - Goal
     - 36%
     - 52%
   * - LIBERO-10
     - 23%
     - 36%

The largest gain came on LIBERO-Goal, where different goals share an object layout. Success rose from 36% to 52%. Spatial and LIBERO-10 each gained 13 percentage points. On Object, the SFT model already succeeded on 73% of attempts and the RL model reached 79%.

In the drawer example, the SFT planner stopped after 11 turns without opening the middle drawer. From the same initial state, the RL planner closed the gripper around the handle, pulled repeatedly and succeeded on turn nine.

.. raw:: html

   <div style="text-align: center;">
     <video controls loop muted playsinline preload="metadata" width="100%"
            poster="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-sft-vs-rl.en.jpg">
       <source src="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-sft-vs-rl.en.mp4" type="video/mp4">
       Your browser does not support the video tag.
     </video>
   </div>

*SFT on the left, RL on the right. LIBERO-Goal task 0, initial state 41. Keyframes are paired by sequence, not by wall-clock time.*

*¹ The evaluated checkpoint came from a training run that released groups in a fixed order. A separate* `native scheduling run <https://github.com/RLinf/RLinf/commit/806a80a57902ef9cd1a00e63d84a02912c6a96b3>`__ *completed three updates and sampled with each new weight version. The Hub draft uses a public harness entry point that has not yet reproduced the evaluation.*

4. Scaling to 27B: scheduling long trajectories around memory peaks
-------------------------------------------------------------------

With nearly seven times as many parameters, could the same server retain the robot's complete visual history?

We allocated six GPUs to FSDP2, one to SGLang and one to SAM3. To compare schedules we replayed the same multimodal batch on the six training GPUs.

**Equal trajectory counts hid uneven memory demand.** The batch contained six groups of four trajectories. Assigning one group per rank placed all four trajectories longer than 31,000 tokens on GPU 5 (rank 3). The first backward pass left gradients resident. GPU 5 ran out of memory computing entropy for the next trajectory (34,061 tokens).

**Schedule long trajectories first.** We computed GRPO advantages in the original groups, preserved the training weights and sorted trajectories by token count. Four different GPUs processed the four longest trajectories in the first round, before gradients accumulated. We reversed the rank order on alternate rounds, leaving shorter trajectories for later rounds.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-27b-balance.en.png
   :alt: Four long trajectories on GPU 5 before scheduling and one each on GPUs 2 to 5 afterward
   :align: center
   :width: 100%

   *Figure 3. Each row represents a GPU and each column a microbatch round. The last two rounds on the left were scheduled but never ran. The right shows the completed replay.*

**Reordering alone resolved the out-of-memory failure for this batch.** With entropy and gradient accumulation enabled, all 24 trajectories completed forward and backward passes, totaling 471,749 tokens.

**Compute entropy only when requested.** `RLinf PR #2149 <https://github.com/RLinf/RLinf/pull/2149>`__ proposes a separate change to MA-FSDP. When neither regularization nor logging requires entropy, the actor skips entropy computation and padding, avoiding intermediate tensors that grow with sequence length and vocabulary size. The 27B replay above kept entropy enabled.

Per-device memory made room for the longest interaction. Scheduling kept that interaction away from the memory peak caused by accumulated gradients. The 4B run included rollout, policy updates and evaluation. The 27B replay covered forward and backward passes on a fixed batch, without an optimizer step or rollout from updated weights.

5. What comes next for robot-use agents
---------------------------------------

This recipe covers Stage 2 of Fast-RUA training: learning from outcomes in simulation after SFT. The drawer example suggests two directions for future work.

**Stage 1: how do teacher demonstrations shape later learning?** We started from the official SFT checkpoint. A teacher could demonstrate both a clean grasp and how to recover after missing the handle. Would distilling both behaviors help a smaller planner learn to recover faster during reinforcement learning?

**When is another look worth the time?** A new image may reveal that the gripper is slipping, or confirm what the planner already knows. Accounting for perception and inference time in training and evaluation could help a robot complete more tasks on its first attempt within a fixed time budget.

6. Fast-RUA-4B training recipe
------------------------------------

The `RLinf-Hub recipe draft <https://github.com/RLinf/RLinf-Hub/pull/26>`__ has passed offline tests. Its public launcher still needs an end-to-end run.

References
----------

1. `Fast-RUA: Post-Training a Real-Time Robot-Use Agent <https://arxiv.org/abs/2612.06021>`__. arXiv:2612.06021, 2026. `Code <https://github.com/roboterax/Fast-RUA>`__
2. RLinf. `4B training revision <https://github.com/RLinf/RLinf/tree/806a80a57902ef9cd1a00e63d84a02912c6a96b3>`__ and `27B replay revision <https://github.com/RLinf/RLinf/tree/30dfd04063344ffae36e1fca9fe69ae3400df878>`__.
3. RLinf. Multimodal Session Server and input alignment. PRs `#2094 <https://github.com/RLinf/RLinf/pull/2094>`__, `#2106 <https://github.com/RLinf/RLinf/pull/2106>`__, `#1891 <https://github.com/RLinf/RLinf/pull/1891>`__.
4. RLinf. Qwen-VL patch projection on ROCm. PR `#2126 <https://github.com/RLinf/RLinf/pull/2126>`__.
5. RLinf. Ragged batches and advantage computation. PR `#2125 <https://github.com/RLinf/RLinf/pull/2125>`__.
6. RLinf. Longest-first scheduling for MA-FSDP. PR `#2148 <https://github.com/RLinf/RLinf/pull/2148>`__.
7. RLinf. On-demand entropy for MA-FSDP. PR `#2149 <https://github.com/RLinf/RLinf/pull/2149>`__.
