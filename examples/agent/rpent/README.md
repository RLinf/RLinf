# RUA-R1 Training Quick Start

[English](README.md) · [简体中文](README.zh-CN.md) · [Paper results](../../../README.md#paper-results) · [Evaluate on four benchmarks](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation)

Train [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for **65 updates** with the [five-simulator configuration](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml). You can then evaluate your checkpoint or [continue to step 200](#stage-2).

To try the released weights, skip training and [run two LIBERO episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start) with [Stage 1 · step 65](https://huggingface.co/RLinf/RUA-R1-Stage1) or [Stage 2 · step 200](https://huggingface.co/RLinf/RUA-R1).

Both stages use **128 H100s on 16 training nodes** and **64 H100s on 8 simulator nodes**. Only the training nodes join the Ray cluster. Mount the workspace at the same path on all nodes. Check [SAM 3 access and Isaac Sim assets](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#required-assets) before you start. Only Stage 2 requires a separate [RoboTwin training seed list](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2).

## 1. Set up training

Use Linux, Bash, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and CUDA 13 with nvcc. Install the [RLinf system packages](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) on every training node. Run the commands below once on shared storage.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT"/{repos,envs,models,assets,data,runs,installer}
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
```

Use [this RLinf installer](https://github.com/RLinf/RLinf/tree/db099b08b85ae928f0be6f2a811c2feed03f4888/requirements) for SGLang 0.5.22 and keep both paper branches for training. The installer needs root or passwordless sudo for system packages. Add `--no-root` if they are already installed.

```bash
cd "$RPENT_ROOT/repos/RLinf"
git archive db099b08b85ae928f0be6f2a811c2feed03f4888 requirements pyproject.toml \
  | tar -x -C "$RPENT_ROOT/installer"
cd "$RPENT_ROOT/installer"
unset MEGATRON_PATH
UV_TORCH_BACKEND=cu130 bash requirements/install.sh agentic \
  --engine sglang --sglang 0.5.22 --python 3.12 --no-install-rlinf \
  --venv "$RPENT_ROOT/envs/rl27"
source "$RPENT_ROOT/envs/rl27/bin/activate"
hf download Qwen/Qwen3.8-27B --local-dir "$RPENT_ROOT/models/Qwen3.8-27B"
```

## 2. Prepare the five training splits

Follow the [RPent setup](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#prepare-the-simulator-nodes) through both Stage 1 sections, then [generate the RoboPaint images](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#robopaint-training-images). In the training shell, run the [data script](prepare_rua_r1.sh) to generate the five splits.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage1
```

The script writes JSONL files and manifests to `$RPENT_ROOT/data` and checks the scenario counts in Table 8.

| Stage 1 simulator | Tasks | Scenarios |
| --- | ---: | ---: |
| LIBERO | 30 | 1,500 |
| RoboLab-120 | 120 | 2,400 |
| ManiSkill 3 | 22 | 1,100 |
| Meta-World | 45 | 2,250 |
| ArkPaint (`robopaint`) | 1 | 400 |
| **Total** | **218** | **7,650** |

## 3. Start the simulators and Ray

[Start the Stage 1 pools and routers](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools). Run this block in a separate shell on each training node. Start rank 0 first, then assign ranks 1–15 once each. With multiple network interfaces, set `RLINF_COMM_NET_DEVICES` [before starting Ray](https://rlinf.readthedocs.io/en/latest/rst_source/guides/multi_node.html).

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RLinf"
source "$RPENT_ROOT/envs/rl27/bin/activate"
read -rp "Ray head IP: " HEAD_IP
read -rp "This node's rank (0-15): " RLINF_NODE_RANK
export RLINF_NODE_RANK
export RPENT_ENV_HOST="$HEAD_IP"
if [ "$RLINF_NODE_RANK" = 0 ]; then
  ray start --head --node-ip-address="$HEAD_IP" --port=6379
else
  ray start --address="$HEAD_IP:6379"
fi
```

## 4. Train and evaluate

Check these three items on rank 0 before you launch Stage 1.

| Check | Expected result |
| --- | --- |
| Data script in step 2 | 5 training splits with 7,650 scenes in total |
| [Simulator health check](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-routers-and-check-capacity) | 5 lines, one per environment, with no errors |
| `ray status` | 16 training nodes and 128 GPUs |

```bash
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

RLinf saves a checkpoint every 13 steps. Keep the full `$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/` directory for Stage 2. Check that it contains `data/data.pt` and `actor/hf_checkpoint/`.

For [evaluation](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#choose-a-checkpoint), use `actor/hf_checkpoint/` or the released BF16 weights. These weights alone lack the optimizer state needed to resume training.

The [four-benchmark evaluation](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation) averages the success rates on LIBERO, LIBERO-PRO, RoboLab-120 and RoboTwin 2.0. For the nine-benchmark score, see [Table 2](../../../README.md#paper-results).

**Resume after interruption** · Repeat the same command with `runner.resume_dir=auto` to load the latest checkpoint with both `actor/` and `data/data.pt`. Without a complete checkpoint, training starts from the base model.

## Stage 2

Resume training from the **Stage 1 checkpoint at step 65** for 135 more updates (steps 66–200). Table 8 lists the minimum and maximum number of groups per update for each of the seven simulators.

[Stage 2](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) keeps all five splits and adds LIBERO-10 (Long), RoboPaint S2, RoboTwin 2.0 and RoboDojo for **332 tasks and 13,890 scenarios**. [Install the two additional simulators and supply the 2,000-entry RoboTwin training split](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2), then run this on the head.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

Switch both [pools and routers](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools) to `stage=2` and check all seven environments. Restore the model, optimizer and step from step 65 with fresh data loaders. Expect a warning about missing data loader state at this transition.

```bash
(
  set -e
  s1="$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65"
  test -s "$s1/data/data.pt"
  test -d "$s1/actor"
  handoff="$(mktemp -d "$RPENT_ROOT/runs/handoff.XXXXXX")/global_step_65"
  mkdir "$handoff"
  ln -s "$s1/actor" "$handoff/actor"

  bash examples/agent/rpent/run_train.sh \
    --config-name train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu \
    runner.experiment_name=rua-stage2 "runner.resume_dir=$handoff"
)
```

Updates start at step 66. If training stops before the first Stage 2 checkpoint finishes saving at step 70, rerun the block above. After that, replace `"runner.resume_dir=$handoff"` with `runner.resume_dir=auto` to resume.

At step 200, [evaluate](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation) `$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint`.

## Simulator scaling

[1-Sim and 2-Sim](config/ablations/) train from the base model for 65 steps. For 2-Sim, supply the separate 318-scene split of `general_pickup` and `align_blocks` at `data/robodojo/two_tasks_train.jsonl`. The Stage 2 layout range applies only to the seven-simulator run.

For the [5-Sim comparison](../../../README.md#simulator-scaling), change the Stage 1 experiment name to `runner.experiment_name=rua-5sim` and add `runner.max_steps=130`. Table 4 uses steps 65, 104 and 130 of 5-Sim and step 200 of 7-Sim (Stage 2). Score only the Spatial, Object and Goal suites (150 LIBERO and 590 LIBERO-PRO episodes).
