# RUA-R1 Training Quick Start

[简体中文](README.zh-CN.md) · [Paper results](../../../README.md#paper-results) · [Four-benchmark evaluation](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation)

Train [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for **65 updates** in five simulators to get a Stage 1 checkpoint. Evaluate the model or [continue to step 200](#stage-2).

To try the [released weights](https://huggingface.co/RLinf/RUA-R1) without preparing training data, [run two LIBERO episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start).

| Before you start | Requirements |
| --- | --- |
| Training | 16 nodes with 128 H100s in total. Only these nodes join Ray. |
| Simulation | 8 nodes with 64 H100s in total. [Request SAM 3 access and download Isaac Sim assets](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#required-assets). |
| Shared storage | Mount the same absolute path on every node. If you change `$HOME/rua-r1`, set `RPENT_ROOT` in every shell. |
| Stage 2 only | A separate [RoboTwin training split with 2,000 seeds](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2). |

## 1. Set up training

Use Linux, Bash, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and CUDA 13 with nvcc. Install the [RLinf system packages](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) on each training node. Run this block once on shared storage.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/repos"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/install_rua_r1.sh
```

The [installer](install_rua_r1.sh) sets up SGLang 0.5.22 and downloads the base model. It needs root or passwordless sudo for system packages. Append `--no-root` to the last command if those packages are already installed.

## 2. Prepare the five training splits

On a simulator node, [set up the five simulators, SAM 3 and reference images](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#prepare-the-simulator-nodes). Run the [data script](prepare_rua_r1.sh) in the training shell from step 1.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage1
```

The script writes the five splits to `$RPENT_ROOT/data` and checks the scenario counts against Table 8.

| Stage 1 simulator | Tasks | Scenarios |
| --- | ---: | ---: |
| LIBERO | 30 | 1,500 |
| RoboLab-120 | 120 | 2,400 |
| ManiSkill 3 | 22 | 1,100 |
| Meta-World | 45 | 2,250 |
| ArkPaint (`robopaint`) | 1 | 400 |
| **Total** | **218** | **7,650** |

## 3. Start the simulators and Ray

[Start the Stage 1 pools and check router capacity](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools).

### Start Ray

Start Ray on training node 0, then on nodes 1–15. Use the same head IP and a unique rank (0–15) on each node. For hosts with multiple network interfaces, [set `RLINF_COMM_NET_DEVICES`](https://rlinf.readthedocs.io/en/latest/rst_source/guides/multi_node.html) first.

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

Once all five simulators are ready, run `ray status` in the shell where you started Ray on node 0. Check for 16 nodes and 128 GPUs, then start [Stage 1](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml).

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

RLinf saves a checkpoint every 13 updates. Keep the entire `$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/` directory, including `actor/` and `data/data.pt`.

- **Evaluate Stage 1** · In the [RPent evaluation guide](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#set-up-the-node), use the `tag=stage1_step65` line for your local checkpoint or set `repo=RUA-R1-Stage1` for the released weights.
- **Resume Stage 1** · Append `runner.resume_dir=auto` to the original command. RLinf loads the latest complete checkpoint or starts from the base model if none exists.

## Stage 2

You need the **full Stage 1 checkpoint at step 65**, including optimizer state, and **2,000 RoboTwin training seeds**. The released weights alone cannot resume training.

[Stage 2](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) adds two simulators, RoboTwin 2.0 and RoboDojo, and expands the existing splits with LIBERO-10 (Long) and RoboPaint S2. The seven simulators cover 332 tasks and 13,890 scenarios.

[Install the two new simulators and prepare the seed file](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2). Keep the Stage 1 data and run this in the shell where you started Ray on node 0.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

### Continue from step 65

[Switch to the Stage 2 simulator services](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools). Once all seven environments are ready, [start Stage 2](run_stage2.sh) on node 0 of the same Ray cluster.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_stage2.sh start
```

Stage 2 restores the model and optimizer at step 65 and runs for 135 more updates. Loading the new task mix may trigger a warning about missing data loader state.

- **Resume training** · RLinf saves the first Stage 2 checkpoint at step 70. If interrupted before it finishes, repeat `start`. Once a complete Stage 2 checkpoint exists, run `bash examples/agent/rpent/run_stage2.sh resume`.
- **Evaluate** · At step 200, follow the [RPent guide](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#set-up-the-node) to load `$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint` and [run the four benchmarks](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation).

## Simulator scaling

[1-Sim and 2-Sim](config/ablations/) each train from the base model for 65 steps. For 2-Sim, supply `data/robodojo/two_tasks_train.jsonl` with 318 scenes from `general_pickup` and `align_blocks`.

For the [Table 4 comparison](../../../README.md#simulator-scaling), change the Stage 1 experiment name to `runner.experiment_name=rua-5sim` and add `runner.max_steps=130`. Evaluate 5-Sim at steps 65, 104 and 130 and 7-Sim at step 200. Count only Spatial, Object and Goal (150 LIBERO and 590 LIBERO-PRO episodes).
