# RUA-R1 Training Quick Start

[简体中文](README.zh-CN.md) · [Paper results](../../../README.md#paper-results) · [Four-benchmark evaluation](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation)

Train [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for **65 updates** in five simulators to get a Stage 1 checkpoint. Evaluate the model or [continue to step 200](#stage-2).

To try the [released weights](https://huggingface.co/RLinf/RUA-R1), [run two LIBERO episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start). You can skip training and data preparation.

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

On a simulator node, [install the five simulators and SAM 3 and generate the reference images](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#prepare-the-simulator-nodes). Return to the training shell and run the [data script](prepare_rua_r1.sh).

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

Open a new shell on each training node. Start rank 0 first, then assign ranks 1–15 once each. Enter the same head IP on all nodes. On hosts with multiple network interfaces, set `RLINF_COMM_NET_DEVICES` [before starting Ray](https://rlinf.readthedocs.io/en/latest/rst_source/guides/multi_node.html).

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

On rank 0, check that `ray status` reports 16 nodes and 128 GPUs. Confirm that the data script produced 7,650 scenarios and the capacity check printed five lines. Start [Stage 1](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml).

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

RLinf saves a checkpoint every 13 updates. At step 65, keep the full `$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/` directory. Check for `actor/` and `data/data.pt`.

- **Evaluate** · [Set up the dedicated evaluation node and select your local checkpoint](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#set-up-the-node). You can evaluate `actor/hf_checkpoint/` or the Hugging Face weights. Downloaded weights alone lack the optimizer state needed to resume training.
- **Resume Stage 1** · Repeat the same command with `runner.resume_dir=auto` to load the latest complete checkpoint. Without one, training starts from the base model.

## Stage 2

You need the **full Stage 1 checkpoint at step 65**, including optimizer state, and **2,000 RoboTwin training seeds**. The released weights alone cannot resume training.

 [Stage 2](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) adds two simulators, RoboTwin 2.0 and RoboDojo, and expands the existing splits with LIBERO-10 (Long) and RoboPaint S2. The seven simulators cover 332 tasks and 13,890 scenarios.

[Install the two simulators and supply the RoboTwin training seeds](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2). Keep the Stage 1 splits and run this on rank 0.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

### Continue from step 65

[Switch the pools and routers to Stage 2](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools) and verify all seven environments. Keep Ray running. Return to the shell where you started Ray on rank 0 and launch [Stage 2](run_stage2.sh).

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_stage2.sh start
```

Stage 2 runs for 135 more updates, starting at step 66. It restores the model and optimizer and loads the new task mix. Expect a missing data loader state warning at this transition.

- The first Stage 2 checkpoint saves at step 70. If training stops before it finishes, repeat `start`. Once you have a complete Stage 2 checkpoint, run `bash examples/agent/rpent/run_stage2.sh resume`.
- At step 200, [set up the evaluation node](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#set-up-the-node), select `$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint` and [run four benchmarks](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation).

## Simulator scaling

[1-Sim and 2-Sim](config/ablations/) each train from the base model for 65 steps. For 2-Sim, supply `data/robodojo/two_tasks_train.jsonl` with 318 scenes from `general_pickup` and `align_blocks`.

For the [Table 4 comparison](../../../README.md#simulator-scaling), change the Stage 1 experiment name to `runner.experiment_name=rua-5sim` and add `runner.max_steps=130`. Evaluate 5-Sim at steps 65, 104 and 130 and 7-Sim at step 200. Count only Spatial, Object and Goal (150 LIBERO and 590 LIBERO-PRO episodes).
