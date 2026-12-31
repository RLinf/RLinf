# RUA-R1 Training Quick Start

[简体中文](README.zh-CN.md) · [Stage 2](#stage-2) · [Simulation evaluation](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start)

Train [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for 65 steps across five simulators to produce the Stage 1 checkpoint.

- Use 16 training nodes (128 H100s) and 8 simulator nodes (64 H100s). Only training nodes join Ray.
- Mount shared storage at the same absolute path on every node. If you use a path other than `$HOME/rua-r1`, set `RPENT_ROOT` in every shell.

## 1. Set up training

Each training node needs Linux, Bash, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), CUDA 13 with nvcc and the [RLinf system packages](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html).

Run the [installer](install_rua_r1.sh) once on shared storage. It needs root or passwordless sudo for system packages. Add `--no-root` if they are already installed.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/repos"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/install_rua_r1.sh
```

## 2. Prepare the five training splits

On a simulator node, [get SAM 3 access and Isaac Sim assets](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#required-assets), then [install the five simulators and generate reference images](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#prepare-the-simulator-nodes). In the shell from step 1, generate and verify 7,650 training scenarios.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage1
```

## 3. Start the simulators and Ray

[Start the Stage 1 pools and check their capacity](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools). Start Ray on training node 0 first, then on the other 15 nodes.

<details>
<summary><a name="start-ray"></a>Start Ray on each training node</summary>

Use the IP of node 0 and a unique rank from 0 to 15. On hosts with multiple network interfaces, [set `RLINF_COMM_NET_DEVICES`](https://rlinf.readthedocs.io/en/latest/rst_source/guides/multi_node.html) first.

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

</details>

## 4. Train and evaluate

In the shell where you started Ray on node 0, run `ray status`. Check for 16 nodes and 128 GPUs, then start [Stage 1](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml).

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

RLinf saves a checkpoint every 13 steps. Keep the entire `$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/` directory for Stage 2.

To [evaluate your checkpoint](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#set-up-the-node), mount the shared directory on the evaluation node. Use the `tag=stage1_step65` line to set both `tag` and `model`.

Append `runner.resume_dir=auto` to resume Stage 1. If no complete checkpoint exists, training restarts from the base model.

<details>
<summary><a name="stage-2"></a>Stage 2 · Continue from step 65 to step 200</summary>

[Stage 2](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) requires the full step 65 checkpoint, including optimizer state. The released weights omit the optimizer state.

Keep the Stage 1 data. [Install RoboTwin and RoboDojo](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2) and supply `train_seeds.json` with 2,000 RoboTwin training seeds. The repositories do not include this file. Prepare the data on training node 0.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

### Continue from step 65

[Switch to the Stage 2 pools](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools). Once all seven simulators are ready, return to the shell where you started Ray on training node 0.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_stage2.sh start
```

If training stops before the first Stage 2 checkpoint is complete at step 70, rerun the command above. Once a complete Stage 2 checkpoint exists, run `bash examples/agent/rpent/run_stage2.sh resume`.

</details>

<details>
<summary><a name="simulator-scaling"></a>Reproduce the comparisons in Table 4</summary>

[1-Sim and 2-Sim](config/ablations/) each train from the base model for 65 steps. For 2-Sim, supply `data/robodojo/two_tasks_train.jsonl` with 318 scenarios from `general_pickup` and `align_blocks`.

For 5-Sim, change the Stage 1 experiment name to `runner.experiment_name=rua-5sim` and add `runner.max_steps=130`. [Table 4](../../../README.md#simulator-scaling) compares 5-Sim at steps 65, 104 and 130 with 7-Sim at step 200. Count only Spatial, Object and Goal (150 LIBERO and 590 LIBERO-PRO episodes).

</details>
