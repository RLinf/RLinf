# RUA-R1 Training Quick Start

[简体中文](README.zh-CN.md) · [Stage 2](#stage-2) · [Simulation evaluation](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start)

Train [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) across five simulators for 65 steps to produce the Stage 1 checkpoint.

## 1. Set Up Training

<details>
<summary>Cluster layout and installation requirements</summary>

- [Training and rollouts](config/train_qwen3.8_27b_rpent_async_base.yaml) use 16 nodes (128 H100s). [Simulator services](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/deploy/sim_services_stage1_5env_h100.example.yaml) use 8 more nodes (64 H100s). Only training nodes join Ray. A different node count requires changes to the training configuration and simulator deployment.
- Use CUDA 13 with `nvcc` for training. Installing system packages requires root or passwordless sudo. If the [RLinf system packages](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) are in place, append `--no-root` to the `install_rua_r1.sh` command.
- The shared directory defaults to `$HOME/rua-r1`. For a different path, set `RPENT_ROOT` in each shell.

</details>

Mount shared storage at the same path on all nodes. Run the [installer](install_rua_r1.sh) once on training node 0.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/repos"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/install_rua_r1.sh
```

## 2. Prepare the Five Training Splits

[Install the simulators and generate RoboPaint reference images](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#required-assets). Return to training node 0 to generate and verify 7,650 scenarios.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage1
```

## 3. Start the Simulators and Ray

[Start and check the five simulators](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools). Start Ray on training node 0, then on each remaining training node.

<details>
<summary><a name="start-ray"></a>Start Ray on each training node</summary>

Enter the IP of node 0 and a unique rank from 0 to 15 for this node. On hosts with multiple network interfaces, [set `RLINF_COMM_NET_DEVICES`](https://rlinf.readthedocs.io/en/latest/rst_source/guides/multi_node.html) first.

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

## 4. Train and Evaluate

Run `ray status` in the Ray shell on node 0. Once all training nodes are ready, launch [Stage 1](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml).

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

RLinf saves a checkpoint every 13 steps. Keep the full step 65 directory at `$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/`.

- To resume, append `runner.resume_dir=auto`. Training restarts from the base model if no complete checkpoint exists.
- To [evaluate step 65](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#set-up-the-node), mount the shared directory on the evaluation node and use the `tag=stage1_step65` line.

<details>
<summary><a name="stage-2"></a>Stage 2 · Continue from step 65 to step 200</summary>

[Stage 2](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) requires the Stage 1 data and the full step 65 checkpoint, including optimizer state. The published weights omit optimizer state.

[Install RoboTwin and RoboDojo](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2). Supply your own `train_seeds.json` with 2,000 RoboTwin training seeds. Prepare the data on training node 0.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

### Continue from Step 65

[Switch to the Stage 2 services](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#switch-to-stage-2). Once all seven simulators are ready, run this in the Ray shell on node 0.

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_stage2.sh start
```

If training stops before the first checkpoint finishes at step 70, rerun the command above. With a complete Stage 2 checkpoint, use `bash examples/agent/rpent/run_stage2.sh resume`.

</details>

<details>
<summary><a name="simulator-scaling"></a>Reproduce the comparisons in Table 4</summary>

[1-Sim and 2-Sim](config/ablations/) each train from the base model for 65 steps. For 2-Sim, supply `data/robodojo/two_tasks_train.jsonl` with 318 scenarios from `general_pickup` and `align_blocks`.

For 5-Sim, change the Stage 1 experiment name to `runner.experiment_name=rua-5sim` and add `runner.max_steps=130`. [Table 4](../../../README.md#simulator-scaling) covers only Spatial, Object and Goal (150 LIBERO and 590 LIBERO-PRO episodes).

</details>
