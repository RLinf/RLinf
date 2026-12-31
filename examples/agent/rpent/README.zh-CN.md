# RUA-R1 训练快速开始

[English](README.md) · [Stage 2](#stage-2) · [仿真评测](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#快速开始)

从 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 出发，在 5 个仿真器中训练 65 步，得到 Stage 1 checkpoint。

- 训练用 16 个节点（128 张 H100），仿真另用 8 个节点（64 张 H100）。只有训练节点加入 Ray。
- 所有节点按相同的绝对路径挂载共享目录，默认为 `$HOME/rua-r1`。如需更改，在每个终端设置 `RPENT_ROOT`。

## 1. 准备训练环境

每台训练机都需要 Linux、Bash、Git、[uv](https://docs.astral.sh/uv/getting-started/installation/)、CUDA 13（含 nvcc）和 [RLinf 系统依赖](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/start/installation.html)。

在共享目录运行一次[安装脚本](install_rua_r1.sh)。安装系统包需要 root 或免密 sudo。若已装好系统包，可加 `--no-root`。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/repos"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/install_rua_r1.sh
```

## 2. 准备训练数据

在仿真机上[准备 SAM 3 和 Isaac Sim 资源](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#准备资源)，[安装仿真器并生成参考图](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#安装仿真器)。回到第 1 步的终端，生成并校验 7,650 个训练场景。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage1
```

## 3. 启动仿真服务和 Ray

[启动 Stage 1 仿真服务并检查容量](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#启动仿真服务)。先在 0 号训练节点启动 Ray，再在其余 15 个节点上启动。

<details>
<summary><a name="启动-ray"></a>启动 Ray（每台训练机执行一次）</summary>

所有节点都填 0 号节点的 IP，节点编号从 0 到 15，各不重复。多网卡机器先[设置 `RLINF_COMM_NET_DEVICES`](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/guides/multi_node.html)。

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

## 4. 训练与评测

在 0 号节点的 Ray 终端运行 `ray status`。确认有 16 个节点、128 张 GPU 后，启动 [Stage 1](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml)。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

每 13 步保存一次 checkpoint。续训需要完整的 `$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/` 目录。

[评测本地模型](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#准备评测节点)时，在评测节点挂载同一共享目录，按指南设置 `tag=stage1_step65` 和 `model`。

恢复 Stage 1 时，在原命令末尾加 `runner.resume_dir=auto`。找不到完整 checkpoint 时会从基座模型重新训练。

<details>
<summary><a name="stage-2"></a>Stage 2 · 从第 65 步续训到第 200 步</summary>

[Stage 2](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) 需要第 65 步的完整 checkpoint（含优化器状态）。仅下载模型权重无法续训。

保留 Stage 1 数据。[安装 RoboTwin 和 RoboDojo](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#stage-2)，另行准备 RoboTwin 的 `train_seeds.json`（2,000 条训练种子，仓库未提供）。在 0 号训练节点准备数据。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

### 从第 65 步续训

[切换到 Stage 2 仿真服务](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#启动仿真服务)。7 个仿真器全部就绪后，回到 0 号训练节点的 Ray 终端，运行以下命令。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_stage2.sh start
```

第 70 步首次保存 Stage 2 checkpoint。若在保存完成前中断，重新运行上面的命令。已有完整的 Stage 2 checkpoint 时，运行 `bash examples/agent/rpent/run_stage2.sh resume`。

</details>

<details>
<summary><a name="仿真器数量消融实验"></a>复现论文表 4 的对照实验</summary>

[1-Sim 和 2-Sim](config/ablations/) 均从基座模型训练 65 步。2-Sim 另需 `data/robodojo/two_tasks_train.jsonl`，包含 `general_pickup` 和 `align_blocks` 的 318 个场景。

5-Sim 沿用 Stage 1 命令，将实验名改为 `runner.experiment_name=rua-5sim` 并加上 `runner.max_steps=130`。[表 4](../../../README.zh-CN.md#仿真器数量消融实验) 比较 5-Sim 的第 65、104、130 步和 7-Sim 的第 200 步，只统计 Spatial、Object 和 Goal（LIBERO 150 个回合，LIBERO-PRO 590 个回合）。

</details>
