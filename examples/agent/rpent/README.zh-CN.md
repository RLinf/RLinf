# RUA-R1 训练快速开始

[English](README.md) · [论文结果](../../../README.zh-CN.md#论文结果) · [四项评测](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#四项仿真评测)

用 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 在 5 个仿真器中训练 **65 步**，得到 Stage 1 checkpoint。之后可以评测模型，也可以[续训到第 200 步](#stage-2)。

只想试用模型，可以用[已发布的权重](https://huggingface.co/RLinf/RUA-R1)在 [LIBERO 上试跑两个回合](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#快速开始)，无需准备训练数据。

| 开始前 | 需要准备什么 |
| --- | --- |
| 训练 | 16 台训练机（128 张 H100），只有这些节点加入 Ray 集群 |
| 仿真 | 8 台仿真机（64 张 H100），提前[申请 SAM 3 权限并下载 Isaac Sim 资源](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#准备资源) |
| 共享存储 | 所有节点使用同一绝对路径。默认目录为 `$HOME/rua-r1`，自定义目录时请在每个终端设置 `RPENT_ROOT` |
| 仅 Stage 2 | 另备 [RoboTwin 的 2,000 条训练种子](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#stage-2) |

## 1. 准备训练环境

每台训练机都需要 Linux、Bash、Git、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和带 nvcc 的 CUDA 13。按 [RLinf 安装指南](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/start/installation.html) 安装系统依赖。以下命令只在共享目录执行一次。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/repos"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/install_rua_r1.sh
```

[安装脚本](install_rua_r1.sh) 会安装 SGLang 0.5.22 并下载基座模型。安装系统包需要 root 或免密 sudo。已装好系统包时，可在最后一条命令末尾加上 `--no-root`。

## 2. 准备训练数据

在仿真机上按 [RPent 指南](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#安装仿真器) 安装 5 个仿真器、SAM 3 并生成绘画参考图。回到训练终端，运行[数据脚本](prepare_rua_r1.sh)。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage1
```

检查 `$RPENT_ROOT/data` 下的 5 份训练数据。脚本按论文表 8 校验场景数。

| Stage 1 仿真器 | 任务数 | 场景数 |
| --- | ---: | ---: |
| LIBERO | 30 | 1,500 |
| RoboLab-120 | 120 | 2,400 |
| ManiSkill 3 | 22 | 1,100 |
| Meta-World | 45 | 2,250 |
| ArkPaint（`robopaint`） | 1 | 400 |
| **合计** | **218** | **7,650** |

## 3. 启动仿真服务和 Ray

[启动 Stage 1 仿真服务并检查容量](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#启动仿真服务)。

### 启动 Ray

在每台训练机另开终端，先启动头节点（0 号），再启动其余节点。每台机器输入相同的头节点 IP，编号从 0 到 15，不能重复。多网卡机器先按[多机指南](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/guides/multi_node.html) 设置 `RLINF_COMM_NET_DEVICES`。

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

## 4. 训练与评测

在 0 号节点运行 `ray status`，确认有 16 台训练机、128 张 GPU。数据脚本生成 7,650 个场景、仿真服务检查输出 5 行结果后，就可以启动 [Stage 1](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml)。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

RLinf 每 13 步保存一次 checkpoint。第 65 步完成后，保留整个 `$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/`，确认其中有 `actor/` 和 `data/data.pt`。

- **评测**　在独占的评测节点上[设置工作目录并选择本地权重](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#准备评测节点)。评测可直接用 `actor/hf_checkpoint/` 或 Hugging Face 权重。单独下载的权重不含续训所需的优化器状态。
- **中断后恢复 Stage 1**　保持配置和实验名不变，在训练命令末尾加上 `runner.resume_dir=auto`。RLinf 会读取最新的完整 checkpoint。如果找不到，训练会从基座模型开始。

## Stage 2

续训需要 **Stage 1 第 65 步的完整 checkpoint**（含优化器状态）和 **RoboTwin 的 2,000 条训练种子**。仅下载模型权重无法续训。

[Stage 2](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) 新增 RoboTwin 2.0 和 RoboDojo 两个仿真器，并补充 LIBERO-10（Long）和 RoboPaint S2 数据，共 332 项任务、13,890 个场景。

先按 [RPent 指南](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#stage-2) 安装新增仿真器并准备 RoboTwin 训练种子表。保留 Stage 1 的数据，在 0 号训练节点执行以下命令。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

### 从第 65 步续训

[切换到 Stage 2 仿真服务](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.zh-CN.md#启动仿真服务)，确认 7 个环境就绪。沿用原 Ray 集群，切回 0 号训练节点上启动 Ray 的终端，运行[续训脚本](run_stage2.sh)。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/run_stage2.sh start
```

从第 66 步开始再训练 135 步。模型和优化器从第 65 步恢复，训练数据按新任务组合重新加载。首次切换时提示找不到原数据加载器状态是正常现象。

- 第 70 步首次保存 Stage 2 checkpoint。在此之前中断，重新执行上面的命令。已有完整的 Stage 2 checkpoint 时，执行 `bash examples/agent/rpent/run_stage2.sh resume`。
- 第 200 步完成后，在[评测节点](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#准备评测节点)选择 `$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint`，运行[四项评测](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#四项仿真评测)。

## 仿真器数量消融实验

[1-Sim 和 2-Sim](config/ablations/) 都从基座模型训练 65 步。2-Sim 需另备 `data/robodojo/two_tasks_train.jsonl`，共 318 个场景，来自 `general_pickup` 和 `align_blocks`。

复现[表 4](../../../README.zh-CN.md#仿真器数量消融实验) 的 5-Sim 对照组时，将 Stage 1 命令中的实验名改为 `runner.experiment_name=rua-5sim`，再加上 `runner.max_steps=130`。评测 5-Sim 的第 65、104 和 130 步，以及 7-Sim 的第 200 步。只统计 Spatial、Object 和 Goal 三个套件，LIBERO 共 150 个回合，LIBERO-PRO 共 590 个回合。
