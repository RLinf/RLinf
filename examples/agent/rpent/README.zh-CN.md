# RUA-R1 训练快速开始

[English](README.md) · [简体中文](README.zh-CN.md) · [论文结果](../../../README.zh-CN.md#论文结果) · [四项评测](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation)

从 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 开始，用 [Stage 1 配置](config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) 在 LIBERO、RoboLab-120、ManiSkill 3、Meta-World 和 ArkPaint（代码中称 RoboPaint）上训练 **65 步**。保存的 checkpoint 可直接评测，也可以[继续训练到第 200 步](#stage-2)。

两个阶段都用 **16 台训练机（128 张 H100）** 和 **8 台仿真机（64 张 H100）**。只有训练机加入 Ray 集群。所有节点都要把共享目录挂载到相同路径。开始前先确认 [SAM 3 权限和 Isaac Sim 资源](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#required-assets)。Stage 2 另需自备 [RoboTwin 训练种子表](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2)。Stage 1 和评测不需要这份表。

## 1. 准备训练环境

使用 Linux、Bash、Git、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和带 nvcc 的 CUDA 13。按 [RLinf 安装指南](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/start/installation.html) 在每台训练机装好系统依赖，以下命令在共享目录执行一次。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT"/{repos,envs,models,assets,data,runs,installer}
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
```

从 [RLinf 固定版本](https://github.com/RLinf/RLinf/tree/db099b08b85ae928f0be6f2a811c2feed03f4888/requirements) 提取支持 SGLang 0.5.22 的安装脚本，训练代码仍用论文分支。安装系统包需要 root 或免密 sudo，已装好时可加 `--no-root`。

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

## 2. 准备 5 个环境的训练数据

按 [RPent 安装说明](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#prepare-the-simulator-nodes) 完成公共步骤和两个 Stage 1 小节，再[生成 RoboPaint 参考图](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#robopaint-training-images)。回到训练终端运行[数据脚本](prepare_rua_r1.sh)，它按表 8 设置任务和种子范围。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage1
```

脚本会在 `$RPENT_ROOT/data` 下生成 JSONL 文件和校验清单，并逐项检查场景数。

## 3. 启动仿真服务和 Ray

[启动 Stage 1 仿真服务和路由](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools)。在每台训练机另开终端执行以下命令。先启动头节点（编号 0），其余 15 台训练机分别使用编号 1–15，每个编号只用一次。多网卡机器先按 [RLinf 多机指南](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/guides/multi_node.html) 设置 `RLINF_COMM_NET_DEVICES`。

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

在 0 号节点确认以下三项后，再启动 Stage 1。

| 检查项 | 预期结果 |
| --- | --- |
| 第 2 步的数据脚本 | 5 份训练数据共 7,650 个场景 |
| [仿真服务检查](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-routers-and-check-capacity) | 输出 5 行，每个环境一行，无报错 |
| `ray status` | 16 台训练机、128 张 GPU |

```bash
bash examples/agent/rpent/run_train.sh \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu \
  runner.experiment_name=rua-stage1
```

RLinf 每 13 步保存一次 checkpoint。第 65 步保存完成后，`$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/` 下应有 `data/data.pt` 和 `actor/hf_checkpoint/`。用后者[评测四项基准](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation)。

**中断后恢复训练**时，保留原配置和实验名，在训练命令末尾加上 `runner.resume_dir=auto`。它会读取最近一个同时包含 `actor/` 和 `data/data.pt` 的完整 checkpoint。找不到时会从基座模型开始。

## Stage 2

从刚保存的第 65 步 checkpoint 续训。这里第 66–200 步统一采用表 8 最后一列的配额。[论文表 2](../../../README.zh-CN.md#论文结果) 中的 Stage 2 用的是另一次五环境训练在第 65 步保存的 checkpoint。

[第二阶段](config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) 保留第一阶段的 5 份数据，新增 LIBERO-10（Long）、RoboPaint S2、RoboTwin 2.0 和 RoboDojo，共 **13,890 个场景**。按 [RPent 说明](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#stage-2) 准备两个新增仿真器和 RoboTwin 的 2,000 条训练种子表，再在头节点运行以下命令。

```bash
cd "$RPENT_ROOT/repos/RLinf"
bash examples/agent/rpent/prepare_rua_r1.sh stage2
```

将 [RPent 环境池和路由](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md#start-the-pools) 都切换为 `stage=2`，确认 7 个环境就绪。下面的命令从第 65 步恢复模型、优化器和步数，重新加载训练数据。首次启动时提示缺少数据加载器状态是正常现象。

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

第 66 步开始更新，第 70 步首次保存 Stage 2 的 checkpoint。保存完成前如有中断，重新执行上面的命令块。此后续训时，用 `runner.resume_dir=auto` 替换 `"runner.resume_dir=$handoff"`。

训练到第 200 步后，按 [RPent 评测说明](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation) 评测 `$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint`。

## 仿真器数量消融实验

[1-Sim 和 2-Sim](config/ablations/) 都从基座模型训练 65 步。2-Sim 需另备 `data/robodojo/two_tasks_train.jsonl`，含 `general_pickup` 和 `align_blocks` 的 318 个场景。Stage 2 的布局范围只适用于七环境实验。

复现 [5-Sim 对照组](../../../README.zh-CN.md#仿真器数量消融实验)时，将 Stage 1 训练命令中的实验名改为 `runner.experiment_name=rua-5sim`，再加上 `runner.max_steps=130`。表 4 的 5-Sim 评测第 65、104 和 130 步，7-Sim 评测 Stage 2 第 200 步。只统计 Spatial、Object 和 Goal 三个套件的结果，LIBERO 共 150 条，LIBERO-PRO 共 590 条。
