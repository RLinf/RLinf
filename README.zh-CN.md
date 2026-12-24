<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/logo_white.svg" alt="RLinf-logo" width="600"/>
</div>

<div align="center">
<a href="https://rua-r1.github.io"><img src="https://img.shields.io/badge/项目主页-rua--r1.github.io-00ADEF" alt="RUA-R1 项目主页"></a>
<a href="https://huggingface.co/RLinf/RUA-R1"><img src="https://img.shields.io/badge/模型权重-RLinf%2FRUA--R1-yellow?logo=huggingface&logoColor=white" alt="RUA-R1 模型权重"></a>
<a href="https://github.com/RLinf/RLinf"><img src="https://img.shields.io/badge/RLinf-主仓库-181717?logo=github" alt="RLinf 主仓库"></a>
<a href="https://github.com/RLinf/RPent/tree/reproduce/rua-r1"><img src="https://img.shields.io/badge/RPent-reproduce%2Frua--r1-24292F?logo=github" alt="RPent reproduce/rua-r1"></a>
<a href="https://rlinf.readthedocs.io/zh-cn/latest/"><img src="https://img.shields.io/badge/RLinf%20中文文档-red?logo=readthedocs" alt="RLinf 中文文档"></a>
<a href="https://rpent.readthedocs.io/zh-cn/latest/"><img src="https://img.shields.io/badge/RPent%20中文文档-00ADEF?logo=readthedocs&logoColor=white" alt="RPent 中文文档"></a>
<a href="https://rlinf.org/zh/"><img src="https://img.shields.io/badge/RLinf%20官网-00ADEF" alt="RLinf 官网"></a>
<br>
<a href="https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true"><img src="https://img.shields.io/badge/微信交流群-green?logo=wechat" alt="微信交流群"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true"><img src="https://badgen.net/badge/icon/Slack%20%E9%A2%91%E9%81%93?icon=slack&amp;label&amp;color=4A154B&amp;labelColor=4A154B" alt="Slack 频道"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true"><img src="https://img.shields.io/badge/Discord%20社区-5865F2?logo=discord&logoColor=white" alt="Discord 社区"></a>
</div>

<div align="center">

[![English](https://img.shields.io/badge/lang-English-blue.svg)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-red.svg)](README.zh-CN.md)

</div>

<h1 align="center">
  <sub>RUA-R1（RL 训练引擎）：面向异构仿真器扩展的具身智能体强化学习</sub>
</h1>

本分支为 **[RLinf](https://github.com/RLinf/RLinf)** 的 `reproduce/rua-r1` 复现分支，提供 **RUA-R1** 所需的强化学习训练引擎、**DAGPO** 算法与分布式 **RUA-Infra** 基础设施。它与配套分支 **[`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)** 协同工作，后者提供 **RUA-Harness** 交互接口、分布式仿真环境池、9 环境统一评测套件及真机零样本部署。

> **主线合入说明**：本分支作为 RUA-R1 技术报告的独立复现快照维护。动态批 off-policy 修正、投机解码 rollout 解耦、共卡异步调度以及 RPent 黑盒智能体训练等通用能力正陆续拆包合入 **[`RLinf:main`](https://github.com/RLinf/RLinf)** 与 **[`RPent:main`](https://github.com/RLinf/RPent)**。

## 项目概览

通用机器人操作需要同时具备开放世界语义推理、三维几何定位与跨构型闭环物理控制能力。基于轨迹示范的监督微调（SFT）面临具身推理链稀缺且容易过拟合示范分布的问题；而在单一仿真器中直接开展纯强化学习，又常受限于冷启动奖励稀疏、多轮推理冗长以及对固定场景先验的观测过拟合。

**RUA-R1** 在**零轨迹示范（无 SFT）**的前提下，直接对通用视觉语言模型（`Qwen3.8-27B`）开展跨 **7 个异构仿真器**（覆盖 5 种物理/渲染引擎与 10 种机器人构型）的在线异步强化学习。通过跨物理引擎和跨构型的环境扩展，RUA-R1 显著消除了单仿真器 OOD 过拟合（将标准 LIBERO 到零样本 LIBERO-PRO 的泛化落差压缩至 1 个百分点以内），大幅压缩了单轮推理长度，并零样本迁移至完全未见过的 `RoboUniverse` 仿真器以及多套单臂、双臂物理机器人平台。

## 三大协同核心设计

RUA-R1 的系统架构清晰切分在 **RPent** 与 **RLinf** 两个仓库中：

| 核心支柱 | 所在仓库 | 设计要点 |
| :--- | :--- | :--- |
| **RUA-Harness** | [`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | 统一安装基座坐标系与指垫抓取 TCP、极简三维几何感知（基于冻结 SAM 3 的 `segment` 与 RGB-D `back_project`）、接触不阻塞的动作分块执行（`execute_actions`）以及保留初始视角的动态上下文压缩。 |
| **DAGPO** | **`RLinf:reproduce/rua-r1`** | *Decoupled Asynchronous Group Policy Optimization*：在主动信息获取与分块物理控制的双决策空间上联合优化，结合无惩罚任务奖励过滤、面向压缩前缀链的三策略 off-policy 修正，以及两阶段异构前沿课程（5 个单臂/绘画仿真器 → 7 个单双臂仿真器与前沿难度采样）。 |
| **RUA-Infra** | **`RLinf:reproduce/rua-r1`** + [`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | 混合 GPU 部署（Actor 训练与 Rollout 推理共卡、仿真环境池按运行时隔离并独立部署）、Episode 粒度提前释放槽位、快池就绪缓冲限速，以及面向 20 倍回合耗时偏斜的动态多环境批均衡。 |

## 快速开始

按以下四步即可启动 RUA-R1 训练，完整的数据集准备命令与配置矩阵见 [`examples/agent/rpent/README.md`](examples/agent/rpent/README.md)。

1. **拉取配套的两个分支**：
   ```bash
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git
   ```
2. **生成任务列表**：使用 `examples/agent/rpent/prepare_tasks.py` 为目标仿真环境生成训练任务 JSONL。
3. **启动仿真环境池与 SAM 3 服务**：在配套的 `RPent:reproduce/rua-r1` 仓库中通过 `robots/rl/deploy/` 拉起环境服务。
4. **单机快速验证与两阶段 27B 训练**：
   ```bash
   # 单机 Qwen3.5-4B 快速验证
   python examples/agent/rpent/train.py \
     --config-name train_qwen3.5_4b_rpent_async_grpo \
     runner.max_steps=2

   # Stage 1（5 环境，Steps 1-65，128 卡）-> Stage 2（7 环境，Steps 66-200，128 卡）
   python examples/agent/rpent/train.py \
     --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu
   python examples/agent/rpent/train.py \
     --config-name train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu \
     runner.resume_dir=/path/to/handoff_from_stage1/global_step_65
   ```

### 目录结构（RUA-R1 相关）

| 路径 | 职责 |
| :--- | :--- |
| [`examples/agent/rpent/`](examples/agent/rpent/README.md) | 训练指南、Hydra 启动入口（`train.py`）、任务生成脚本（`prepare_tasks.py`）与 Stage 1 / Stage 2 / 消融配置（`config/`）。 |
| `rlinf/agents/rpent/` | 多轮具身 Agent 循环、前缀链上下文压缩组装与多仿真器任务混合加载。 |
| `rlinf/workers/` 与 `rlinf/algorithms/` | 共卡异步 rollout 与 actor 编排、DAGPO 三策略 off-policy 修正、多环境配额缓冲与前沿难度采样。 |
| `tests/unit_tests/rpent_rl/` | 覆盖损失/填充不变性、压缩前缀链、调度器缓冲与配置规范的单元测试。 |

## 基于 RLinf 与 RPent 构建

RUA-R1 是 **RLinf 与 RPent 开源具身强化学习生态**的一部分。如果你正在开展新的具身 RL 或物理智能体项目，推荐直接从两个主仓库的 `main` 分支起步：

### [RLinf](https://github.com/RLinf/RLinf) — 面向具身智能与智能体的强化学习基础设施

**[RLinf](https://github.com/RLinf/RLinf)** 是一个灵活且可扩展的开源强化学习训练框架，覆盖 VLA、VLM、世界模型以及多轮在线/异步智能体 RL。框架原生支持 Megatron-LM、FSDP、SGLang 与 vLLM，通过宏观到微观流变换统一支持共卡、分离及混合 GPU 调度部署。

- **主仓库（`main`）**：[github.com/RLinf/RLinf](https://github.com/RLinf/RLinf)
- **官方文档**：[中文文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [English Docs](https://rlinf.readthedocs.io/en/latest/)
- **模型与官网**：[HuggingFace (`RLinf`)](https://huggingface.co/RLinf) · [rlinf.org](https://rlinf.org/zh/)
- **论文**：[RLinf: Flexible and Efficient Large-Scale Reinforcement Learning via Macro-to-Micro Flow Transformation](https://arxiv.org/abs/2509.15965)

### [RPent](https://github.com/RLinf/RPent) — 面向物理世界的智能体基础设施

**[RPent (Recursive Physical Agent)](https://github.com/RLinf/RPent)** 是一个服务化、标准化、可组合的具身智能体框架，覆盖感知、推理、记忆、动作执行与数据飞轮。除 RUA-R1 外，RPent 还支持 Code as Policy、Harness VLA、Lento 1.0、多基准交互式排行榜，以及面向 10+ 仿真器与多款物理机器人的零样本部署能力。

- **主仓库（`main`）**：[github.com/RLinf/RPent](https://github.com/RLinf/RPent) · **RUA-R1 配套分支**：[`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)
- **文档与排行榜**：[中文文档](https://rpent.readthedocs.io/zh-cn/latest/) · [English Docs](https://rpent.readthedocs.io/en/latest/) · [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)
- **相关论文**：[Harness VLA](https://arxiv.org/abs/2607.08448) · [Lento 1.0](https://arxiv.org/abs/2612.18627)

## 引用

如果你的研究或工程使用了 **RLinf**、**RPent** 或 **RUA-R1**，欢迎引用以下论文：

```bibtex
@article{yu2025rlinf,
  title={RLinf: Flexible and Efficient Large-scale Reinforcement Learning via Macro-to-Micro Flow Transformation},
  author={Yu, Chao and Wang, Yuanqing and Guo, Zhen and Lin, Hao and Xu, Si and Zang, Hongzhi and Zhang, Quanlu and Wu, Yongji and Zhu, Chunyang and Hu, Junhao and others},
  journal={arXiv preprint arXiv:2509.15965},
  year={2025}
}

@article{zhang2026harnessvla,
  title={Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents},
  author={Zhang, Yixian and Zhang, Huanming and Gao, Feng and Li, Xiao and Liu, Zhihao and Nie, Yi and others},
  journal={arXiv preprint arXiv:2607.08448},
  year={2026}
}
```

## 社区与联系

欢迎加入开源社区交流（[微信交流群](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack 频道](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord 社区](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)），或在 [RLinf](https://github.com/RLinf/RLinf) / [RPent](https://github.com/RLinf/RPent) 仓库提交 Issue 与 PR。
