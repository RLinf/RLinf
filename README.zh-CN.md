<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/logo_white.svg" alt="RLinf" width="260"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [项目主页](https://rua-r1.github.io) · [快速开始](#快速开始) · [权重与结果](#论文结果) · [引用论文](https://rua-r1.github.io/#citation)

我们以 Qwen3.8-27B 为基座，通过在线强化学习训练出 **RUA-R1**。训练覆盖 7 个仿真器的 13,890 个场景，全程无需机器人示范或监督微调。RUA-Infra 负责跨仿真器调度。

![RUA-R1 架构与实验结果。训练先后使用 5 个和 7 个仿真器，模型可直接迁移到真机。](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/f437f2a2ac365651d8cad020795cb50f28f67d84/assets/figures/overview.png)

## 快速开始

| 目标 | H100 卡数 | 操作指南 |
| --- | ---: | --- |
| 训练 Stage 1 | 128 + 64 | [5 个仿真器 · 第 1–65 步](examples/agent/rpent/README.zh-CN.md) |
| 续训 Stage 2 | 128 + 64 | [7 个仿真器 · 第 66–200 步](examples/agent/rpent/README.zh-CN.md#stage-2) |
| 试用 RUA-R1 | 8 | [在 LIBERO 上试跑 2 个回合](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start) |
| 评测模型 | 8 | [4 项基准 · 1,469 个有效回合](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation) |

两个仓库均使用 `reproduce/rua-r1` 分支。[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 用 128 张卡训练和采样，[RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 另用 64 张卡[运行仿真器](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md)。试跑和正式评测可共用一台配备 8 张 H100（80 GB）的专用节点。

<details>
<summary>对比两个阶段的训练配置</summary>

| 配置 | Stage 1 | Stage 2 |
| --- | --- | --- |
| 更新步数 | 第 1–65 步 | 第 66–200 步 |
| 仿真器 | LIBERO、RoboLab-120、ManiSkill 3、Meta-World、ArkPaint（`robopaint`） | 保留前五个，加入 RoboTwin 2.0 和 RoboDojo |
| 场景数 | 7,650 | 13,890 |
| 任务采样 | 在各仿真器内均匀采样 | 按难度采样（Frontier Sampling） |
| 保存间隔 | 每 13 步 | 每 10 步 |

两个阶段每次更新都使用 128 组数据，每组 8 条轨迹，学习率固定为 `1e-6`。

</details>

## 论文结果

[论文表 2](https://rua-r1.github.io/#results) 的九项平均分由八项任务成功率（%）和 ArkPaint 图像相似度（0–100 分）等权计算。四项评测单独统计 LIBERO、LIBERO-PRO、RoboLab-120 和 RoboTwin 2.0 的平均成功率。

| 模型权重 | 训练步数 | 仿真器数量 | 九项平均分 |
| --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + RUA-Harness | 0 | 0 | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 5 | 52.2 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | 7 | **57.3** |

论文中，Stage 2 的起点是另一次 5-Sim 训练在第 65 步保存的 checkpoint。

### 仿真器数量消融实验

表 4 只比较 LIBERO 和 LIBERO-PRO 的 Spatial、Object、Goal 三个套件，分别包含 150 个 ID 样本和 590 个 OOD 样本。表 2 还包含 LIBERO-10。

| 训练配置 | Checkpoint 步数 | 训练场景数 |
| --- | ---: | ---: |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 1,500 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 1,818 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 65、104、130 | 7,650 |
| [7-Sim](examples/agent/rpent/README.zh-CN.md#stage-2) | 200 | 13,890 |

[RLinf 文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [RPent 文档](https://rpent.readthedocs.io/zh-cn/latest/) · [微信](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>相关工作引用</summary>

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

</details>
