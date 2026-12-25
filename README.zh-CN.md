<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/logo_white.svg" alt="RLinf" width="260"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [项目主页](https://rua-r1.github.io) · [权重与结果](#论文结果) · [引用论文](https://rua-r1.github.io/#citation)

我们以 Qwen3.8-27B 为基座，通过在线强化学习训练出 **RUA-R1**。训练覆盖 7 个仿真器的 13,890 个场景，全程无需机器人示范或监督微调。RUA-Infra 负责跨仿真器调度。

## 快速开始

两个阶段都用 **128 张 H100 训练和采样**，另用 **64 张 H100 运行仿真器**。

**[用 5 个仿真器训练到第 65 步](examples/agent/rpent/README.zh-CN.md)** · [用 7 个仿真器续训到第 200 步](examples/agent/rpent/README.zh-CN.md#stage-2) · [四项评测（8 张 H100）](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start)

| 仓库与论文分支 | 分工 |
| --- | --- |
| [RLinf](https://github.com/RLinf/RLinf) · [`reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) | 准备训练数据、异步采样、policy 更新和 checkpoint 恢复 |
| [RPent](https://github.com/RLinf/RPent) · [`reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | RUA-Harness、仿真服务、九项仿真评测和真机部署 |

<details>
<summary>对比两个阶段的训练配置</summary>

| 配置 | Stage 1 | Stage 2 |
| --- | --- | --- |
| 更新步数 | 第 1–65 步 | 第 66–200 步 |
| 仿真器 | LIBERO、RoboLab-120、ManiSkill 3、Meta-World、RoboPaint | 保留前五个，加入 RoboTwin 2.0 和 RoboDojo |
| 场景数 | 7,650 | 13,890 |
| 任务采样 | 在各仿真器内均匀采样 | 按难度采样（Frontier Sampling） |
| 保存间隔 | 每 13 步 | 每 10 步 |

两个阶段每次更新都使用 128 组数据，每组 8 条轨迹，学习率固定为 `1e-6`。

</details>

## 论文结果

论文表 2 中的三个模型均使用 RUA-Harness 评测。Stage 2 从另一轮五环境训练的第 65 步续训。

| 模型权重 | 步数 | LIBERO (ID) | LIBERO-PRO (OOD) | RoboLab-120 | RoboTwin 2.0 | 四项平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 0 | 13.0% | 15.0% | 25.4% | 26.1% | 19.9% |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 82.5% | 78.5% | **67.9%** | 54.2% | 70.8% |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | **89.0%** | **88.3%** | 66.7% | **75.9%** | **80.0%** |

### 仿真器数量消融实验

为比较迁移效果，我们选取了在 LIBERO Spatial、Object 和 Goal 上成功率相近的 checkpoint。论文表 4 的 5-Sim 取**第 78 步**，表 2 的 Stage 1 取**第 65 步**。下表的 LIBERO 得分涵盖全部四个套件（论文表 13）。

| 实验 | 步数 | 场景数 | LIBERO (ID) | LIBERO-PRO (OOD) | RoboLab-120 | RoboTwin 2.0 | 四项平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 1,500 | 81.5% | 79.0% | 59.6% | 49.0% | 67.3% |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 1,818 | 82.0% | 83.1% | 62.5% | 47.0% | 68.6% |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 78 | 7,650 | 81.5% | 80.5% | **70.4%** | 53.0% | 71.4% |
| [7-Sim](examples/agent/rpent/README.zh-CN.md#stage-2) | 200 | 13,890 | **89.0%** | **88.3%** | 66.7% | **75.9%** | **80.0%** |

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
