<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/logo_white.svg" alt="RLinf" width="260"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [Project](https://rua-r1.github.io) · [Checkpoints and results](#paper-results) · [Cite RUA-R1](https://rua-r1.github.io/#citation)

We trained **RUA-R1** from Qwen3.8-27B with online reinforcement learning across 13,890 scenarios in seven simulators, without robot demonstrations or supervised fine-tuning. RUA-Infra schedules rollouts across simulators.

## Quick Start

Both training stages use **128 H100s for training and rollout** and **64 H100s for simulation**.

**[Train to step 65 (5 simulators)](examples/agent/rpent/README.md)** · [Continue to step 200 (7 simulators)](examples/agent/rpent/README.md#stage-2) · [Evaluate on four benchmarks (8 H100s)](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start)

| Repository and branch | Role |
| --- | --- |
| [RLinf](https://github.com/RLinf/RLinf) · [`reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) | Training data, asynchronous rollouts, policy updates and checkpoint recovery |
| [RPent](https://github.com/RLinf/RPent) · [`reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | RUA-Harness, simulators, nine simulation benchmarks and robot deployment |

<details>
<summary>Compare the two training configurations</summary>

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Updates | 1–65 | 66–200 |
| Simulators | LIBERO, RoboLab-120, ManiSkill 3, Meta-World, RoboPaint | All five plus RoboTwin 2.0 and RoboDojo |
| Training scenarios | 7,650 | 13,890 |
| Task sampling | Uniform within each simulator | Frontier sampling |
| Checkpoints | Every 13 steps | Every 10 steps |

Both configurations use 128 groups of 8 episodes per update and a constant learning rate of `1e-6`.

</details>

## Paper Results

Table 2 compares three models using RUA-Harness. Stage 2 started from step 65 of a separate five-simulator run.

| Weights | Step | LIBERO (ID) | LIBERO-PRO (OOD) | RoboLab-120 | RoboTwin 2.0 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 0 | 13.0% | 15.0% | 25.4% | 26.1% | 19.9% |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 82.5% | 78.5% | **67.9%** | 54.2% | 70.8% |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | **89.0%** | **88.3%** | 66.7% | **75.9%** | **80.0%** |

### Simulator Scaling

We compare checkpoints with similar success rates on LIBERO Spatial, Object and Goal. Table 4 uses **step 78** for 5-Sim. Table 2 uses **step 65** for Stage 1. The LIBERO column below covers all four suites (Table 13).

| Run | Step | Scenarios | LIBERO (ID) | LIBERO-PRO (OOD) | RoboLab-120 | RoboTwin 2.0 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 1,500 | 81.5% | 79.0% | 59.6% | 49.0% | 67.3% |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 1,818 | 82.0% | 83.1% | 62.5% | 47.0% | 68.6% |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 78 | 7,650 | 81.5% | 80.5% | **70.4%** | 53.0% | 71.4% |
| [7-Sim](examples/agent/rpent/README.md#stage-2) | 200 | 13,890 | **89.0%** | **88.3%** | 66.7% | **75.9%** | **80.0%** |

[RLinf docs](https://rlinf.readthedocs.io/en/latest/) · [RPent docs](https://rpent.readthedocs.io/en/latest/) · [WeChat](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>Cite the underlying frameworks</summary>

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
