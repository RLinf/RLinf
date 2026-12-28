<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/logo_white.svg" alt="RLinf" width="260"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [Project](https://rua-r1.github.io) · [Quick Start](#quick-start) · [Checkpoints and results](#paper-results) · [Cite RUA-R1](https://rua-r1.github.io/#citation)

We trained **RUA-R1** from Qwen3.8-27B with online reinforcement learning across 13,890 scenarios in seven simulators, without robot demonstrations or supervised fine-tuning. RUA-Infra schedules rollouts across simulators.

![RUA-R1 architecture and results. Training expands from five to seven simulators before zero-shot transfer to physical robots.](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/f437f2a2ac365651d8cad020795cb50f28f67d84/assets/figures/overview.png)

## Quick Start

| Goal | H100s | Guide |
| --- | ---: | --- |
| Train Stage 1 | 128 + 64 | [5 simulators · steps 1–65](examples/agent/rpent/README.md) |
| Continue to Stage 2 | 128 + 64 | [7 simulators · steps 66–200](examples/agent/rpent/README.md#stage-2) |
| Try RUA-R1 | 8 | [Run 2 LIBERO episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start) |
| Evaluate a checkpoint | 8 | [4 benchmarks · 1,469 valid episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation) |

Use the `reproduce/rua-r1` branch of both repositories. [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) uses 128 GPUs for training and rollout. [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) uses 64 more to [run the simulators](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md). For either evaluation, use one dedicated node with eight 80 GB H100s.

<details>
<summary>Compare the two training configurations</summary>

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Updates | 1–65 | 66–200 |
| Simulators | LIBERO, RoboLab-120, ManiSkill 3, Meta-World, ArkPaint (`robopaint`) | All five plus RoboTwin 2.0 and RoboDojo |
| Training scenarios | 7,650 | 13,890 |
| Task sampling | Uniform within each simulator | Frontier sampling |
| Checkpoints | Every 13 steps | Every 10 steps |

Both configurations use 128 groups of 8 episodes per update and a constant learning rate of `1e-6`.

</details>

## Paper Results

[Table 2](https://rua-r1.github.io/#results) averages eight success rates (%) and the ArkPaint visual similarity score (0–100) with equal weight. The four-benchmark report averages success rates on LIBERO, LIBERO-PRO, RoboLab-120 and RoboTwin 2.0.

| Weights | Training step | Simulators | Nine-benchmark average |
| --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + RUA-Harness | 0 | 0 | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 5 | 52.2 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | 7 | **57.3** |

For Stage 2, we resumed training from the step 65 checkpoint of a separate five-simulator run.

### Simulator Scaling

Table 4 compares the Spatial, Object and Goal suites of LIBERO (150 ID episodes) and LIBERO-PRO (590 OOD episodes). Table 2 also includes LIBERO-10.

| Training configuration | Checkpoint steps | Training scenarios |
| --- | ---: | ---: |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 1,500 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 1,818 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 65, 104, 130 | 7,650 |
| [7-Sim](examples/agent/rpent/README.md#stage-2) | 200 | 13,890 |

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
