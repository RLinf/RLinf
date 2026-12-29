<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 project page"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

We trained **RUA-R1** from Qwen3.8-27B with online RL in seven simulators, without demonstrations or supervised fine-tuning.

[Quick Start](#quick-start) &emsp; [Paper](https://arxiv.org/abs/2612.41437) &emsp; [RPent](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/README.md) &emsp; [简体中文](README.zh-CN.md)

</div>

![RUA-R1 architecture and results. Training expands from five to seven simulators before zero-shot transfer to physical robots.](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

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
| Tasks / scenarios | 218 / 7,650 | 332 / 13,890 |
| Task sampling | Uniform within each simulator | Frontier sampling |
| Checkpoints | Every 13 steps | Every 10 steps |

Both configurations use 128 groups of 8 episodes per update and a constant learning rate of `1e-6`.

</details>

## Paper Results

[Table 2](https://rua-r1.github.io/#results) gives equal weight to eight success rates (%) and the ArkPaint visual similarity score (0–100). The four-benchmark evaluation reports the mean success rate across LIBERO, LIBERO-PRO, RoboLab-120 and RoboTwin 2.0.

| [Weights](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | Step | Simulators | LIBERO (ID) | LIBERO-PRO (OOD) | 9-benchmark avg. |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + RUA-Harness | 0 | 0 | 13.0% | 15.0% | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 5 | 78.5% | 73.2% | 52.2 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | 7 | **89.0%** | **83.8%** | **57.3** |

### Simulator Scaling

Table 4 compares only the Spatial, Object and Goal suites (150 LIBERO episodes and 590 LIBERO-PRO episodes). Table 2 also includes LIBERO-10.

| Training | Step | Scenarios | LIBERO (ID) | LIBERO-PRO (OOD) |
| --- | ---: | ---: | ---: | ---: |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 1,500 | 93.3% | 85.1% |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 1,818 | 93.3% | 86.6% |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 65 | 7,650 | 92.7% | 84.9% |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 104 | 7,650 | 95.3% | 89.5% |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 130 | 7,650 | 98.7% | 89.7% |
| [7-Sim](examples/agent/rpent/README.md#stage-2) | 200 | 13,890 | 93.3% | 90.7% |

[RLinf docs](https://rlinf.readthedocs.io/en/latest/) · [RPent docs](https://rpent.readthedocs.io/en/latest/) · [WeChat](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>Cite RUA-R1 and the underlying frameworks</summary>

```bibtex
@article{xu2026ruar1,
  title={RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents},
  author={Xu, Zhexuan and Yan, Yuchen and Li, Zuojun and Cheng, Ke and Peng, Changwei and Lin, Hao and Zhu, Chunyang and Guo, Zhen and Huang, Zhanpeng and Jia, Ranwen and Shen, Caizimu and Zhang, Jialin and Fu, Xu and Ke, Lei and Chen, Zhijun and Li, Yanghao and Tang, Wenhao and Li, Wenbo and Chen, Yinuo and Yao, Qi and Yang, Ke and Wang, Weiyang and Liu, Shengbang and Chen, Yufan and Yu, Haoyang and Li, Tianlin and Zhang, Quanlu and Li, Boxun and Gao, Feng and Yu, Chao and Wang, Yu},
  journal={arXiv preprint arXiv:2612.41437},
  year={2026}
}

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
