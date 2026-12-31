<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 project page"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Large-scale online reinforcement learning for robot manipulation**

Starting from Qwen3.8-27B, we trained a single policy on 332 tasks across 13,890 scenarios in seven simulators.<br>
Training used online RL throughout, with no robot demonstrations or task-specific supervised fine-tuning (SFT).

[Train with RLinf](#quick-start) &emsp; [Paper](https://arxiv.org/abs/2612.41437) &emsp; [RPent](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/README.md) &emsp; [简体中文](README.zh-CN.md)

</div>

## Training

RPent runs simulators in parallel across multiple machines. RLinf collects trajectories asynchronously. For each update, it selects 1,024 filtered episodes using per-simulator quotas.

- **Stage 1** · We trained for 65 steps on 218 tasks across 7,650 scenarios in five simulators.
- **Stage 2** · We resumed from the full checkpoint at step 65, added bimanual tasks from RoboTwin 2.0 and RoboDojo, and trained through step 200.

<details>
<summary>Training architecture and experiments (Figure 1)</summary>

![RUA-R1 simulation training, system architecture, physical tasks and evaluation results](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

[Section 5.3](https://arxiv.org/html/2612.41437v2#S5.SS3) details the training steps, tasks and sampling strategy for each run.

</details>

## Paper Results

- **Simulation** · The Stage 2 model averaged **57.3** across nine simulation benchmarks.
- **Physical robots** · Without fine-tuning on real robots, the model succeeded in 41 of 50 trials (**82%**) across four robot platforms.

### Model Checkpoints

| [Model](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | Training | Simulators | LIBERO | LIBERO-PRO | 9-benchmark avg. |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Base | — | 13.0% | 15.0% | 19.7 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1-Stage1 "RLinf/RUA-R1-Stage1") | Stage&nbsp;1 · step&nbsp;65 | 5 | 78.5% | 73.2% | 52.2 |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1 "RLinf/RUA-R1") | Stage&nbsp;2 · step&nbsp;200 | 7 | **89.0%** | **83.8%** | **57.3** |

> [LIBERO / LIBERO-PRO evaluation budget](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#evaluation-budget) · Up to **100 model turns** and **25,000 simulator steps** per episode.

LIBERO measures in-distribution (ID) performance and LIBERO-PRO measures out-of-distribution (OOD) generalization. [Table 2](https://rua-r1.github.io/#results) reports all nine benchmarks.

<details>
<summary><a name="simulator-scaling"></a>Results by training configuration (Table 4)</summary>

Table 4 compares Spatial, Object and Goal only (150 LIBERO and 590 LIBERO-PRO episodes). The full LIBERO and LIBERO-PRO scores above also include LIBERO-10. The gap is LIBERO-PRO minus LIBERO in percentage points.

Episode counts include only LIBERO episodes used for policy updates. The runs differ in length. The 7-Sim run also includes LIBERO-10 and uses frontier sampling.

| Training | Step | LIBERO training episodes | LIBERO (ID) | LIBERO-PRO (OOD) | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 0 | 0 | 17.3% | 18.3% | +1.0 |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 66.6k | 93.3% | 85.1% | −8.2 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 42.5k | 93.3% | 86.6% | −6.7 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 65 | 24.7k | 92.7% | 84.9% | −7.8 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 104 | 39.3k | 95.3% | 89.5% | −5.8 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 130 | 49.1k | 98.7% | 89.7% | −9.0 |
| [7-Sim](examples/agent/rpent/README.md#stage-2) | 200 | 69.3k | 93.3% | 90.7% | −2.7 |

</details>

## Quick Start

Use `reproduce/rua-r1` for [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) and [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1).

- **Training** · [Stage 1](examples/agent/rpent/README.md) · [Continue from step 65](examples/agent/rpent/README.md#stage-2)
- **Evaluation** · [Run two LIBERO episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start) · [Evaluate on four benchmarks](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation)

<details>
<summary>Documentation and citations</summary>

[RLinf docs](https://rlinf.readthedocs.io/en/latest/) · [RPent docs](https://rpent.readthedocs.io/en/latest/)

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
