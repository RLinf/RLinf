<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 project page"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

RUA-R1 is a single policy trained across **heterogeneous simulators** with **pure online RL**.<br>
We start from Qwen3.8-27B with no robot demonstrations or task-specific SFT.

[Train with RLinf](#quick-start) &emsp; [Paper](https://arxiv.org/abs/2612.41437) &emsp; [RPent](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/README.md) &emsp; [简体中文](README.zh-CN.md)

</div>

![RUA-R1 architecture and results. Training expands from five to seven simulators before zero-shot transfer to physical robots.](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## Paper Results

Training spans 13,890 scenarios across five simulators in Stage 1 and seven in Stage 2. Episode durations vary widely, so RLinf sets a sampling quota for each simulator to keep faster ones from dominating the training data.

- **Sample efficiency** · Training across five simulators cut the effective LIBERO episodes needed to reach 85% online success from 57.3k with LIBERO alone to 24.7k, a **2.3×** gain.
- **Generalization** · Across three shared suites, the success rate gap between LIBERO and LIBERO-PRO fell from 8.2 percentage points with LIBERO alone to 2.7 in Stage 2, a reduction of about **68%**.
- **Real robots** · RUA-R1 succeeded in 41 of 50 zero-shot trials (**82%**) across four platforms. On three other tasks, it ran **3.0–5.6×** as fast as cloud-hosted GPT-6 Astra.

### Model Checkpoints

RUA-R1 averaged **57.3** across nine simulation benchmarks, **37.6 points** above the base model with the same perception and control interface.

| [Model](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | Training | LIBERO | LIBERO-PRO | RoboUniverse | 9-bench avg. |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Base | 13.0% | 15.0% | 10.5% | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [Stage 1 · step&nbsp;65](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 78.5% | 73.2% | 24.0% | 52.2 |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1) | [Stage 2 · step&nbsp;200](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | **89.0%** | **83.8%** | **26.5%** | **57.3** |

> LIBERO / LIBERO-PRO · Up to **100 model turns** and **25,000 simulator steps** per episode. [Averages](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#evaluation-budget-and-timing)

[Table 2](https://rua-r1.github.io/#results) averages eight success rates (%) and the ArkPaint image similarity score (0–100). LIBERO measures in-domain performance, LIBERO-PRO tests unseen perturbations and RoboUniverse tests transfer to an unseen simulator.

<details>
<summary><a name="simulator-scaling"></a>Simulator scaling (Table 4)</summary>

Table 4 compares Spatial, Object and Goal only (150 LIBERO and 590 LIBERO-PRO episodes). The full LIBERO and LIBERO-PRO scores above also include LIBERO-10. The gap is LIBERO-PRO minus LIBERO in percentage points.

| Training | Step | LIBERO training episodes | LIBERO (ID) | LIBERO-PRO (OOD) | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 0 | 0 | 17.3% | 18.3% | +1.0 |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 66.6k | 93.3% | 85.1% | −8.2 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 42.5k | 93.3% | 86.6% | −6.7 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 65 | 24.7k | 92.7% | 84.9% | −7.8 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 104 | 39.3k | 95.3% | 89.5% | −5.8 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 130 | 49.1k | 98.7% | 89.7% | −9.0 |
| [7-Sim](examples/agent/rpent/README.md#stage-2) | 200 | 69.3k | 93.3% | 90.7% | −2.7 |

After 65 updates, 1-Sim and 5-Sim had similar success rates on these three LIBERO suites. On LIBERO-PRO, 5-Sim completed tasks more often after a missed grasp and generated fewer tokens per episode on average ([Section 5.3](https://arxiv.org/html/2612.41437v2#S5.SS3)).

Episode counts include only LIBERO rollouts that contributed to training after filtering. The 7-Sim run also adds LIBERO-10 and uses frontier sampling.

</details>

## Quick Start

Use the `reproduce/rua-r1` branch of both [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) and [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1).

| Goal | Guide |
| --- | --- |
| Train Stage 1 | [5 simulators · steps 1–65](examples/agent/rpent/README.md) |
| Continue to Stage 2 | [7 simulators · steps 66–200](examples/agent/rpent/README.md#stage-2) |
| Try RUA-R1 | [Run 2 LIBERO episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start) |
| Evaluate a checkpoint | [4 benchmarks · 1,469 valid episodes](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation) |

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
