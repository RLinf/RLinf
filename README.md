<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 project page"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

We trained **RUA-R1** from Qwen3.8-27B with online RL in seven simulators, without demonstrations or supervised fine-tuning.

[Quick Start](#quick-start) &emsp; [Paper](https://arxiv.org/abs/2612.41437) &emsp; [RPent](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/README.md) &emsp; [简体中文](README.zh-CN.md)

</div>

![RUA-R1 architecture and results. Training expands from five to seven simulators before zero-shot transfer to physical robots.](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## Paper Results

RUA-R1 averages **57.3** across nine simulation benchmarks, **37.6 points** above Qwen3.8-27B with the same RUA-Harness.

- **Sample efficiency** · 5-Sim achieved **2.3×** the LIBERO sample efficiency of 1-Sim. Reaching 85% online success took 24.7k LIBERO episodes after filtering, down from 57.3k.
- **Generalization** · On three matched suites, the success rate gap between LIBERO and LIBERO-PRO narrowed by about **68%**, from 8.2 percentage points with 1-Sim to 2.7 in Stage 2.
- **Real robots** · RUA-R1 achieved **82%** zero-shot success (41/50) across four platforms. On three separate tasks, its end-to-end speedup over cloud-hosted GPT-6 Astra ranged from **3.0× to 5.6×**.

### Model Checkpoints

| [Model](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | Training | 9-benchmark avg. | LIBERO-PRO | RoboUniverse |
| --- | --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Base | 19.7 | 15.0% | 10.5% |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [5-Sim · step&nbsp;65](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 52.2 | 73.2% | 24.0% |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1) | [7-Sim · step&nbsp;200](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | **57.3** | **83.8%** | **26.5%** |

[Table 2](https://rua-r1.github.io/#results) averages eight success rates (%) and ArkPaint image similarity (0–100). LIBERO-PRO tests unseen perturbations. RoboUniverse tests transfer to an unseen simulator.

<details>
<summary><a name="simulator-scaling"></a>Simulator scaling (Table 4)</summary>

Table 4 compares Spatial, Object and Goal only (150 LIBERO and 590 LIBERO-PRO episodes). The full LIBERO-PRO scores above also include LIBERO-10. The gap is LIBERO-PRO minus LIBERO in percentage points.

| Training | Step | LIBERO training episodes | LIBERO (ID) | LIBERO-PRO (OOD) | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 0 | 0 | 17.3% | 18.3% | +1.0 |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 66.6k | 93.3% | 85.1% | −8.2 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 42.5k | 93.3% | 86.6% | −6.7 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 65 | 24.7k | 92.7% | 84.9% | −7.8 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 104 | 39.3k | 95.3% | 89.5% | −5.8 |
| [5-Sim](examples/agent/rpent/README.md#simulator-scaling) | 130 | 49.1k | 98.7% | 89.7% | −9.0 |
| [7-Sim](examples/agent/rpent/README.md#stage-2) | 200 | 69.3k | 93.3% | 90.7% | −2.7 |

Episode counts include only LIBERO rollouts that contributed to training after filtering. The 7-Sim run also adds LIBERO-10 and uses frontier sampling.

</details>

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
