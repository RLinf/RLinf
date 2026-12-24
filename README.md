<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/logo_white.svg" alt="RLinf-logo" width="600"/>
</div>

<div align="center">
<a href="https://rua-r1.github.io"><img src="https://img.shields.io/badge/Project-rua--r1.github.io-00ADEF" alt="RUA-R1 Project"></a>
<a href="https://huggingface.co/RLinf/RUA-R1"><img src="https://img.shields.io/badge/Model-RLinf%2FRUA--R1-yellow?logo=huggingface&logoColor=white" alt="RUA-R1 Model"></a>
<a href="https://github.com/RLinf/RLinf"><img src="https://img.shields.io/badge/RLinf-Main%20Repo-181717?logo=github" alt="RLinf Main Repo"></a>
<a href="https://github.com/RLinf/RPent/tree/reproduce/rua-r1"><img src="https://img.shields.io/badge/RPent-reproduce%2Frua--r1-24292F?logo=github" alt="RPent reproduce/rua-r1"></a>
<a href="https://rlinf.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/RLinf%20Docs-Purple?color=8A2BE2&logo=readthedocs" alt="RLinf Docs"></a>
<a href="https://rpent.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/RPent%20Docs-00ADEF?logo=readthedocs&logoColor=white" alt="RPent Docs"></a>
<a href="https://rlinf.org/"><img src="https://img.shields.io/badge/Website-rlinf.org-00ADEF" alt="Website"></a>
<br>
<a href="https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true"><img src="https://img.shields.io/badge/WeChat%20Group-green?logo=wechat" alt="WeChat Group"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true"><img src="https://badgen.net/badge/icon/Slack%20Channel?icon=slack&amp;label&amp;color=4A154B&amp;labelColor=4A154B" alt="Slack Channel"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true"><img src="https://img.shields.io/badge/Discord%20Community-5865F2?logo=discord&logoColor=white" alt="Discord Community"></a>
</div>

<div align="center">

[![English](https://img.shields.io/badge/lang-English-blue.svg)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-red.svg)](README.zh-CN.md)

</div>

<h1 align="center">
  <sub>RUA-R1 (RL Engine): Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agent</sub>
</h1>

This `reproduce/rua-r1` reproduction branch of **[RLinf](https://github.com/RLinf/RLinf)** contains the reinforcement learning training engine, **DAGPO** algorithm, and distributed **RUA-Infra** behind **RUA-R1**. It pairs with **[`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)**, which provides **RUA-Harness**, disaggregated simulator pools, the nine-benchmark evaluation suite, and zero-shot physical robot deployment.

> **Upstream Status**: This branch is a self-contained reproduction snapshot for the RUA-R1 technical report. General-purpose capabilities developed here—including dynamic-batch off-policy correction, speculative rollout decoupling, collocated asynchronous scheduling, and black-box RPent agent training—are actively being upstreamed to **[`RLinf:main`](https://github.com/RLinf/RLinf)** and **[`RPent:main`](https://github.com/RLinf/RPent)**.

## Overview

Generalist robotic manipulation needs policies that combine open-world semantic reasoning, 3D geometric precision, and responsive closed-loop physical control across diverse robot morphologies. Supervised fine-tuning (SFT) suffers from scarce embodied reasoning traces and tends to memorize demonstration distributions, while bare single-simulator RL struggles with cold-start reward starvation, verbose reasoning, and observational overfitting to fixed scene priors.

**RUA-R1** trains a general-purpose vision-language model (`Qwen3.8-27B`) purely via online reinforcement learning—with **zero trajectory demonstrations**—across **seven heterogeneous simulators** (spanning five physics/rendering engines and ten robot morphologies). Scaling online RL across diverse dynamics eliminates single-simulator OOD overfitting (closing the LIBERO to zero-shot LIBERO-PRO gap below 1 percentage point), compresses per-turn reasoning by nearly an order of magnitude, and unlocks zero-shot transfer to an unseen simulator (`RoboUniverse`) and physical single- and dual-arm robots.

## Three Co-Designed Pillars

RUA-R1 coordinates three layers cleanly split across **RPent** and **RLinf**:

| Pillar | Home Repo | Core Design |
| :--- | :--- | :--- |
| **RUA-Harness** | [`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | Canonical mounting-base coordinates and inner-pad grasp TCPs, minimal 3D geometric perception (`segment` via frozen SAM 3 + RGB-D `back_project`), contact-non-blocking action chunking (`execute_actions`), and anchor-preserving dynamic context compaction. |
| **DAGPO** | **`RLinf:reproduce/rua-r1`** | *Decoupled Asynchronous Group Policy Optimization*: joint policy learning over active perception and chunked physical control, penalty-free group filtering, three-policy decoupled off-policy correction over compacted prefix chains, and a progressive two-stage heterogeneous curriculum (5 single-arm/brushwork simulators → 7 single- and dual-arm simulators with frontier difficulty sampling). |
| **RUA-Infra** | **`RLinf:reproduce/rua-r1`** + [`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | Hybrid GPU placement (collocated Megatron actor + SGLang rollout nodes paired with disaggregated runtime-isolated simulator pools), episode-granularity early slot release, ready-buffer fast-pool braking, and dynamic multi-environment batch balancing across a 20× simulator runtime skew. |

## Quick Start

Follow the four-step workflow below to reproduce RUA-R1 training; see [`examples/agent/rpent/README.md`](examples/agent/rpent/README.md) for the complete training guide, dataset commands, and config matrix.

1. **Check out both paired branches**:
   ```bash
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git
   ```
2. **Prepare task datasets** for your target simulators using `examples/agent/rpent/prepare_tasks.py`.
3. **Start simulator and SAM 3 pools** from `RPent:reproduce/rua-r1` (`robots/rl/deploy/`).
4. **Verify on a single node, then launch Stage 1 → Stage 2 training**:
   ```bash
   # Single-node Qwen3.5-4B verification
   python examples/agent/rpent/train.py \
     --config-name train_qwen3.5_4b_rpent_async_grpo \
     runner.max_steps=2

   # Stage 1 (5 simulators, Steps 1-65, 128 RL GPUs) -> Stage 2 (7 simulators, Steps 66-200, 128 RL GPUs)
   python examples/agent/rpent/train.py \
     --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu
   python examples/agent/rpent/train.py \
     --config-name train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu \
     runner.resume_dir=/path/to/handoff_from_stage1/global_step_65
   ```

### Repository Layout (RUA-R1 Scope)

| Path | Responsibility |
| :--- | :--- |
| [`examples/agent/rpent/`](examples/agent/rpent/README.md) | Training guide, Hydra entry point (`train.py`), dataset generator (`prepare_tasks.py`), and Stage 1 / Stage 2 / ablation configs (`config/`). |
| `rlinf/agents/rpent/` | Multi-turn embodied agent loop, prefix-chain compaction handling, and multi-simulator task mixture loader. |
| `rlinf/workers/` & `rlinf/algorithms/` | Collocated asynchronous rollout/actor orchestration, DAGPO three-policy off-policy correction, multi-environment buffer quotas, and frontier difficulty sampling. |
| `tests/unit_tests/rpent_rl/` | Unit tests verifying loss/padding invariance, compaction chains, scheduler/buffer behavior, and config hygiene. |

## Built on RLinf & RPent

RUA-R1 is part of the **RLinf & RPent Open-Source Embodied RL Ecosystem**. If you are starting a new embodied RL or physical-agent project, we recommend beginning from the flagship `main` repositories:

### [RLinf](https://github.com/RLinf/RLinf) — Reinforcement Learning Infrastructure for Embodied & Agentic AI

**[RLinf](https://github.com/RLinf/RLinf)** is a flexible, scalable open-source RL framework built for post-training foundation models across embodied intelligence and agentic tasks. It supports Vision-Language-Action (VLA) models, Vision-Language Models (VLMs), World Models, and multi-turn online/asynchronous RL across Megatron-LM, FSDP, SGLang, and vLLM—with unified macro-to-micro scheduling for collocated, disaggregated, and hybrid GPU placement.

- **Repository (`main`)**: [github.com/RLinf/RLinf](https://github.com/RLinf/RLinf)
- **Documentation**: [English Docs](https://rlinf.readthedocs.io/en/latest/) · [中文文档](https://rlinf.readthedocs.io/zh-cn/latest/)
- **Models & Website**: [HuggingFace (`RLinf`)](https://huggingface.co/RLinf) · [rlinf.org](https://rlinf.org/)
- **Paper**: [RLinf: Flexible and Efficient Large-Scale Reinforcement Learning via Macro-to-Micro Flow Transformation](https://arxiv.org/abs/2509.15965)

### [RPent](https://github.com/RLinf/RPent) — Agentic Infrastructure for the Physical World

**[RPent (Recursive Physical Agent)](https://github.com/RLinf/RPent)** is a service-oriented, standardized, and composable framework for building embodied agents that perceive, reason, act, and evolve across simulators and real hardware. Beyond RUA-R1, RPent supports Code as Policy, Harness VLA, Lento 1.0, recursive memory, a trajectory data flywheel, an interactive multi-benchmark leaderboard, and zero-shot real-robot extensions.

- **Repository (`main`)**: [github.com/RLinf/RPent](https://github.com/RLinf/RPent) · **RUA-R1 Companion Branch**: [`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)
- **Documentation & Leaderboard**: [English Docs](https://rpent.readthedocs.io/en/latest/) · [中文文档](https://rpent.readthedocs.io/zh-cn/latest/) · [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html)
- **Papers**: [Harness VLA](https://arxiv.org/abs/2607.08448) · [Lento 1.0](https://arxiv.org/abs/2612.18627)

## Citation

If you build on **RLinf**, **RPent**, or **RUA-R1**, please cite our work:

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

## Community & Contact

Join our open-source community via [WeChat](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true), [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true), or [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true), or open an issue on [RLinf](https://github.com/RLinf/RLinf) / [RPent](https://github.com/RLinf/RPent).
