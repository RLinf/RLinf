<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 项目主页"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**面向机器人操作的大规模在线强化学习**

我们从 Qwen3.8-27B 出发，在 7 个仿真器中联合训练同一个 policy，覆盖 332 项任务、13,890 个场景。<br>
训练全程采用在线强化学习，未使用机器人示范数据，也未针对具体任务做监督微调（SFT）。

[用 RLinf 训练](#快速开始) &emsp; [论文](https://arxiv.org/abs/2612.41437) &emsp; [RPent](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/README.zh-CN.md) &emsp; [English](README.md)

</div>

## 训练流程

RPent 负责多机并行仿真，RLinf 异步收集轨迹。每次更新 policy 时，RLinf 按各仿真器的配额选取 1,024 个有效回合。

- **Stage 1**　在 5 个仿真器中训练 65 步，覆盖 218 项任务、7,650 个场景。
- **Stage 2**　从第 65 步的完整 checkpoint 续训到第 200 步，加入 RoboTwin 2.0 和 RoboDojo 的双臂任务。

<details>
<summary>训练架构与实验概览（论文图 1）</summary>

![RUA-R1 的仿真训练流程、系统架构、真机任务与评测结果](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

图中各组的训练步数、任务和采样方式见[论文第 5.3 节](https://arxiv.org/html/2612.41437v2#S5.SS3)。

</details>

## 论文结果

- **仿真评测**　Stage 2 模型在九项仿真基准上的平均得分为 **57.3**。
- **真机评测**　模型未经真机微调，在 4 个平台的 50 次测试中成功 41 次（**82%**）。

### 模型权重

| [模型](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | 训练阶段 | 仿真器数 | LIBERO | LIBERO-PRO | 九项均分 |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 基座模型 | — | 13.0% | 15.0% | 19.7 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1-Stage1 "RLinf/RUA-R1-Stage1") | Stage&nbsp;1 · 第&nbsp;65&nbsp;步 | 5 | 78.5% | 73.2% | 52.2 |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1 "RLinf/RUA-R1") | Stage&nbsp;2 · 第&nbsp;200&nbsp;步 | 7 | **89.0%** | **83.8%** | **57.3** |

> [LIBERO / LIBERO-PRO 评测预算](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#评测预算) · 每回合模型最多回复 **100 次**，仿真器最多执行 **25,000 步**。

LIBERO 为域内评测（ID），LIBERO-PRO 为分布外评测（OOD）。完整结果见[论文表 2](https://rua-r1.github.io/#results)。

<details>
<summary><a name="仿真器数量消融实验"></a>不同训练配置的评测结果（表 4）</summary>

表 4 只统计 Spatial、Object 和 Goal（LIBERO 150 个回合，LIBERO-PRO 590 个回合）。上方权重表还包含 LIBERO-10。差距为 LIBERO-PRO 成功率减去 LIBERO 成功率。

训练回合数只统计筛选后用于更新 policy 的 LIBERO 回合。各组训练步数有所不同，7-Sim 还加入了 LIBERO-10，并按任务难度采样。

| 训练配置 | 步数 | LIBERO 训练回合数 | LIBERO（ID） | LIBERO-PRO（OOD） | 差距（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 0 | 0 | 17.3% | 18.3% | +1.0 |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 66.6k | 93.3% | 85.1% | −8.2 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 42.5k | 93.3% | 86.6% | −6.7 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 65 | 24.7k | 92.7% | 84.9% | −7.8 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 104 | 39.3k | 95.3% | 89.5% | −5.8 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 130 | 49.1k | 98.7% | 89.7% | −9.0 |
| [7-Sim](examples/agent/rpent/README.zh-CN.md#stage-2) | 200 | 69.3k | 93.3% | 90.7% | −2.7 |

</details>

## 快速开始

[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 和 [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 都用 `reproduce/rua-r1` 分支。

- **训练**　[Stage 1](examples/agent/rpent/README.zh-CN.md) · [从第 65 步续训](examples/agent/rpent/README.zh-CN.md#stage-2)
- **评测**　[LIBERO 试跑（2 个回合）](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#快速开始) · [四项基准](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#四项仿真评测)

<details>
<summary>文档与引用</summary>

[RLinf 文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [RPent 文档](https://rpent.readthedocs.io/zh-cn/latest/)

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
