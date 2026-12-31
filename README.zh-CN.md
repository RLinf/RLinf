<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 项目主页"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

RUA-R1 从 Qwen3.8-27B 出发，在**多个异构仿真器**中联合训练同一个 policy。<br>
训练采用**纯在线强化学习**，不使用机器人示范数据，也不针对具体任务做监督微调（SFT）。

[用 RLinf 训练](#快速开始) &emsp; [论文](https://arxiv.org/abs/2612.41437) &emsp; [RPent](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/README.zh-CN.md) &emsp; [English](README.md)

</div>

![RUA-R1 架构与实验结果。训练先后使用 5 个和 7 个仿真器，模型可直接迁移到真机。](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## 论文结果

Stage 1 使用 5 个仿真器，Stage 2 扩展到 7 个，共覆盖 13,890 个场景。各仿真器的回合耗时差异很大，RLinf 通过采样配额控制各仿真器在每批训练数据中的样本占比。

- **样本效率**　在 LIBERO 上达到 85% 的在线成功率，单独训练需要 5.73 万个有效回合，联合 5 个仿真器训练只需 2.47 万个 LIBERO 回合，样本效率是前者的 **2.3&nbsp;倍**。
- **跨域泛化**　在三个共有套件上，LIBERO 与 LIBERO-PRO 的成功率差距从 8.2 个百分点（只用 LIBERO 训练）降至 2.7 个百分点（Stage 2），缩小约 **68%**。
- **真机迁移**　模型无需真机微调，在 4 个平台的 50 次测试中成功 41 次（**82%**）。在另外 3 项任务上，执行速度是云端 GPT-6 Astra 的 **3.0–5.6&nbsp;倍**。

### 模型权重

使用相同的感知和控制接口，RUA-R1 在九项仿真基准上的平均分为 **57.3**，比基座模型高 **37.6 分**。

| [模型](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | 训练阶段 | LIBERO | LIBERO-PRO | RoboUniverse | 九项均分 |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 基座模型 | 13.0% | 15.0% | 10.5% | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [Stage 1 · 第&nbsp;65&nbsp;步](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 78.5% | 73.2% | 24.0% | 52.2 |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1) | [Stage 2 · 第&nbsp;200&nbsp;步](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | **89.0%** | **83.8%** | **26.5%** | **57.3** |

> LIBERO / LIBERO-PRO · 每回合模型最多回复 **100 次**，仿真器最多执行 **25,000 步**。[实测均值](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#评测预算与耗时)

[表 2](https://rua-r1.github.io/#results) 将八项成功率（%）和 ArkPaint 图像相似度（0–100）等权平均。LIBERO 评测域内表现，LIBERO-PRO 和 RoboUniverse 分别评测模型应对新扰动和新仿真器的能力。

<details>
<summary><a name="仿真器数量消融实验"></a>仿真器数量消融实验（表 4）</summary>

表 4 只比较 Spatial、Object 和 Goal 三个套件，包含 150 个 LIBERO 回合和 590 个 LIBERO-PRO 回合。上表的 LIBERO 和 LIBERO-PRO 成绩还包含 LIBERO-10。差距按 LIBERO-PRO 成功率减去 LIBERO 成功率计算。

| 训练配置 | 步数 | LIBERO 训练回合数 | LIBERO（ID） | LIBERO-PRO（OOD） | 差距（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 0 | 0 | 17.3% | 18.3% | +1.0 |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 66.6k | 93.3% | 85.1% | −8.2 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 42.5k | 93.3% | 86.6% | −6.7 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 65 | 24.7k | 92.7% | 84.9% | −7.8 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 104 | 39.3k | 95.3% | 89.5% | −5.8 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 130 | 49.1k | 98.7% | 89.7% | −9.0 |
| [7-Sim](examples/agent/rpent/README.zh-CN.md#stage-2) | 200 | 69.3k | 93.3% | 90.7% | −2.7 |

训练 65 步后，1-Sim 和 5-Sim 在这三个 LIBERO 套件上的成功率接近。在 LIBERO-PRO 上，5-Sim 抓空后最终完成任务的比例更高，每回合平均生成的 token 也更少（[论文第 5.3 节](https://arxiv.org/html/2612.41437v2#S5.SS3)）。

训练回合数只统计筛选后参与模型更新的 LIBERO 回合。7-Sim 还加入了 LIBERO-10，并按难度采样（Frontier Sampling）。

</details>

## 快速开始

[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 和 [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 均使用 `reproduce/rua-r1` 分支。

| 目标 | 操作指南 |
| --- | --- |
| 训练 Stage 1 | [5 个仿真器 · 第 1–65 步](examples/agent/rpent/README.zh-CN.md) |
| 续训 Stage 2 | [7 个仿真器 · 第 66–200 步](examples/agent/rpent/README.zh-CN.md#stage-2) |
| 试用 RUA-R1 | [在 LIBERO 上运行 2 个回合](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#快速开始) |
| 评测模型 | [4 项基准 · 1,469 个有效回合](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.zh-CN.md#四项仿真评测) |

[RLinf 文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [RPent 文档](https://rpent.readthedocs.io/zh-cn/latest/) · [微信](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>引用 RUA-R1 和相关框架</summary>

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
