<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 项目主页"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

我们以 Qwen3.8-27B 为基座，在 7 个仿真器中用在线强化学习训练 **RUA-R1**，未使用机器人示范数据或监督微调。

[快速开始](#快速开始) &emsp; [论文](https://arxiv.org/abs/2612.41437) &emsp; [RPent](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/README.zh-CN.md) &emsp; [English](README.md)

</div>

![RUA-R1 架构与实验结果。训练先后使用 5 个和 7 个仿真器，模型可直接迁移到真机。](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## 论文结果

RUA-R1 在九项仿真基准上的平均分为 **57.3**，比同样使用 RUA-Harness 的 Qwen3.8-27B 高 **37.6 分**。

- **样本效率**　5-Sim 的 LIBERO 样本效率是 1-Sim 的 **2.3 倍**。达到 85% 在线成功率所需的有效 LIBERO 回合从 5.73 万降至 2.47 万。
- **跨域泛化**　从 1-Sim 到 Stage 2，LIBERO 与 LIBERO-PRO 在共有套件上的成功率差距缩小约 **68%**（8.2 → 2.7 个百分点）。
- **真机迁移**　4 个平台上的零样本成功率为 **82%**（41/50）。在另 3 项任务上，端到端速度是云端 GPT-6 Astra 的 **3.0–5.6 倍**。

### 模型权重

| [模型](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | 训练配置 | 九项均分 | LIBERO-PRO | RoboUniverse |
| --- | --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 基座模型 | 19.7 | 15.0% | 10.5% |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [5-Sim · 第&nbsp;65&nbsp;步](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu.yaml) | 52.2 | 73.2% | 24.0% |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1) | [7-Sim · 第&nbsp;200&nbsp;步](examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml) | **57.3** | **83.8%** | **26.5%** |

[表 2](https://rua-r1.github.io/#results) 取八项成功率（%）与 ArkPaint 图像相似度（0–100）的均值。LIBERO-PRO 测试新扰动，RoboUniverse 测试跨仿真器迁移。

<details>
<summary><a name="仿真器数量消融实验"></a>仿真器数量消融实验（表 4）</summary>

表 4 只比较 Spatial、Object 和 Goal 三个套件，包含 150 个 LIBERO 回合和 590 个 LIBERO-PRO 回合。上表的 LIBERO-PRO 成绩还包含 LIBERO-10。差距按 LIBERO-PRO 成功率减去 LIBERO 成功率计算。

| 训练配置 | 步数 | LIBERO 训练回合数 | LIBERO（ID） | LIBERO-PRO（OOD） | 差距（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 0 | 0 | 17.3% | 18.3% | +1.0 |
| [1-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml) | 65 | 66.6k | 93.3% | 85.1% | −8.2 |
| [2-Sim](examples/agent/rpent/config/ablations/train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml) | 65 | 42.5k | 93.3% | 86.6% | −6.7 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 65 | 24.7k | 92.7% | 84.9% | −7.8 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 104 | 39.3k | 95.3% | 89.5% | −5.8 |
| [5-Sim](examples/agent/rpent/README.zh-CN.md#仿真器数量消融实验) | 130 | 49.1k | 98.7% | 89.7% | −9.0 |
| [7-Sim](examples/agent/rpent/README.zh-CN.md#stage-2) | 200 | 69.3k | 93.3% | 90.7% | −2.7 |

训练回合数只统计筛选后参与模型更新的 LIBERO 回合。7-Sim 还加入了 LIBERO-10，并按难度采样（Frontier Sampling）。

</details>

## 快速开始

| 目标 | H100 卡数 | 操作指南 |
| --- | ---: | --- |
| 训练 Stage 1 | 128 + 64 | [5 个仿真器 · 第 1–65 步](examples/agent/rpent/README.zh-CN.md) |
| 续训 Stage 2 | 128 + 64 | [7 个仿真器 · 第 66–200 步](examples/agent/rpent/README.zh-CN.md#stage-2) |
| 试用 RUA-R1 | 8 | [在 LIBERO 上试跑 2 个回合](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#quick-start) |
| 评测模型 | 8 | [4 项基准 · 1,469 个有效回合](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/eval/README.md#four-benchmark-evaluation) |

两个仓库均使用 `reproduce/rua-r1` 分支。[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 用 128 张卡训练和采样，[RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 另用 64 张卡[运行仿真器](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md)。试跑和正式评测都需独占一台配备 8 张 H100（每张 80 GB）的节点。

<details>
<summary>对比两个阶段的训练配置</summary>

| 配置 | Stage 1 | Stage 2 |
| --- | --- | --- |
| 更新步数 | 第 1–65 步 | 第 66–200 步 |
| 仿真器 | LIBERO、RoboLab-120、ManiSkill 3、Meta-World、ArkPaint（`robopaint`） | 保留前五个，加入 RoboTwin 2.0 和 RoboDojo |
| 任务数 / 场景数 | 218 / 7,650 | 332 / 13,890 |
| 任务采样 | 在各仿真器内均匀采样 | 按难度采样（Frontier Sampling） |
| 保存间隔 | 每 13 步 | 每 10 步 |

两个阶段每次更新都使用 128 组数据，每组 8 条轨迹，学习率固定为 `1e-6`。

</details>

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
