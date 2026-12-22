在 AMD Instinct MI325X 上用 RLinf 训练机器人智能体
================================================================

最后更新：2026 年 12 月 22 日。

*Fast-RUA 单节点强化学习配方：从 4B 到 27B*

一台 8 卡 AMD Instinct MI325X 服务器，可以同时承担机器人仿真交互、多模态采样、策略训练和独立评测。我们从 `Fast-RUA-4B-SFT <https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT>`__ 出发，用 `RLinf <https://github.com/RLinf/RLinf>`__ 将机器人在 LIBERO 中的多轮尝试组织成训练样本，仅凭任务最终成败更新规划器。经过强化学习，4B 模型在四个任务套件的新初始场景中都取得了更高的首试成功率。

这套单节点配方可以随模型规模调整。4B 采用 **4 卡训练、2 卡采样、1 卡视觉分割**\ ，第八张卡独立评测。扩展到 27B 时，我们将资源重新分配为 **6+1+1**\ ，利用单卡大显存和长轨迹负载均衡，在保留完整交互历史的条件下，完成了最长超过 35,000 个 token 的多模态轨迹前反向验证。

1. Robot-Use Agent：让规划器从操作结果中学习
--------------------------------------------

“打开中间的抽屉”对机器人来说是一串相互依赖的决策。它需要从相机画面中找到正确的把手，选择接近的角度，闭合夹爪，再判断抽屉有没有随手臂移动。如果第一次抓空，下一步应当重新定位还是继续拉动，取决于刚刚发生了什么。

.. raw:: html

   <div style="text-align: center;">
     <video controls loop muted playsinline preload="metadata" width="100%"
            poster="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-rl-demo.en.jpg">
       <source src="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-rl-demo.en.mp4" type="video/mp4">
       Your browser does not support the video tag.
     </video>
   </div>

*Fast-RUA-4B-RL 在 9 轮交互中完成任务。画面选自 LIBERO-Goal 终评，按工具调用展示关键帧，播放时长不代表实际操作耗时。*

面对同一个抽屉，许多视觉—语言—动作模型（VLA）会根据指令和图像直接预测机械臂接下来的一段动作。\ `Fast-RUA <https://github.com/roboterax/Fast-RUA>`__ 把决策接口放在工具调用这一层：视觉语言规划器生成 Python 代码，调用定位把手、移动机械臂、闭合夹爪等工具，执行环境负责具体控制，并返回新的相机画面和执行结果。

这种 Robot-Use Agent（RUA）架构让机器人操作可以沿用智能体强化学习的训练方式。一次工具调用把模型决策与环境反馈联系起来，多轮交互串成一条轨迹。即使底层控制器保持不变，规划器也可以通过试错学习何时观察、如何组合工具，以及失败后怎样调整计划。

监督微调让规划器学会如何使用工具。强化学习进一步提供了一个选择策略的依据：\ **在相同的起始场景下，哪一种决策序列更有可能完成任务？** 我们固定工具接口和观察格式，只用 LIBERO 的最终成败作为奖励。规划器可以探索不同的操作顺序，无需人为规定该观察几次、何时重试，或为每个中间动作单独设计奖励。

2. 单节点架构：让采样、训练与评测并行
-------------------------------------

机器人强化学习对显存的需求有两个来源。采样端要同时维持多个独立的多模态会话，训练端则需要回看整条交互轨迹。一次尝试最多包含 30 轮模型回复，上下文上限为 65,536 个 token。随着图像和工具返回值不断累积，最难放进显存的往往是少数长轨迹。

我们选择 `AMD Instinct MI325X <https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html>`__\ ，看重的是\ **每张卡配备的 256 GB HBM3E 显存**\ 。FSDP2 可以把模型参数等状态分散到多张卡上，而单条轨迹在前向计算中产生的临时张量仍可能集中在一张卡上。单卡容量直接影响每个训练进程能处理多长的交互历史。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-architecture.en.png
   :alt: Fast-RUA-4B 单节点架构：4 卡训练、2 卡采样、1 卡视觉分割、1 卡独立评测
   :align: center
   :width: 100%

   *图 1｜Fast-RUA-4B 的 4+2+1 训练配置。第八张卡独立评测，不参与策略更新。*

这套配比来自对采样和训练速度的实测。在早期小批量测试中，两个 SGLang 副本每分钟生成的轨迹组数，接近四张训练卡每分钟能处理的组数。SAM3 单独用一张卡处理视觉分割，避免与规划器争用采样资源。第八张卡在训练期间评测刚保存的模型。

RLinf 如何把多轮交互变成一次策略更新
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**多模态会话（Session Server）。** 每条轨迹对应一个独立会话。模型生成的代码交给环境执行，原始 token ID 和对应的对数概率留在会话里。下一轮只追加新观察。这种 Token-in-Token-out 方式避免了将工具调用重新拼成文本再分词时，训练目标与采样概率发生错位。

**异步采样（Asynchronous Rollout）。** 有的尝试一次就能抓住把手，有的需要多次观察和重试。RLinf 允许 SGLang 在训练端更新权重时继续采样，用缓冲队列吸收不同轨迹的耗时差异。为限制旧策略对训练的影响，配方要求每组最早使用的策略版本与训练端当前版本相差不超过两次更新。

**分布式训练与权重同步。** 四张训练卡通过 FSDP2 分片保存模型状态，协同完成策略更新。RLinf 再将新权重同步给两个采样副本，让机器人用更新后的策略继续探索。针对 ROCm 上不同图像形状带来的视觉编码开销，我们还将视觉分块投影改写为等价的矩阵乘法，见 `RLinf #2126 <https://github.com/RLinf/RLinf/pull/2126>`__\ 。

3. Fast-RUA-4B：从监督微调到强化学习
------------------------------------

我们以基于 Qwen3.5-4B 的 Fast-RUA-4B-SFT 为起点，使用组相对策略优化（GRPO）。每次更新选取 32 个初始状态，每个状态独立尝试 8 次，共 256 条轨迹。任务完成记 1 分，失败记 0 分。通过比较同一起点下的不同尝试，模型可以从成功和失败的差异中学习。训练使用 BF16 计算，学习率为 1×10⁻⁶，策略裁剪系数为 0.2。

我们将每个任务的 50 个初始状态分成三组：35 个用于训练，5 个用于选择模型，10 个留作最终评测。两个模型在终评中面对完全相同的起始场景，每个场景各尝试一次。这个设计衡量的是模型应对\ **已知任务中新场景布局**\ 的能力。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-results.en.png
   :alt: Fast-RUA-4B 的训练成功率、验证集选模曲线和四个 LIBERO 套件的终评结果
   :align: center
   :width: 100%

   *图 2｜左：25 次更新中每批轨迹的成功率及过去 5 步均值。中：SFT 基线与每 5 步保存的模型在独立验证集上的首试成功率。右：SFT 与入选 RL 模型在留出集上的表现，每个套件 100 个初态，Long 对应 LIBERO-10。*

**训练收益在独立评测中得到验证。** 前 5 步的训练轨迹平均成功率为 16.5%，最后 5 步达到 36.3%。验证集首试成功率从 SFT 的 39.5% 升至第 20 步的 52.5%，第 25 步回落至 48.0%。因此，我们用第 20 步的模型做终评。到这一刻，训练端已消费 5,120 条交互轨迹。

在本次配方验证中，我们对 LIBERO 的 40 个任务、400 个留出初态做了配对评测。SFT 模型的首试成功率为 37.8%（151/400），RL 模型为 49.8%（199/400），配对差为 12.0 个百分点（95% 置信区间：+6.6 至 +17.4）。两者使用相同的工具接口、采样参数和 30 轮交互上限。¹

.. list-table:: 各任务套件的首试成功率（每套件 100 个留出初态）
   :header-rows: 1

   * - 任务套件
     - SFT
     - RL
   * - Spatial
     - 19%
     - 32%
   * - Object
     - 73%
     - 79%
   * - Goal
     - 36%
     - 52%
   * - LIBERO-10
     - 23%
     - 36%

提升最大的是 LIBERO-Goal：在相同物体布局下，机器人需要根据不同目标选择操作，首试成功率从 36% 升至 52%。在考察空间关系的 Spatial 和需要连续完成多步操作的 LIBERO-10 中，成功率也分别提高了 13 个百分点。即使在 SFT 已达到 73% 的 Object 上，RL 仍将成功率推至 79%。

回到开头的抽屉任务。在同一初始场景下，SFT 规划器在 11 轮交互后未能打开中间抽屉，RL 规划器则在夹住把手后连续向外拉动，第 9 轮完成任务。

.. raw:: html

   <div style="text-align: center;">
     <video controls loop muted playsinline preload="metadata" width="100%"
            poster="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-sft-vs-rl.en.jpg">
       <source src="https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-4b-sft-vs-rl.en.mp4" type="video/mp4">
       Your browser does not support the video tag.
     </video>
   </div>

*左为 SFT，右为 RL。LIBERO-Goal 任务 0，初态 41。左右按关键帧并排展示，未按实际耗时同步。*

*¹ 版本说明：终评模型来自按固定顺序放行轨迹组的训练版本。另一次* `RLinf 原生调度测试 <https://github.com/RLinf/RLinf/commit/806a80a57902ef9cd1a00e63d84a02912c6a96b3>`__ *连续完成三次权重更新与采样。面向 RLinf-Hub 的配方草稿改用了公开启动入口，尚未用该入口复现上述终评结果。*

4. 扩展到 27B：用大显存容纳长轨迹，用调度控制峰值
-------------------------------------------------

4B 的端到端流程跑通后，我们把规划器扩大到 27B。参数规模增长近 7 倍，同一台服务器还能保留机器人操作过程中的完整视觉历史吗？

我们将单节点 8 卡调整为 **6+1+1** 布局：6 张卡用于 FSDP2 训练，1 张卡用于 SGLang 采样，1 张卡用于 SAM3 视觉分割。为了比较不同调度策略的显存峰值，我们在其中的 6 张训练卡上回放同一批多模态轨迹。

**每张卡分到的轨迹一样多，显存负载却相差很大。** 这批数据有 6 组，每组 4 条轨迹。按组分配时，超过 31,000 个 token 的四条轨迹全落在 GPU 5（rank 3）上。第一条轨迹反向计算后，梯度仍然驻留在显存中。GPU 5 在处理第二条轨迹（34,061 个 token）时，计算策略熵所需的显存超过了剩余容量。

**按轨迹长度做负载均衡。** 先在原始组内计算 GRPO 优势，保留每条轨迹的训练权重，再按长度从大到小分配给六张卡。四条最长的轨迹由四张不同的卡在首轮处理，此时还没有上一轮累积的梯度。后续各轮交替改变分配方向，让较短的轨迹与已经驻留的梯度共存。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/fast_rua/fast-rua-27b-balance.en.png
   :alt: 重排前 GPU 5 集中处理四条长轨迹；重排后 GPU 2–5 各在首轮处理一条长轨迹
   :align: center
   :width: 100%

   *图 3｜同一批轨迹的两种排布。每行对应一张训练卡，每列对应一轮微批。左图的最后两轮为原计划、未实际运行，右图为实际完成的回放。*

**仅调整排布就解决了这批轨迹的 OOM。** 在保留策略熵计算和梯度累积的条件下，六张卡完成了全部 24 条轨迹、471,749 个 token 的前反向计算。

**按需计算策略熵。** `RLinf PR #2149 <https://github.com/RLinf/RLinf/pull/2149>`__ 提出一项独立的 MA-FSDP 优化：训练不使用熵正则、也不记录熵指标时，跳过熵计算和结果填充，省去随序列长度和词表大小增长的中间张量。上面的 27B 回放保留了熵计算。

MI325X 的大显存为最长的一次交互提供了空间，调度策略则让它避开梯度累积后的显存高峰。4B 已完成从采样、权重更新到独立评测的全流程；27B 的结果覆盖固定批次的前向与反向计算，尚未包含优化器更新和新权重采样。

5. 总结与展望：从教师示范到自主决策
-----------------------------------

这套配方聚焦 Fast-RUA 的第二阶段训练（Stage 2）：从监督微调（SFT）模型出发，让规划器在仿真中通过试错改进决策。回到开头的抽屉任务，下一步有两个问题值得探索。

**Stage 1：教师示范如何影响后续学习？** 本次直接采用官方 SFT 权重。未来可以从教师轨迹蒸馏入手，让规划器既看到一次成功的抓取，也看到抓空后如何检查夹爪、重新定位。这样的示范能否让小模型在后续强化学习中更快学会从失误中恢复？

**面向部署：机器人什么时候值得再看一眼？** 抓住把手后，多看一眼可能让规划器及时发现夹爪打滑，也可能只是重复确认。把感知和推理的时间成本纳入训练与评测，目标是让机器人在相同的实际操作时间内，首次尝试就能完成更多任务。

6. Fast-RUA-4B 训练配方
------------------------------------

这份 `RLinf-Hub 配方草稿 <https://github.com/RLinf/RLinf-Hub/pull/26>`__\ 已通过离线测试，公开启动入口仍需端到端验证。

参考文献
--------

1. `Fast-RUA: Post-Training a Real-Time Robot-Use Agent <https://arxiv.org/abs/2612.06021>`__. arXiv:2612.06021, 2026. `官方代码 <https://github.com/roboterax/Fast-RUA>`__
2. RLinf. `4B 训练版本 <https://github.com/RLinf/RLinf/tree/806a80a57902ef9cd1a00e63d84a02912c6a96b3>`__\ 与 `27B 回放版本 <https://github.com/RLinf/RLinf/tree/30dfd04063344ffae36e1fca9fe69ae3400df878>`__.
3. RLinf. 多模态 Session Server 与输入对齐. PR `#2094 <https://github.com/RLinf/RLinf/pull/2094>`__\ 、\ `#2106 <https://github.com/RLinf/RLinf/pull/2106>`__\ 、\ `#1891 <https://github.com/RLinf/RLinf/pull/1891>`__.
4. RLinf. ROCm 上的 Qwen-VL 视觉分块投影优化. PR `#2126 <https://github.com/RLinf/RLinf/pull/2126>`__.
5. RLinf. 变长批次处理与优势计算. PR `#2125 <https://github.com/RLinf/RLinf/pull/2125>`__.
6. RLinf. MA-FSDP 长轨迹优先调度. PR `#2148 <https://github.com/RLinf/RLinf/pull/2148>`__.
7. RLinf. MA-FSDP 按需计算策略熵. PR `#2149 <https://github.com/RLinf/RLinf/pull/2149>`__.
