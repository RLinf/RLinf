SFT 与模仿学习
==============

需要用监督微调或在线模仿学习为 VLA、WAM 或 VLM 冷启动时，从本节进入。如需对 π₀ 和 π₀.₅ 做全量微调，请参阅 :doc:`OpenPI 监督微调 <embodied/sft_openpi>`。完成 SFT 后，可继续查阅 :doc:`vla_wam_index` 或 :doc:`simulators_index` 用强化学习微调得到的 checkpoint。

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Cosmos3 监督微调
      :img-top: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3-architecture.png
      :img-alt: Cosmos3 架构
      :link: embodied/sft_cosmos3
      :link-type: doc

      在 NVIDIA Cosmos3-Edge 与 Cosmos3-Nano（OmniMoT）上训练 LIBERO 动作 policy SFT。

   .. grid-item-card:: DAgger
      :img-top: https://raw.githubusercontent.com/RLinf/misc/main/pic/dagger.jpg
      :img-alt: DAgger 模仿学习
      :link: embodied/dagger
      :link-type: doc

      结合专家重标注与 replay buffer 更新完成在线模仿学习。

   .. grid-item-card:: DreamZero 监督微调
      :img-top: https://dreamzero0.github.io/images/project_overview.png
      :img-alt: DreamZero 概览
      :link: embodied/sft_dreamzero
      :link-type: doc

      基于 WAN2.1 和 WAN2.2 主干的 DreamZero 全量与混合数据集 SFT。

   .. grid-item-card:: FastWAM
      :img-top: https://yuantianyuan01.github.io/FastWAM/static/images/teaser_main.png
      :img-alt: FastWAM 示意
      :link: embodied/sft_fastwam
      :link-type: doc

      在 LIBERO 上评测 FastWAM 并运行全参数 FSDP SFT。

   .. grid-item-card:: GR00T-N1.7 监督微调
      :img-top: https://raw.githubusercontent.com/RLinf/misc/main/pic/gr00t.png
      :img-alt: GR00T-N1.7
      :link: embodied/sft_gr00t
      :link-type: doc

      使用 LIBERO 示范数据全参数微调 GR00T-N1.7。

   .. grid-item-card:: LingbotVLA 2.0 监督微调
      :img-top: https://raw.githubusercontent.com/robbyant/lingbot-vla-v2/ecca77bb259b9592d5fc0eb2b4972d4a236ed2c8/assets/lingbot_vla2_framework.png
      :img-alt: LingbotVLA 2.0 SFT
      :link: embodied/sft_lingbotvlav2
      :link-type: doc

      从 Foundation Base 出发，在 RoboTwin 上做全参数 SFT。

   .. grid-item-card:: OpenWAM 监督微调
      :img-top: https://raw.githubusercontent.com/OpenWAM-Official/OpenWAM/main/assets/repo_images/teaser.jpg
      :img-alt: OpenWAM 概览
      :link: embodied/sft_openwam
      :link-type: doc

      在 LIBERO 上用视频与动作联合 loss 微调 OpenWAM，并导出 checkpoint 用于评测。

   .. grid-item-card:: Qwen-VL 监督微调
      :img-top: https://raw.githubusercontent.com/RLinf/misc/main/pic/release_0.2/qwen2_5_sft_vlm.png
      :img-alt: Qwen-VL 监督微调
      :link: embodied/sft_vlm
      :link-type: doc

      对 Qwen2.5-VL、Qwen3-VL 和 Qwen3-VL-MoE 做全量 SFT 与评估。

.. toctree::
   :hidden:
   :maxdepth: 2

   Cosmos3 <embodied/sft_cosmos3>
   DAgger <embodied/dagger>
   DreamZero <embodied/sft_dreamzero>
   FastWAM <embodied/sft_fastwam>
   GR00T-N1.7 <embodied/sft_gr00t>
   LingbotVLA 2.0 <embodied/sft_lingbotvlav2>
   OpenWAM <embodied/sft_openwam>
   Qwen-VL <embodied/sft_vlm>
