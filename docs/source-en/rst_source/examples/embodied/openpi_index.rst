OpenPI
======

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 40%

   OpenPI π₀ / π₀.₅ vision-language-action models.

RLinf provides a native PyTorch OpenPI implementation (``model_type: openpi``) numerically aligned with the official JAX reference, covering **full-parameter SFT**, **online RL (PPO / GRPO)**, and **visual short-memory conditioning**.

Choose a guide by training stage:

.. grid:: 1 3 3 3
   :gutter: 3

   .. grid-item-card:: SFT
      :link: sft_openpi
      :link-type: doc

      Full-parameter SFT for π₀ / π₀.₅ on LIBERO, BEHAVIOR-1K, RoboTwin, and custom LeRobot datasets (FP32 conversion, JAX-alignment checklist, EMA).

   .. grid-item-card:: RL (PPO / GRPO)
      :link: pi0
      :link-type: doc

      Fine-tune π₀ / π₀.₅ with Flow-SDE or Flow-Noise PPO / GRPO across LIBERO, ManiSkill, MetaWorld, and CALVIN.

   .. grid-item-card:: Visual Short Memory
      :link: pi0/short_memory
      :link-type: doc

      Condition OpenPI π₀.₅ on multi-frame camera history for LIBERO-Mem SFT and evaluation.

.. list-table:: OpenPI Documentation Map: Which Guide Should I Read?
   :header-rows: 1
   :widths: 32 68

   * - Use case
     - Guide
   * - General π₀ / π₀.₅ SFT (LIBERO / BEHAVIOR-1K / RoboTwin / Custom LeRobot)
     - :doc:`OpenPI SFT <sft_openpi>` (FP32 weight conversion, norm stats, JAX-alignment checklist, ``sft_to_openpi`` export)
   * - Real-robot end-to-end (teleop → SFT → deploy)
     - :doc:`Franka π₀ <franka_pi0_sft_deploy>` · :doc:`Dual Franka π₀.₅ <dual_franka_openpi_pytorch>` · :doc:`Dual YAM π₀.₅ <yam_openpi>` · :doc:`SO-101 π₀.₅ <so101>`
   * - Online RL after SFT (PPO / GRPO)
     - :doc:`OpenPI RL <pi0>`
   * - Visual history conditioning (Visual Short Memory)
     - :doc:`OpenPI Visual Short Memory <pi0/short_memory>`
   * - Generic FSDP / Megatron checkpoint conversion (``.distcp`` / ``.pt`` → ``safetensors``)
     - :doc:`Checkpoint conversion <../../guides/convertor>`

.. toctree::
   :hidden:
   :maxdepth: 1

   SFT <sft_openpi>
   RL (PPO / GRPO) <pi0>
   Visual Short Memory <pi0/short_memory>
