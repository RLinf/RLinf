OpenPI
======

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 40%

   OpenPI π₀ / π₀.₅ vision-language-action models.

RLinf provides a native PyTorch OpenPI implementation numerically aligned with the official JAX reference, covering **full-parameter SFT**, **online RL (PPO / GRPO)**, and **visual short-memory conditioning**.

Choose a guide by training stage:

.. grid:: 1 3 3 3
   :gutter: 3

   .. grid-item-card:: OpenPI SFT
      :link: sft_openpi
      :link-type: doc

      Full-parameter SFT for π₀ / π₀.₅ on LIBERO, BEHAVIOR-1K, RoboTwin, and custom LeRobot datasets (FP32 conversion, JAX-alignment checklist, EMA).

   .. grid-item-card:: OpenPI RL
      :link: pi0
      :link-type: doc

      Fine-tune π₀ / π₀.₅ with Flow-SDE or Flow-Noise PPO / GRPO across LIBERO, ManiSkill, MetaWorld, and CALVIN.

   .. grid-item-card:: OpenPI Visual Short Memory
      :link: pi0/short_memory
      :link-type: doc

      Condition OpenPI π₀.₅ on multi-frame camera history for LIBERO-Mem SFT and evaluation.

For end-to-end real-robot workflows (teleoperation → SFT → deployment), see :doc:`Dual ARX X5 π₀.₅ <arx5>`, :doc:`Franka π₀ <franka_pi0_sft_deploy>`, :doc:`Dual Franka π₀.₅ <dual_franka_openpi_pytorch>`, :doc:`Dual YAM π₀.₅ <yam_openpi>`, :doc:`SO-101 π₀.₅ <so101>`, and :doc:`UR5e π₀.₅ <ur5e>`. For offline RL with Classifier-Free Guidance (``openpi.task: cfg``), see :doc:`RECAP <recap>` and :doc:`STEAM <steam>`.

.. toctree::
   :hidden:
   :maxdepth: 1

   OpenPI SFT <sft_openpi>
   OpenPI RL <pi0>
   OpenPI Visual Short Memory <pi0/short_memory>
