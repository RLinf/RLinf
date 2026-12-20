Supported Models
================

Eval configs compose model presets from ``examples/embodiment/config/model/`` via ``defaults`` and override fields such as ``rollout.model.model_path``. Models with ready-to-run configs under ``evaluations/``:

.. list-table::
   :header-rows: 1
   :widths: 22 16 62

   * - Model
     - ``model_type``
     - Example configs
   * - π₀ / π₀.₅ (OpenPI)
     - ``openpi``
     - ``libero_spatial_openpi_pi05_eval``, ``libero_10_apxinf_pi05_eval`` (ApxInf), ``behavior_openpi_pi05_eval``, ``robolab_pi05_droid_jointpos``, ``robotwin_adjust_bottle_openpi_eval``, ``realworld_pnp_eval``, etc.
   * - OpenVLA-OFT
     - ``openvla_oft``
     - ``libero_10_openvlaoft_eval``, ``robotwin_place_empty_cup_openvlaoft_eval``, ``maniskill_ood_openvlaoft_eval``, etc.
   * - StarVLA
     - ``starvla``
     - ``libero_spatial_starvla_eval``
   * - DreamZero
     - ``dreamzero``
     - ``libero_spatial_dreamzero_eval``, ``libero_spatial_dreamzero_eval_sglang``, ``realworld_pnp_eval_dreamzero``
   * - Psi0
     - ``psi0``
     - ``simple_psi0_eval``
   * - Evo-1
     - ``evo1``
     - ``libero_spatial_evo1_eval``
   * - FastWAM
     - ``fastwam``
     - ``libero_spatial_fastwam_eval``, ``libero_object_fastwam_eval``, ``libero_goal_fastwam_eval``, ``libero_10_fastwam_eval``
   * - Cosmos3
     - ``cosmos3``
     - ``libero_spatial_cosmos3_edge_eval_sglang``, ``libero_spatial_cosmos3_nano_eval_sglang``, ``libero_spatial_cosmos3_nano_eval_hf``
   * - FLUX 3 Action
     - ``flux3_action``
     - ``libero_spatial_flux3_action_eval_hf``
   * - MolmoAct2
     - ``molmoact2``
     - ``libero_spatial_molmoact2_eval``, ``libero_object_molmoact2_eval``, ``libero_goal_molmoact2_eval``, ``libero_10_molmoact2_eval``
   * - LingbotVLA 1.0
     - ``lingbotvla``
     - ``robotwin_click_bell_lingbotvla_eval``, ``robotwin_place_shoe_lingbotvla_eval``
   * - LingbotVLA 2.0
     - ``lingbotvlav2``
     - ``robotwin_click_bell_lingbotvlav2_eval``, ``robotwin_click_bell_lingbotvlav2_sft_eval``
   * - π₀-FAST (LeRobot)
     - ``pi0_fast``
     - ``libero_10_pi0_fast_eval``
   * - OpenWAM
     - ``openwam``
     - ``libero_spatial_openwam_eval``, ``libero_object_openwam_eval``, ``libero_goal_openwam_eval``, ``libero_10_openwam_eval``

FLUX 3 Action Requirements
--------------------------

FLUX 3 Action evaluation supports NVIDIA GPUs with Hugging Face rollout. The installer selects Python 3.12 by default and pins ``black-forest-labs/flux-action`` to commit ``9dfd562a51a7d6f47be732bbbdd33260ae3fe786``:

.. code-block:: bash

   rlinf install embodied --model flux3_action --env libero

Set ``rollout.model.model_path`` in ``evaluations/libero/libero_spatial_flux3_action_eval_hf.yaml`` to a native, unquantized ``JointSingleSeq`` policy directory or Hugging Face repo ID. The checkpoint must already match LIBERO's end-effector action semantics and the configured rotation and gripper layout. If the available checkpoint uses DROID or SO-101 joint commands, first fine-tune it on the target embodiment with :doc:`../../extending/new_model_sft`; do not truncate action channels to make the dimensions match.

Model weights and datasets are not distributed with RLinf. The upstream code, weights, and datasets have separate licenses; review each one before downloading or using the assets.

Rollout Backends
----------------

Evaluation supports four rollout backends selected by ``rollout.rollout_backend``:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Backend
     - Usage
   * - ``huggingface``
     - Default in-process PyTorch rollout used by most embodied evaluation configs.
   * - ``sglang``
     - Standalone SGLang embodied server group for world-action models such as Cosmos3 (:doc:`../guides/cosmos3_sglang`) and DreamZero (:doc:`../guides/dreamzero_sglang`).
   * - ``apxinf``
     - In-process Rust/CUDA inference backend for low-latency OpenPI π₀.₅ evaluation (``libero_10_apxinf_pi05_eval``; see :doc:`../../guides/apxinf`).
   * - ``phyai``
     - Accelerated PhyAI rollout engine for OpenPI π₀.₅ on LIBERO (install with ``--engine phyai``; see :doc:`../../guides/rollout-engines/phyai`).

Model Path
----------

Set ``rollout.model.model_path`` in YAML or on the command line to either a local model directory or a Hugging Face ``owner/repo`` ID (downloaded into your local Hugging Face cache automatically on first run). For ``.pt`` checkpoints from RL or SFT training, also set ``runner.ckpt_path``.

Standalone Eval Scripts
-----------------------

Some models also ship protocol-specific standalone scripts under ``toolkits/standalone_eval_scripts/``. Those scripts do not use RLinf's parallel environment workers; prefer ``rlinf eval`` whenever available.
