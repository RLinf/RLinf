Diffusion-NFT
=============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/wan.png
   :align: center
   :width: 45%

   SD3 and Wan2.2 generation models trained with Diffusion-NFT.

Train diffusion and flow-matching models with Diffusion-NFT across visual generation and embodied robot control: fine-tune SD3 or Wan2.2 with OCR rewards for text rendering in images and videos, or train Cosmos3-Edge on LIBERO-Spatial with episode success rewards using SGLang or Hugging Face rollout (:ref:`Cosmos3-Edge on LIBERO-Spatial <diffusion-nft-cosmos3>`).

Overview
--------

Select the output type and matching recipe for your model. For the objective
and derivation, see the
`DiffusionNFT paper <https://arxiv.org/abs/2509.16117>`_ and
`official code <https://github.com/NVlabs/DiffusionNFT>`_.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Models
      :text-align: center

      SD3 / Wan2.2 / Cosmos3-Edge

   .. grid-item-card:: Algorithm
      :text-align: center

      Diffusion-NFT

   .. grid-item-card:: Output
      :text-align: center

      Image / Video / Robot Actions

   .. grid-item-card:: Hardware
      :text-align: center

      SD3.5: 1–8 GPUs; Wan2.2: 4–8× 80 GB GPUs; Cosmos3-Edge: 4× 80 GB GPUs

| **You'll do:** select a recipe → launch Diffusion-NFT training → inspect OCR or episode-success rewards and rollout outputs.
| **Prerequisites:** :doc:`Shared video-model setup <video_models>` (SD3.5: 1–8 GPUs; Wan2.2: 4–8× 80 GB GPUs) or :doc:`Cosmos3 SFT & asset setup <embodied/sft_cosmos3>` (Cosmos3-Edge: 4× 80 GB GPUs).

Tasks
~~~~~

The configs cover image OCR, frame-aware video OCR, and LIBERO-Spatial embodied policy training.

.. list-table::
   :header-rows: 1
   :widths: 22 34 18 26

   * - Model
     - Config
     - Output
     - Reward granularity
   * - SD3
     - ``sd3_nft_ocr``
     - Image
     - One OCR score per image
   * - Wan2.2 TI2V 5B
     - ``wan22_ti2v_5b_nft_ocr``
     - Single frame
     - One OCR score per image
   * - Wan2.2 TI2V 5B
     - ``wan22_ti2v_5b_nft_video_ocr``
     - Video
     - OCR scores over video frames
   * - Cosmos3-Edge
     - ``libero_spatial_nft_cosmos3_edge_sglang``
     - 16-step action chunk
     - LIBERO-Spatial episode success (SGLang rollout backend)
   * - Cosmos3-Edge
     - ``libero_spatial_nft_cosmos3_edge_hf``
     - 16-step action chunk
     - LIBERO-Spatial episode success (Hugging Face rollout backend)

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

Each rollout scores generated images or videos for visual models, or multi-step robot trajectories in LIBERO-Spatial for Cosmos3-Edge.

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - Value
     - SD3 / Wan2.2 (OCR)
     - Cosmos3-Edge (LIBERO-Spatial)
   * - Observation
     - Text prompt containing quoted target text.
     - Workspace and wrist RGB views, robot proprioception, and task instruction.
   * - Action
     - Generated image or video.
     - 16-step relative robot action chunks executed over a 256-step rollout segment.
   * - Reward
     - Image OCR similarity or frame-aware video OCR scores.
     - Sparse episode-completion reward from the LIBERO-Spatial simulator.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``rlinf install`` and run
``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt
images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__.
See :doc:`video_models` for full shared setup notes.

.. tab-set::

   .. tab-item:: SD3.5 Medium (Image OCR)

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model diffusion && source .venv/bin/activate

      **2. Download**

      Accept the SD3.5 Medium access terms on Hugging Face first, then download the checkpoint and OCR prompts:

      .. code-block:: bash

         hf download stabilityai/stable-diffusion-3.5-medium --local-dir ./stable-diffusion-3.5-medium
         mkdir -p ./ocr_data
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/train.txt -o ./ocr_data/train.txt
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/test.txt -o ./ocr_data/test.txt

      **3. Launch**

      Set ``actor.model.model_path``, ``env.train.dataset.path``, and ``env.eval.dataset.path`` in ``examples/diffusion/config/sd3_nft_ocr.yaml`` (check ``cluster.num_nodes``, ``cluster.component_placement``, and batch settings against your hardware), then launch:

      .. code-block:: bash

         rlinf train sd3_nft_ocr

   .. tab-item:: Wan2.2 TI2V 5B (Image / Video OCR)

      **1. Install**

      Wan NFT recipes use GPU OCR (``--paddle-gpu``):

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model diffusion --paddle-gpu && source .venv/bin/activate

      **2. Download**

      .. code-block:: bash

         hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir ./Wan2.2-TI2V-5B-Diffusers
         mkdir -p ./ocr_data
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/train.txt -o ./ocr_data/train.txt
         curl -L https://raw.githubusercontent.com/NVlabs/DiffusionNFT/main/dataset/ocr/test.txt -o ./ocr_data/test.txt

      **3. Launch**

      Set ``actor.model.model_path``, ``env.train.dataset.path``, and ``env.eval.dataset.path`` in ``examples/diffusion/config/wan22_ti2v_5b_nft_ocr.yaml`` (single-frame) or ``examples/diffusion/config/wan22_ti2v_5b_nft_video_ocr.yaml`` (video), then launch:

      .. code-block:: bash

         # Single-frame image OCR
         rlinf train wan22_ti2v_5b_nft_ocr
         # Video OCR
         rlinf train wan22_ti2v_5b_nft_video_ocr

The launcher generates candidates, scores them with OCR, updates LoRA
parameters, and writes logs under ``logs/<timestamp>-<config>/``.

Set ``runner.resume_dir`` to a ``checkpoints/global_step_N`` directory to
resume NFT training, including off-policy EMA rollout weights. If an older
checkpoint lacks EMA weights, the actor logs a warning and initializes EMA from
the restored actor weights; this fallback is not an exact resume.

Configure the NFT Update
------------------------

The checked-in recipes combine grouped reward normalization with an NFT update
in diffusion velocity space:

1. For each prompt, generate ``group_size`` candidates and compute relative
   advantages. Image recipes use standard GRPO normalization within each prompt
   group. The video recipe normalizes frame/chunk rewards over the whole video
   group.
2. Sample a denoising step and reconstruct the current noisy state
   (``nft_xcur_source: resample``). The rollout/reference model supplies the old
   velocity prediction and the trainable model predicts the updated velocity.
3. Compute the velocity difference between the trainable and reference models,
   then form positive and negative perturbed candidates scaled by ``nft_beta``.
4. Convert both candidates to the configured target space. The provided configs
   use ``nft_target_space: x0`` and compare the predicted clean sample against
   the rollout target using weighted squared-error energies for the positive and
   negative candidates.
5. Map the relative advantage into ``[0, 1]`` and minimize the configured NFT
   objective. Better candidates emphasize the positive energy; worse candidates
   emphasize the negative energy. ``nft_clip_ratio`` can limit the update
   relative to the old velocity.

``nft_tau`` controls the rollout/reference weights. A scalar ``1.0`` is
on-policy. A schedule ``[start_tau, end_tau, start_step, end_step]`` linearly
anneals the EMA update; for example, ``[1.0, 0.01, 0, 70]`` transitions from the
current policy to a slowly updated reference over the first 70 updates.

.. list-table:: Important Diffusion-NFT options
   :header-rows: 1
   :widths: 28 24 48

   * - Option
     - Current recipes
     - Effect
   * - ``algorithm.group_size``
     - ``24`` (SD3, Wan2.2 image), ``8`` (Wan2.2 video, Cosmos3-Edge)
     - Number of candidates compared for each prompt or task reset.
   * - ``nft_beta``
     - ``0.1`` (OCR), ``1.0`` (Cosmos3-Edge)
     - Scale of the positive/negative velocity perturbation.
   * - ``nft_target_space``
     - ``x0``
     - Space in which candidate prediction errors are measured.
   * - ``nft_weight_mode``
     - ``adaptive``
     - Normalizes energy using the detached mean absolute prediction error.
   * - ``nft_clip_ratio``
     - ``0.1`` (Wan2.2, Cosmos3-Edge)
     - Bounds the velocity update relative to the rollout/reference velocity.
   * - ``nft_tau``
     - Annealing schedule (OCR), ``0.5`` (Cosmos3-Edge)
     - Controls how quickly rollout/reference weights follow the actor.
   * - ``actor.model.*.use_lora`` / ``is_lora``
     - ``True`` (SD3/Wan2.2), ``false`` (Cosmos3-Edge)
     - Trains LoRA adapters for SD3/Wan2.2 or full action-policy parameters for Cosmos3-Edge.

Expected Results
----------------

.. figure:: https://github.com/user-attachments/assets/6161b286-8df9-41c3-945e-cf30ffd9f185
   :align: center
   :width: 92%

   Reference ``env/avg`` reward curves for SD3 image OCR, Wan2.2 image OCR,
   and Wan2.2 video OCR training.

In the reference runs above, all three recipes improve from a low initial OCR
reward toward approximately ``0.8``. Wan2.2 image and video runs rise more
quickly, while the SD3 run reaches a similar range later. Treat this figure as a
training-shape reference rather than a guaranteed final score: seed, prompts,
model checkpoint, GPU count, dependency versions, and evaluation settings can
change both speed and final reward.

A healthy run should show improving ``env/avg`` together with bounded NFT update
statistics. Inspect generated samples as well as scalar reward—OCR can verify
text matching, but it does not by itself measure visual quality or temporal
consistency.

.. list-table:: Metrics to monitor
   :header-rows: 1
   :widths: 28 72

   * - Metric
     - Interpretation
   * - ``env/avg``
     - Reward selected by ``reward.key``; the primary task metric in these examples.
   * - ``actor/nft_loss``
     - Optimized NFT objective. Interpret it together with reward, not as a standalone quality score.
   * - ``actor/nft_tau``
     - Current rollout/reference EMA coefficient after schedule interpolation.
   * - ``actor/delta_v_norm``
     - Magnitude of the velocity update relative to the rollout/reference prediction.
   * - ``actor/clip_frac`` / ``actor/clip_loss_frac``
     - Fraction of updates affected by NFT clipping; sustained saturation suggests an overly aggressive update.
   * - ``actor/E_pos_mean`` / ``actor/E_neg_mean``
     - Positive and negative candidate energies used to build the NFT objective.

Open TensorBoard on the generated log directory. If media saving is enabled in
``env.*.video_cfg``, generated samples are written under ``video_base_dir``.

.. code:: bash

   tensorboard --host 0.0.0.0 --logdir logs/

For scalar definitions and logger layout, see
:doc:`Training Metrics </rst_source/reference/metrics>`.

Cosmos3-Super with PhyAI rollout
--------------------------------

Use ``libero_spatial_nft_cosmos3_super_phyai`` to train the four GEN attention projections in each layer with native LoRA (rank 16, alpha 32). Four FSDP2 actor ranks share their devices with one PhyAI rollout replica on logical device 0. Each rollout uses 30 denoising steps for a chunk of 16 actions. The actor replays the video and action endpoints and sends the updated adapter to PhyAI before the next rollout.

In the Cosmos3 LIBERO environment, install a PhyAI revision that implements ``cosmos3_policy`` stochastic rollout and GEN LoRA weight updates. Set ``COSMOS3_SUPER_MODEL_PATH`` to an action-enabled Super checkpoint with Diffusers transformer shards and a text tokenizer, ``WAN_VAE_PATH`` to the Wan VAE weights, and ``COSMOS_FRAMEWORK_PATH`` to the cosmos-framework checkout containing the LIBERO normalization statistics.

.. code-block:: bash

   rlinf train libero_spatial_nft_cosmos3_super_phyai \
     actor.model.lora_path=./checkpoints/cosmos3-super/adapter_weights.pt

Omit ``actor.model.lora_path`` to initialize a new adapter.

.. _diffusion-nft-cosmos3:

Cosmos3-Edge on LIBERO-Spatial
------------------------------

Train a Cosmos3-Edge SFT policy on LIBERO-Spatial with Diffusion-NFT using ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml`` or ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_hf.yaml``. Diffusion-NFT supports both the **SGLang** and **Hugging Face** rollout backends with matching convergence and higher rollout throughput under SGLang (see Results below).

.. _cosmos3-sglang-install:

Setup and Run
~~~~~~~~~~~~~

Start from an exported Cosmos3-Edge SFT ``model_diffusers`` directory (see :ref:`Export Checkpoint <cosmos3-checkpoint-conversion>` in :doc:`Cosmos3 SFT <embodied/sft_cosmos3>`) and ``Wan2.2_VAE.pth``.

Running ``rlinf install`` clones the validated NVIDIA/cosmos-framework revision (including the action statistics file ``libero_native_frame_wise_relative_rot6d.json``) into ``.venv-sglang/cosmos-framework``. Export ``COSMOS_FRAMEWORK_PATH`` or ``SGLANG_COSMOS3_PATH`` before installation to reuse local checkouts.

.. tab-set::

   .. tab-item:: SGLang Rollout

      **1. Install**

      Install LIBERO, SGLang 0.5.19 with Cosmos3 action rollout, and ``cosmos-framework`` into ``.venv-sglang``:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         unset PYTHONPATH
         rlinf install embodied --model cosmos3 --env libero --engine sglang --venv .venv-sglang && source .venv-sglang/bin/activate

      **2. Launch**

      Update the local paths in ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_sglang.yaml``:

      .. code-block:: yaml

         actor:
           model:
             model_path: ./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
             action_stats_path: ./.venv-sglang/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

      Run Diffusion-NFT on 4× NVIDIA A800 / A100 80 GB GPUs (collocated on ``0-3``; logs and checkpoints save under ``logs/<timestamp>-libero_spatial_nft_cosmos3_edge_sglang/``):

      .. code-block:: bash

         rlinf train libero_spatial_nft_cosmos3_edge_sglang --venv .venv-sglang

      RLinf launches one SGLang server per rollout GPU during startup and shuts them down when training finishes.

   .. tab-item:: Hugging Face Rollout

      **1. Activate Environment**

      Reuse ``.venv`` created in :doc:`Cosmos3 SFT <embodied/sft_cosmos3>`:

      .. code-block:: bash

         source .venv/bin/activate

      **2. Launch**

      Update the local paths in ``examples/embodiment/config/libero_spatial_nft_cosmos3_edge_hf.yaml``:

      .. code-block:: yaml

         actor:
           model:
             model_path: ./assets/cosmos3-edge-policy-liberoall-10k/model_diffusers
             wan_vae_path: ./assets/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
             action_stats_path: ./.venv/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json

      Run Diffusion-NFT with the Hugging Face rollout backend (logs and checkpoints save under ``logs/<timestamp>-libero_spatial_nft_cosmos3_edge_hf/``):

      .. code-block:: bash

         rlinf train libero_spatial_nft_cosmos3_edge_hf

.. dropdown:: Key Settings and Checkpoint Export

   Common settings for Cosmos3-Edge Diffusion-NFT:

   .. list-table::
      :header-rows: 1
      :widths: 38 62

      * - Field
        - Meaning
      * - ``actor.model.checkpoint_format``
        - Set to ``diffusers`` so RL loads the exported ``model_diffusers`` directory with trained action heads.
      * - ``actor.optim.use_fp32_master_params`` / ``algorithm.nft_ema_fp32``
        - Keep both ``true`` so ``lr: 1.0e-6`` updates and EMA weights accumulate in FP32 while compute stays BF16.
      * - ``weight_syncer/patch_syncer``
        - Enables incremental weight sync; requires ``tp_size: 1`` and ``dit_cpu_offload: false`` (remove from ``defaults`` for full sync when ``tp_size > 1``).
      * - ``rollout.enable_offload`` / ``actor.enable_offload``
        - Enable both if collocated GPUs hit memory limits between rollout and actor phases.
      * - ``session_server.http_max_retries``
        - Keep ``0`` during RL training so rollouts do not resample on retry.

   After training finishes, export the lagged NFT EMA weights (``nft_rollout_state.pt``) or actor online weights (``full_weights.pt``) to a ``model_diffusers`` directory for evaluation (omit ``--use-ema-weights`` for both):

   .. code-block:: bash

      python -m toolkits.cosmos3.convert_checkpoint \
        --src ./logs/<timestamp>-libero_spatial_nft_cosmos3_edge_sglang/libero_spatial_nft_cosmos3_edge_sglang/checkpoints/global_step_50/actor/nft_rollout_state.pt \
        --base-model-path ./assets/Cosmos3-Edge \
        --out ./assets/cosmos3-edge-nft-step50

Results
~~~~~~~

Verified on 4× NVIDIA A800 80 GB GPUs (64 parallel environments, 4 rollout epochs, 256 trajectories per step, ``group_size: 8``, micro batch 16, global batch 1024, ``lr: 1.0e-6``, FP32 master weights and FP32 EMA enabled). The **SGLang rollout backend** matches the convergence of the Hugging Face rollout backend while cutting 50-step wall-clock time from **9.59 hours** to **6.19 hours** (**1.71×** rollout throughput, **1.55×** end-to-end step throughput):

.. list-table::
   :header-rows: 1
   :widths: 36 18 18 28

   * - Metric
     - Initial / Step 1
     - Step 50
     - Mean (Steps 41–50)
   * - Training rollout ``env/success_once``
     - 79.30%
     - 96.48%
     - 95.82%
   * - Training rollout ``env/return``
     - 3.9648
     - 4.8242
     - 4.7910
   * - Held-out LIBERO-Spatial ``eval/success_once`` (500 trajectories)
     - 83.4% (SFT)
     - **98.0%** (NFT EMA)
     - —

The curves below compare the SGLang and Hugging Face rollout backends with both FP32 options enabled alongside two SGLang ablations that disable FP32 master weights or FP32 EMA. Faint lines show raw step values; bold lines show a trailing 5-step mean.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_step_success.png
   :width: 100%
   :align: center
   :alt: Cosmos3-Edge Diffusion-NFT training success rate versus step for SGLang, Hugging Face, and two FP32 ablations.

   Training rollout success rate versus step (first 50 steps). SGLang matches Hugging Face convergence when both FP32 options are enabled.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/cosmos3/nft_50step_time_success.png
   :width: 100%
   :align: center
   :alt: Cosmos3-Edge Diffusion-NFT training success rate versus elapsed time for SGLang, Hugging Face, and two FP32 ablations.

   Training rollout success rate versus elapsed wall-clock time (6.19 hours for SGLang versus 9.59 hours for Hugging Face).

Troubleshooting
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Symptom
     - Fix
   * - Collocated 80 GB GPU hits OOM
     - Enable ``rollout.enable_offload: true`` and ``actor.enable_offload: true`` in the YAML.
   * - ``sglang version 0.0.0.dev... is not supported``
     - Reinstall ``.venv-sglang/sglang-cosmos3/python`` with ``SETUPTOOLS_SCM_PRETEND_VERSION=0.5.19 SGLANG_BUILD_RUST_EXTS=none uv pip install --no-deps --no-build-isolation -e .venv-sglang/sglang-cosmos3/python``.
   * - Weight sync fails with ``tp_size > 1``
     - Remove ``weight_syncer/patch_syncer`` from ``defaults`` to use full weight sync.
   * - Actions look wrong or success rate stays near zero
     - Verify ``action_normalization`` (``quantile_rot``), ``action_stats_path``, ``num_inference_steps``, ``num_frames``, and ``size`` match SFT.

Related Docs
~~~~~~~~~~~~

- :doc:`Cosmos3 SFT <embodied/sft_cosmos3>` — train the initial Cosmos3-Edge SFT checkpoint and export a ``model_diffusers`` directory.
- :doc:`Cosmos3 SGLang Evaluation <../evaluations/guides/cosmos3_sglang>` — run held-out 500-trajectory LIBERO-Spatial evaluation on exported ``model_diffusers`` directories.
- :doc:`Training Metrics <../reference/metrics>` — definitions for ``env/``, ``train/``, and ``time/`` scalars.
- :doc:`Worker Placement Strategy <../concepts/placement>` — adjust GPU allocation across actor, env, and rollout workers.
