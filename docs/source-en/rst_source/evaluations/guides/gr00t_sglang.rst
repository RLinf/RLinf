GR00T N1.5 SGLang Evaluation
============================

Evaluate an RLinf GR00T N1.5 checkpoint on LIBERO with the model served by SGLang instead of the HuggingFace rollout. Use it for inference-only evaluation, for example of `RLinf-Gr00t-SFT-Spatial <https://huggingface.co/RLinf/RLinf-Gr00t-SFT-Spatial>`_.

How It Works
----------------------------------------

Each rollout worker launches one SGLang server on its GPU. At every step the rollout worker sends the camera images, robot state, and task instructions of all its environments to the server in one request. The server does all model-side processing, including un-normalizing the actions with the checkpoint's statistics, and returns actions that the simulator runs directly.

Installation
----------------------------------------

Install the LIBERO environment and SGLang with its ``diffusion`` extra:

.. code-block:: bash

   bash requirements/install.sh embodied --model sglang --env libero
   source .venv/bin/activate

Then install, into the same environment, an SGLang 0.5.19 source checkout that contains the GR00T N1.5 pipeline.

Run LIBERO-Spatial
----------------------------------------

Download the checkpoint:

.. code-block:: bash

   hf download RLinf/RLinf-Gr00t-SFT-Spatial --local-dir /path/to/RLinf-Gr00t-SFT-Spatial

Point ``evaluations/libero/libero_spatial_gr00t_eval_sglang.yaml`` at it:

.. code-block:: yaml

   rollout:
     model:
       model_path: /path/to/RLinf-Gr00t-SFT-Spatial

Then run:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_gr00t_eval_sglang

The config runs 100 environments in parallel, 5 episodes each, which covers the 10 LIBERO-Spatial tasks with 50 trials each. The success rate is printed at the end, and logs are written to ``logs/<timestamp>-<config>/eval_embodiment.log``.

To compare with the HuggingFace rollout, run the config with the same environment settings in the GR00T environment from :doc:`GR00T <../../examples/embodied/gr00t>`:

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_gr00t_eval_hf

Key Configuration
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Field
     - Description
   * - ``rollout.model.model_path``
     - RLinf GR00T N1.5 checkpoint directory.
   * - ``env.eval.total_num_envs``
     - Number of environments that run in parallel; adjust to GPU count and memory.

Check the Results
----------------------------------------

Check ``eval_embodiment.log`` for these lines, in order:

1. ``Launching sglang server (server_type=embodied) ...``
2. ``sglang server ready at http://...``
3. The summary: ``success_once``, ``success_at_end``, and ``num_trajectories``.

For how LIBERO counts trajectories, see :ref:`libero-eval-config`.

FAQ
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Symptom
     - Fix
   * - ``sglang version ... is not supported``
     - RLinf supports SGLang up to 0.5.19. A source checkout without git tags reports ``0.0.0.devN``; install from a checkout that has the release tag.
   * - The server does not pick the GR00T pipeline
     - Keep ``pipeline_class_name: GR00TN15Pipeline`` in the config and check that ``model_path`` points at the checkpoint directory that holds ``config.json``.
   * - LIBERO rendering errors
     - ``run_eval.sh`` renders with EGL by default; on hosts without EGL, set ``MUJOCO_GL=osmesa`` and ``PYOPENGL_PLATFORM=osmesa``.
