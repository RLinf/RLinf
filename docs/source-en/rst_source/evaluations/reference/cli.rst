CLI
===

Launch evaluations from the repository root with ``rlinf eval`` (see :doc:`../../reference/cli` for all ``rlinf`` subcommands). Supported call forms:

- **By recipe name:** ``rlinf eval <config_name> [hydra_overrides...]``
- **Explicit benchmark scope:** ``rlinf eval <benchmark>/<config_name> [hydra_overrides...]`` (or ``rlinf eval --benchmark <benchmark> <config_name>``)
- **Local YAML file:** ``rlinf eval path/to/config.yaml [hydra_overrides...]``
- **ManiSkill OOD batch mode:** ``bash evaluations/run_eval.sh mani-ood [config_name]`` (requires ``EVAL_NAME``, ``CKPT_PATH``, ``TOTAL_NUM_ENVS``, and ``EVAL_ROLLOUT_EPOCH``)

Launch by Recipe Name or Benchmark
----------------------------------

Pass any config name discovered under ``evaluations/<benchmark>/`` (run ``rlinf list --mode eval`` to see them all). ``rlinf eval`` detects ``.venv`` automatically (or pass ``--venv <dir>``):

.. code-block:: bash

   rlinf eval libero_spatial_openpi_pi05_eval
   rlinf eval robotwin_place_empty_cup_openvlaoft_eval
   rlinf eval behavior_openpi_pi05_eval
   rlinf eval robolab_pi05_droid_jointpos
   rlinf eval simple_psi0_eval

Scope explicitly with ``<benchmark>/<config_name>`` when disambiguating names across benchmarks:

.. code-block:: bash

   rlinf eval libero/libero_spatial_openpi_pi05_eval

Hydra Overrides and Dry Run
---------------------------

Pass Hydra key-value overrides after the recipe name to change model paths, checkpoints, or parallel scale without editing YAML files. Use ``--check`` to validate Hydra composition without starting Ray, or ``--dry-run`` to preview the resolved command:

.. code-block:: bash

   rlinf eval libero_spatial_openpi_pi05_eval \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT \
     env.eval.total_num_envs=128 \
     env.eval.max_steps_per_rollout_epoch=960 \
     runner.ckpt_path=./checkpoints/full_weights.pt

Supported Benchmark Subgroups
-----------------------------

``rlinf eval`` discovers configs under ``evaluations/<benchmark>/`` and applies each benchmark's runtime environment defaults automatically:

.. list-table::
   :header-rows: 1
   :widths: 36 24 40

   * - Config prefix
     - Inferred benchmark
     - Notes
   * - ``behavior_*`` / ``behavior-*``
     - ``behavior``
     - BEHAVIOR-1K
   * - ``bench2dex_*`` / ``bench2dex-*``
     - ``bench2dex``
     - Bench2Dex
   * - ``calvin_*`` / ``calvin-*``
     - ``calvin``
     - CALVIN (via config fallback)
   * - ``dexjoco_*`` / ``dexjoco-*``
     - ``dexjoco``
     - DexJoCo
   * - ``geniesim_*`` / ``geniesim-*``
     - ``geniesim``
     - GenieSim
   * - ``libero_*`` / ``libero-*``
     - ``libero``
     - Sets ``ROBOT_PLATFORM`` and ``LIBERO_TYPE``
   * - ``maniskill_*`` / ``maniskill-*``
     - ``maniskill``
     - Also supports ``mani-ood`` batch mode
   * - ``metaworld_*`` / ``metaworld-*``
     - ``metaworld``
     - MetaWorld (via config fallback)
   * - ``polaris_*`` / ``polaris-*``
     - ``polaris``
     - PolaRiS
   * - ``realworld_*`` / ``realworld-*``
     - ``realworld``
     - Skips simulator environment setup
   * - ``rmbench_*`` / ``rmbench-*``
     - ``rmbench``
     - RMBench
   * - ``robocasa365_*`` / ``robocasa365-*``
     - ``robocasa365``
     - Sets ``NUMBA_DISABLE_JIT=1`` by default
   * - ``robocasa_*`` / ``robocasa-*``
     - ``robocasa``
     - RoboCasa (via config fallback)
   * - ``robodojo_*`` / ``robodojo-*``
     - ``robodojo``
     - RoboDojo
   * - ``robolab_*`` / ``robolab-*``
     - ``robolab``
     - RoboLab
   * - ``robotwin_*`` / ``robotwin-*``
     - ``robotwin``
     - RoboTwin
   * - ``roboverse_*`` / ``roboverse-*``
     - ``roboverse``
     - RoboVerse (via config fallback)
   * - ``simple_*`` / ``simple-*``
     - ``simple``
     - SIMPLE
   * - ``supermimic_*`` / ``supermimic-*``
     - ``supermimic``
     - SuperMimic

Benchmark Environment Variables
-------------------------------

``rlinf eval`` reads these optional environment variables automatically and configures ``PYTHONPATH`` when needed:

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Benchmark
     - Environment Variable(s)
     - Notes
   * - Bench2Dex
     - ``BENCH2DEX_PATH``, ``BENCH2DEX_ASSETS_PATH``, ``BENCH2DEX_ANCHOR_DIR``, ``BENCH2DEX_PI05_PATH``
     - See :doc:`../../examples/embodied/bench2dex`
   * - RoboTwin
     - ``ROBOTWIN_PATH=/path/to/RoboTwin``, ``ROBOT_PLATFORM=ALOHA``
     - Path to cloned RoboTwin checkout
   * - BEHAVIOR-1K
     - ``OMNIGIBSON_DATA_PATH``
     - See :doc:`../../examples/embodied/behavior`
   * - DreamZero
     - ``DREAMZERO_PATH=/path/to/DreamZero``
     - Path to DreamZero checkout
   * - PolaRiS
     - ``POLARIS_DATA_PATH=/path/to/PolaRiS-Hub``
     - Path to downloaded PolaRiS-Hub assets

Config Fallback
---------------

If ``evaluations/<benchmark>/<config>.yaml`` does not exist, ``rlinf eval`` falls back to ``examples/embodiment/config/<config>.yaml`` for eval-ready configs defining ``rollout.model``.

Training-only configs that define only ``actor.model`` fail validation and must be adapted per :doc:`configuration`. Both ``<benchmark>/<config_name>`` (or ``--benchmark <benchmark> <config_name>``) and bare ``<config_name>`` support this fallback.

Full launch examples per benchmark:

- :doc:`../guides/behavior`
- :doc:`../guides/libero`
- :doc:`../guides/maniskill_ood`
- :doc:`../guides/polaris`
- :doc:`../guides/realworld`
- :doc:`../guides/rmbench`
- :doc:`../guides/robolab`
- :doc:`../guides/robotwin`
- :doc:`../guides/simple`
- :doc:`../guides/supermimic`
- :doc:`../guides/cosmos3_sglang`
- :doc:`../guides/dreamzero_sglang`

Direct Python Invocation
------------------------

You can also invoke ``evaluations/eval_embodied_agent.py`` directly (``rlinf eval`` and ``run_eval.sh`` wrap this with path setup, log directories, and simulator env exports):

.. code-block:: bash

   python evaluations/eval_embodied_agent.py \
     --config-path evaluations/libero/ \
     --config-name libero_spatial_openpi_pi05_eval \
     rollout.model.model_path=./RLinf-Pi05-LIBERO-SFT
