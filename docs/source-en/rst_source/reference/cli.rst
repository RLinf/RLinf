CLI Reference
=============

``rlinf`` is the unified command-line interface for installing environments, discovering and inspecting recipes, validating Hydra configs, and launching training, evaluation, or data collection runs.

Install the zero-dependency launcher once:

.. code-block:: bash

   pip install rlinf-cli          # or: uv tool install rlinf-cli / pip install ./cli

On Debian/Ubuntu 24.04+ (PEP 668 externally managed Python), prefer ``uv tool install rlinf-cli``. Install ``rlinf-cli`` globally or in a separate tool environment rather than inside ``.venv`` (which ``rlinf install`` recreates); from an unreleased checkout, run ``pip install ./cli``.

Commands resolve the target virtual environment in order of precedence—explicit ``--venv``, an active ``VIRTUAL_ENV`` inside the repository, repository ``.venv``, or an external active venv—load its activation exports, and run against the current RLinf checkout. You can also run one-off without installing globally via ``uvx --from rlinf-cli rlinf <subcommand>``.

Subcommands
-----------

``rlinf`` groups environment setup, recipe discovery, and job launching into nine subcommands. An optional shell hook lets ``rlinf install`` and ``rlinf use`` activate a virtual environment directly in your current shell.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Command
     - Purpose
   * - ``rlinf install``
     - Create a ``uv`` virtual environment via ``requirements/install.sh`` and install the shell hook in interactive shells.
   * - ``rlinf use``
     - Switch the active shell to a virtual environment (``--list`` shows ``.venv`` and ``.venv-*``).
   * - ``rlinf shell-init``
     - Install (default), print (``--print``), or remove (``--uninstall``) the shell hook for bash, zsh, fish, or pwsh.
   * - ``rlinf doctor``
     - Check Python, repository root, accelerators, EGL/Vulkan/OSMesa rendering, Ray, and Hugging Face (add ``--network`` to probe ``HF_ENDPOINT``).
   * - ``rlinf list``
     - List featured recipes, or filter all discovered recipes with ``--all``, ``--runner``, ``--mode``, ``--env``, ``--model``, or ``--search``.
   * - ``rlinf show <target>``
     - Print a recipe's config path, entry script, node count, placement, required env vars, and launch command (``--raw`` prints the YAML; ``--venv`` selects the Python used to inspect YAML metadata).
   * - ``rlinf train <target>``
     - Launch a training recipe or local YAML file with optional Hydra overrides.
   * - ``rlinf eval <target>``
     - Launch an evaluation recipe or local YAML file with optional Hydra overrides.
   * - ``rlinf collect <target>``
     - Launch a data collection recipe or local YAML file with optional Hydra overrides.

Environment Setup and Switching
-------------------------------

Create isolated virtual environments with ``rlinf install``, then switch your current shell with ``rlinf use`` or target one command with ``--venv``:

.. code-block:: bash

   # Inspect all supported targets, models, envs, engines, and platforms
   rlinf install --list

   # Install default .venv (installs shell hook in interactive shells)
   rlinf install embodied --model openpi --env libero

   # Keep a second stack side by side
   rlinf install embodied --model openvla --env maniskill_libero --venv .venv-openvla

   # Install the shell hook manually (optional; interactive `rlinf install` does this automatically)
   rlinf shell-init bash

   # List and switch virtual environments in the current shell
   rlinf use --list
   rlinf use .venv-openvla

   # Run a single command against a specific venv without switching shells
   rlinf doctor --venv .venv-openvla
   rlinf train maniskill_ppo_mlp --venv .venv-openvla

Run ``rlinf install --help`` to see all version-override, mirror, and accelerator flags (such as ``--platform``, ``--torch``, ``--use-mirror``, and ``--no-flash-attn``).

Discovering and Validating Recipes
----------------------------------

Search shipped recipes, inspect their metadata, and verify Hydra config composition before starting a job:

.. code-block:: bash

   # Browse curated recipes or filter the full catalog
   rlinf list
   rlinf list --runner embodied --env libero
   rlinf list --search "openpi pi05" -v

   # Inspect metadata, required env vars, or raw YAML
   rlinf show libero_spatial_ppo_openpi_pi05
   rlinf show searchr1/train_qwen2.5 --raw

   # Preview the exact command and env vars without launching
   rlinf train libero_spatial_ppo_openpi_pi05 --dry-run

   # Validate Hydra config composition and overrides without starting Ray
   rlinf train libero_spatial_ppo_openpi_pi05 --check \
     actor.model.model_path=./RLinf-Pi05-LIBERO-SFT

Launching Runs
--------------

Pass a recipe name from ``rlinf list`` (optionally ``<scope>/<name>``) or a local YAML path to the launch subcommands. External YAML files select their runner via ``runner.type`` in the YAML or via ``--runner <name>``. Extra Hydra overrides are forwarded verbatim; put ``--`` before raw flags.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Flag
     - Effect
   * - ``--venv <dir>``
     - Run with the Python interpreter and activation environment from ``<dir>``.
   * - ``--placement <spec>``
     - Override ``cluster.component_placement``: pass ``--placement 0`` or ``--placement 0-3@a800`` to collocate all components, or repeat ``--placement actor,rollout=0@4090 --placement env=0@franka`` (supports ``<ranks>@<node_group>[,...]`` and preserves untouched components).
   * - ``--log-dir <dir>``
     - Set ``runner.logger.log_path`` explicitly instead of the timestamped ``logs/`` directory.
   * - ``--async``
     - Force the ``embodied/async`` runner (``train`` only; built-in configs with ``async`` in their name or YAMLs with ``runner.type: embodied/async`` select it automatically).
   * - ``--benchmark <name>``
     - Scope an evaluation recipe to a benchmark directory (``eval`` only, equivalent to ``<benchmark>/<name>``).
   * - ``--runner <name>``
     - Select or override the runner (defaults to ``runner.type`` for external YAML files; e.g. ``embodied``, ``embodied/async``, ``sft/vla``, ``sft/vlm``, ``offline_rl/embodied``, ``offline_rl/cfg_rl``, ``offline_rl/recap``, ``offline_rl/steam``, ``diffusion``, ``reasoning``, ``reward``, ``agent/searchr1``, ``agent/wideseek_r1``, ``agent/rstar2``, ``agent/coding_online_rl``, ``agent/calc_x``).
   * - ``--dry-run``
     - Print the resolved command and key environment variables without starting the run.
   * - ``--check``
     - Compose the Hydra config (``--cfg job``) and exit without starting Ray.

.. note::

   Most subcommands also support ``--json`` for scripting (``rlinf install --list --json``, ``rlinf list --json``, ``rlinf show <target> --json``, ``rlinf doctor --json``).

Shell Scripts Compatibility
---------------------------

The underlying shell scripts remain available when running without ``rlinf-cli``: ``bash requirements/install.sh ...``, ``bash examples/embodiment/run_embodiment.sh <config>``, and ``bash evaluations/run_eval.sh <benchmark> <config>``.
