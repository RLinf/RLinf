CLI, Config & Metrics
=====================

Use these references when you need exact ``rlinf`` CLI flags, training configuration fields, or metric namespaces.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - What you get
   * - :doc:`CLI Reference <../cli>`
     - Subcommands and flags for ``rlinf`` (install, use, shell-init, list, show, train, eval, collect, doctor).
   * - :doc:`Training Configuration <../configuration>`
     - Hydra YAML structure and the most-tuned config keys.
   * - :doc:`Training Metrics <../metrics>`
     - The ``train/``, ``eval/``, ``env/``, ``rollout/``, and ``time/`` namespaces.
   * - :doc:`Basic Configuration <../../guides/basic_config>`
     - How RLinf config files are structured and overridden.
   * - :doc:`Embodied Configuration <../../guides/embodiment_config>`
     - Config keys specific to embodied training.
   * - :doc:`Agentic Configuration <../../guides/agentic_config>`
     - Config keys specific to agentic and reasoning training.

.. toctree::
   :hidden:

   CLI Reference <../cli>
   Training Configuration <../configuration>
   Training Metrics <../metrics>
   Basic Configuration <../../guides/basic_config>
   Embodied Configuration <../../guides/embodiment_config>
   Agentic Configuration <../../guides/agentic_config>
