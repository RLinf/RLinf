Add an Env or Robot
===================

Pick the narrowest entry point that matches what you are adding: a new environment (single-instance task, simulator, or OpenEnv service), a custom sandbox runtime, new robot hardware, or a task on hardware RLinf already supports.

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: Add an Env
      :link: ../new_env
      :link-type: doc

      Add a single-instance Python task, a batched simulator, or an external OpenEnv service, then register and serve it.

   .. grid-item-card:: Sandbox Backend
      :link: ../new_sandbox
      :link-type: doc

      Implement a custom isolation runtime for command execution, workspace files, and lifecycle hooks.

   .. grid-item-card:: Real-World Hardware
      :link: ../new_robot
      :link-type: doc

      Verify one local hardware part, compose a robot tree, and configure remote placement.

   .. grid-item-card:: Real-World Task
      :link: ../new_task
      :link-type: doc

      Define a new manipulation task on physical hardware RLinf already supports.

.. toctree::
   :hidden:

   Add an Env <../new_env>
   Sandbox Backend <../new_sandbox>
   Real-World Hardware <../new_robot>
   Real-World Task <../new_task>
