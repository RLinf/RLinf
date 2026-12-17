Add an Env or Robot
===================

Start at the smallest layer that fits: if RLinf already supports your physical robot, add a real-world task without writing robotics drivers; for a new simulator or new hardware, follow the corresponding integration guide below.

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: Custom Environments and Sandboxes
      :link: ../env_server
      :link-type: doc

      Implement an ``Env``, ``VectorEnv``, or pure-Python ``Sandbox`` backend and serve it via ``EnvServer``.

   .. grid-item-card:: Simulator Env
      :link: ../new_env
      :link-type: doc

      Wrap a simulator backend, register its environment type, and map action formats.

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

   Custom Environments and Sandboxes <../env_server>
   Simulator Env <../new_env>
   Real-World Hardware <../new_robot>
   Real-World Task <../new_task>
