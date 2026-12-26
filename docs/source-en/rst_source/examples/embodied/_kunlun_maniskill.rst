Download the ManiSkill scene assets.

.. code-block:: bash

   hf download --repo-type dataset RLinf/maniskill_assets --local-dir ./rlinf/envs/sim/maniskill/assets

ManiSkill can run PhysX simulation on CPU independently of the accelerator that
hosts the model. Apply these settings to both ``env.train`` and ``env.eval`` in
the selected ManiSkill config:

.. code-block:: yaml

   env:
     train:
       init_params:
         sim_backend: cpu
         render_backend: "pci:0000:00:00.0"
     eval:
       init_params:
         sim_backend: cpu
         render_backend: "pci:0000:00:00.0"

With ``sim_backend: cpu``, PhysX runs on the CPU while the VLA runs on the
selected accelerator. ``render_backend`` selects the SAPIEN Vulkan renderer by
its full PCI address. RLinf preserves the ``pci:<domain>:<bus>:<slot>.<function>``
format before creating the environment. Replace the example address if the
renderer in your container uses a different PCI address.

.. warning::

   The CPU simulation backend cannot vectorize several environments inside one
   process. Set each ``total_num_envs`` to the number of env worker ranks, so
   each worker owns one environment.
