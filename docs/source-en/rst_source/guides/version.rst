SGLang & vLLM Versions
======================

RLinf can plug different *generation backends* into its
reinforcement-learning pipeline. Both **SGLang and vLLM** are supported;

.. note::

   RLinf is compatible with **SGLang 0.4.4 -> 0.5.22** and **vLLM 0.8.5 ->
   0.23.x**. No manual patching is required - the framework detects the
   installed version and loads the matching shim automatically.

Supported engine builds
-----------------------

Each engine build RLinf can install is described by one file under
``requirements/agentic/``, named ``<engine>_<version>_<cu12|cu13>.txt``.  The
set of files *is* the set of supported versions, so listing the directory
answers "what can I install?".

============  ==============  =========  =======  =================================================
Engine        Version         CUDA line  torch    Target / Default
============  ==============  =========  =======  =================================================
SGLang        0.5.22          cu13       2.14.1   ``agentic --sglang 0.5.22``, ``embodied`` Qwen3-VL
SGLang        0.5.19          cu12,cu13  2.13.0   ``embodied --engine sglang`` only
SGLang        0.5.12.post1    cu12,cu13  2.11.0   ``agentic`` default
SGLang        0.5.4           cu12       2.8.0    ``agentic`` / ``embodied`` Qwen3-VL
SGLang        0.5.2           cu12       2.8.0    ``agentic``
SGLang        0.4.6.post5     cu12       2.6.0    ``agentic``
vLLM          0.23.0          cu12,cu13  2.11.0   ``agentic --engine vllm`` default
vLLM          0.8.5           cu12       2.6.0    ``agentic --engine vllm``
============  ==============  =========  =======  =================================================

``agentic`` defaults to SGLang 0.5.12.post1 and vLLM 0.23.0 (both on torch
2.11, with CUDA 12 and CUDA 13 builds).  SGLang 0.5.22 ships CUDA 13 wheels
only (driver 580+), so pass ``--sglang 0.5.22`` explicitly on CUDA 13 hosts.
The CUDA line follows the torch wheel rather than the driver, so a torch
version with no cu13 build stays on cu12 even on a CUDA 13 host.

ROCm Megatron images
--------------------

With ``agentic --platform amd``, the image supplies PyTorch, Transformer
Engine and any rollout engine. To switch engine versions, switch images.

For Megatron Bridge 0.5.0, use an image with Python 3.12 and keep the
default ``transformers`` version (5.8.1).

In ``rocm/primus:v26.5``, import
``torch`` before ``transformer_engine`` in your training script and set
``provider.attention_backend = AttnBackend.fused`` on the Megatron Bridge model provider.

One venv per engine
-------------------

On CUDA, install one engine per venv. SGLang and vLLM require different
versions of the same kernel libraries and sometimes of PyTorch. In a shared
venv, installing one engine can downgrade the other's dependencies without
an error until a kernel runs.

``--engine`` selects the
engine; install twice with different ``--venv`` to get both:

.. code-block:: bash

   pip install rlinf-cli
   rlinf install agentic --engine sglang
   rlinf install agentic --venv .venv-vllm --engine vllm

The reason Docker image ships both, in ``reason`` (SGLang, activated by default)
and ``reason-vllm``.

Switching versions
------------------

Pass the version to the installer; torch follows from it, so it need not be
given as well:

.. code-block:: bash

   # default: SGLang 0.5.12.post1 on torch 2.11
   rlinf install agentic

   # the SGLang 0.4.x line, on torch 2.6
   rlinf install agentic --sglang 0.4.6.post5

   # vLLM 0.8.5, on torch 2.6
   rlinf install agentic --engine vllm --vllm 0.8.5

An unsupported version fails immediately and prints the builds that do exist,
rather than resolving into a broken environment.

SGLang 0.5.22 ships CUDA 13 wheels only (driver 580 or newer) and supports both
``agentic`` and the Qwen3-VL embodied target:

.. code-block:: bash

   # agentic target (Python 3.12, torch 2.14.1 cu13, Megatron-Core 0.18, TE 2.17)
   rlinf install agentic --sglang 0.5.22

   # Qwen3-VL embodied target
   rlinf install embodied --model qwen3_vl --env libero \
       --sglang 0.5.22 --torch 2.14.1 --transformers 5.19.0

.. note::

   Avoid ``pip install sglang`` / ``pip install vllm`` into an existing
   environment. Both pin the whole torch family, and their CUDA 13 releases
   pin CUDA 13 runtime wheels that overwrite their CUDA 12 counterparts in
   place -- the requirements files exist precisely to keep that from happening.

Rollout engine configuration
----------------------------

To select ``rollout.rollout_backend`` (``sglang`` or ``vllm``) and configure backend-specific options, see :doc:`agentic_config`.
