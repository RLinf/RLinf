具身 RL 模型（FSDP）
====================

将 PyTorch 或 Hugging Face Transformers 模型接入 RLinf 的 FSDP（Fully Sharded Data Parallel，全分片数据并行）后端，用于强化学习 rollout 与训练。完成后，你会得到一个 ``BasePolicy`` 子类、注册好的模型构建函数，以及 Hydra 与 FSDP 包装配置。

接入过程分为三个检查点：先在本地实现 policy 接口并跑通 rollout 到训练的 CPU 闭环；接着注册构建函数，确认 ``get_model`` 能解析模型；最后补充 Hydra 模型与 FSDP 配置。

接入速览
--------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 项目
     - 说明
   * - 新增或修改的文件
     - ``rlinf/models/embodiment/<name>/``\ （或外部包）与 ``examples/embodiment/config/<name>.yaml``
   * - 扩展点
     - ``register_model`` 与 ``RLINF_EXT_MODULE``\ （见 :ref:`out-of-tree-extensions`\ ）
   * - 必选方法
     - 继承 ``BasePolicy``，实现 ``default_forward`` 与 ``predict_action_batch``
   * - 验证方式
     - 在本地 CPU 上直接跑通前向闭环与 ``get_model`` 解析检查

1. 在本地实现 Policy 接口
-------------------------

在 ``rlinf/models/embodiment/<name>/``\ （或外部包）中新建模型类，继承 ``rlinf.models.embodiment.base_policy.BasePolicy`` 和 ``torch.nn.Module``\ （或对应的 Hugging Face 模型基类）。如果直接复用 ``BasePolicy.forward`` 分发逻辑，请把 ``BasePolicy`` 写在 ``nn.Module`` 前面，避免被 ``nn.Module`` 默认的 ``forward`` 占位实现覆盖。

下面的最小高斯 policy 实现不依赖外部权重，可以直接在 CPU 上运行：

.. code-block:: python

   from typing import Any

   import torch
   import torch.nn as nn
   from torch.distributions import Normal

   from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType


   class TinyGaussianPolicy(BasePolicy, nn.Module):
       def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64):
           super().__init__()
           self.backbone = nn.Sequential(
               nn.Linear(obs_dim, hidden_dim),
               nn.Tanh(),
               nn.Linear(hidden_dim, hidden_dim),
               nn.Tanh(),
           )
           self.actor_mean = nn.Linear(hidden_dim, action_dim)
           self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))
           self.value_head = nn.Linear(hidden_dim, 1)

       def _distribution(self, states: torch.Tensor) -> tuple[Normal, torch.Tensor]:
           feat = self.backbone(states)
           mean = self.actor_mean(feat)
           std = torch.exp(self.actor_logstd).expand_as(mean)
           return Normal(mean, std), self.value_head(feat)

       def default_forward(
           self,
           forward_inputs: dict[str, Any],
           compute_logprobs: bool = True,
           compute_entropy: bool = True,
           compute_values: bool = True,
           **kwargs,
       ) -> dict[str, torch.Tensor]:
           dist, values = self._distribution(forward_inputs["states"])
           outputs: dict[str, torch.Tensor] = {}
           if compute_logprobs:
               outputs["logprobs"] = dist.log_prob(forward_inputs["action"])
           if compute_entropy:
               outputs["entropy"] = dist.entropy()
           if compute_values:
               outputs["values"] = values
           return outputs

       @torch.inference_mode()
       def predict_action_batch(
           self,
           env_obs: dict[str, Any],
           mode: str = "train",
           calculate_values: bool = True,
           **kwargs,
       ) -> tuple[torch.Tensor, dict[str, Any]]:
           states = env_obs["states"]
           dist, values = self._distribution(states)
           action = dist.sample() if mode == "train" else dist.mean
           prev_logprobs = dist.log_prob(action)
           prev_values = values if calculate_values else torch.zeros_like(values)
           result = {
               "prev_logprobs": prev_logprobs,
               "prev_values": prev_values,
               "forward_inputs": {"states": states, "action": action},
           }
           return action, result

三个公开方法在 rollout 与训练闭环中的调用顺序如下：

- ``predict_action_batch(env_obs, mode="train"|"eval", calculate_values=True, **kwargs)``：rollout 与评估阶段调用。输入环境观测 ``env_obs``\ （对于视觉语言动作模型，如 ``rlinf/models/embodiment/openpi/tasks/rl.py``，通常还会包含 ``main_images``、``wrist_images``、``extra_view_images`` 和 ``task_descriptions``\ ），返回 ``(actions, result)``。``actions`` 直接送入环境执行，``result`` 包含旧对数概率 ``prev_logprobs``、旧价值估计 ``prev_values``，以及供训练复用的 ``forward_inputs``。
- ``forward(forward_type=ForwardType.DEFAULT, **kwargs)``：训练 worker 调用的统一入口。``BasePolicy.forward`` 将 ``ForwardType.DEFAULT`` 分发到 ``default_forward``，将 ``ForwardType.REFL`` 分发到 ``refl_forward``。如果 policy 还需要支持 ``ForwardType.SFT`` 或 ``ForwardType.SAC``，可重写 ``forward``。
- ``default_forward(forward_inputs, **kwargs)``：PPO 或 GRPO 更新时在梯度模式下调用。它读取 ``forward_inputs`` 中缓存的张量（扩散或迭代采样模型常见 ``chains``、``denoise_inds``、``tokenized_prompt`` 与 ``model_action`` 等键），返回所选损失函数所需的 ``logprobs``、``values`` 和 ``entropy``。

自定义模型可以自行约定 ``forward_inputs`` 中的键名，只要 ``predict_action_batch`` 缓存的内容足以让 ``default_forward`` 重建训练输入即可。模型专属的动作后处理放在 ``predict_action_batch`` 内完成，让返回的动作直接满足环境格式，无需在模拟器的 ``prepare_actions`` 方法中增加新分支。

注册模型前，先在本地 CPU 上验证输出 shape、rollout 与训练重算对数概率的一致性以及反向传播梯度：

.. code-block:: python

   torch.manual_seed(0)
   policy = TinyGaussianPolicy(obs_dim=8, action_dim=4)
   actions, result = policy.predict_action_batch({"states": torch.randn(2, 8)})
   out = policy(forward_type=ForwardType.DEFAULT, forward_inputs=result["forward_inputs"])

   assert actions.shape == (2, 4)
   assert out["logprobs"].shape == (2, 4)
   assert out["values"].shape == (2, 1)
   assert out["entropy"].shape == (2, 4)
   assert torch.allclose(out["logprobs"], result["prev_logprobs"], atol=1e-6)

   loss = -(out["logprobs"].mean() + 0.01 * out["entropy"].mean()) + out["values"].pow(2).mean()
   loss.backward()
   assert policy.actor_mean.weight.grad is not None
   print("Local check passed:", {k: tuple(v.shape) for k, v in out.items()})

预期输出：

.. code-block:: text

   Local check passed: {'logprobs': (2, 4), 'entropy': (2, 4), 'values': (2, 1)}

.. _out-of-tree-extensions:

2. 注册模型构建函数
-------------------

使用 ``register_model`` 注册模型构建函数。构建函数接收 ``(cfg, torch_dtype)`` 并返回模型实例；加载 Hugging Face 权重时，在构建函数内调用 ``from_pretrained(cfg.model_path, torch_dtype=torch_dtype, ...)`` 并挂载所需的 ``processor``。

调用 ``register_model`` 会同步将模型名加入 ``SupportedModel``\ （使 Hydra 校验通过），并在 ``get_model`` 中绑定构建函数；传入 ``force=True`` 可覆盖主仓内置实现并沿用原有 ``model_type``。按代码存放位置选择扩展方式：

.. tab-set::

   .. tab-item:: 主仓库内注册（In-Tree）
      :sync: ext-in-tree

      在 ``rlinf/models/__init__.py`` 中注册构建函数（所有 worker 导入时自动生效），并在本地 CPU 上配合 ``load_to_device: False`` 验证解析：

      .. code-block:: python

         from omegaconf import OmegaConf

         from rlinf.config import SupportedModel
         from rlinf.models import get_model, register_model


         def build_my_model(cfg, torch_dtype):
             return TinyGaussianPolicy(
                 obs_dim=cfg.obs_dim,
                 action_dim=cfg.action_dim,
                 hidden_dim=cfg.get("hidden_dim", 64),
             ).to(dtype=torch_dtype)


         register_model("tiny_gaussian", build_my_model, category="embodied")

         assert SupportedModel("tiny_gaussian").value == "tiny_gaussian"
         cfg = OmegaConf.create(
             {
                 "model_type": "tiny_gaussian",
                 "obs_dim": 8,
                 "action_dim": 4,
                 "hidden_dim": 64,
                 "precision": "fp32",
                 "is_lora": False,
                 "load_to_device": False,
             }
         )
         model = get_model(cfg)
         assert isinstance(model, TinyGaussianPolicy)

   .. tab-item:: 外部仓库注册（Out-of-Tree）
      :sync: ext-out-of-tree

      无需 fork 或修改 RLinf 源码。由于 Ray 会在独立 Python 进程中拉起各个 rollout 和 actor worker，仅在主进程入口脚本里调用 ``register_model`` 不会同步到 worker 进程。把注册逻辑放进外部包的 ``register()`` 函数，并在启动前导出 ``RLINF_EXT_MODULE``\ （环境变量定义见 ``rlinf/scheduler/cluster/cluster.py`` 中的 ``ClusterEnvVar.EXT_MODULE``\ ）：

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         from rlinf.models import register_model


         def build_my_model(cfg, torch_dtype):
             from my_pkg.policy import TinyGaussianPolicy

             return TinyGaussianPolicy(
                 obs_dim=cfg.obs_dim,
                 action_dim=cfg.action_dim,
                 hidden_dim=cfg.get("hidden_dim", 64),
             ).to(dtype=torch_dtype)


         def register():
             register_model("tiny_gaussian", build_my_model, category="embodied")

      .. code-block:: bash

         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

      RLinf 会在每个 worker 进程初始化时自动导入该模块并调用 ``register()``，在读取配置和构建模型之前完成注册。

      .. note::

         独立运行的 checkpoint 转换工具（例如 ``python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf``\ ）在调用 ``get_model`` 前同样会加载 ``RLINF_EXT_MODULE``。如果 ``model_type`` 仅在外部包中注册，运行转换工具前也需要设置这个环境变量。

3. 添加 Hydra 模型与 FSDP 配置
------------------------------

在 ``examples/embodiment/config/<name>.yaml``\ （或 ``examples/embodiment/config/model/`` 下的模型片段）中声明注册好的 ``model_type`` 与超参数：

.. code-block:: yaml

   actor:
     model:
       model_type: "tiny_gaussian"
       obs_dim: 8
       action_dim: 4
       hidden_dim: 64
       precision: "bf16"
       is_lora: False

模型在 FSDP 下需要显式指定切分边界时，补充 ``fsdp_config.wrap_policy``。配置了自定义规则时 RLinf 会优先使用，否则回退到模型自身的 ``_no_split_modules`` 与 ``_no_split_names``。

内置回退规则均位于 ``rlinf/hybrid_engines/fsdp/utils.py``，FSDP1 对应 ``get_fsdp_wrap_policy``，FSDP2 对应 ``apply_fsdp2_to_model``：

.. code-block:: yaml

   actor:
     fsdp_config:
       wrap_policy:
         transformer_layer_cls_to_wrap:
           - "MyDecoderLayer"
         module_classes_to_wrap:
           - "MyVisionTower"
           - "MyProjector"
         no_split_names:
           - "value_head"

- ``transformer_layer_cls_to_wrap``：按类名指定主干 transformer block（如 decoder layer、attention block）。
- ``module_classes_to_wrap``：按类名指定主干之外需要单独包装的模块（如 vision encoder、projector、adapter）。
- ``no_split_names``：按模块上的 ``_fsdp_wrap_name`` 属性做细粒度包装。

.. _refl-model-interface:

通过可微奖励训练
----------------

ReFL 接入分为两部分：模型生成可微样本，scorer 为每个样本打分。奖励梯度经过样本回传到模型的可训练参数。

模型实现 ``refl_forward(forward_inputs, xt_source="rollout", **kwargs)``，返回包含 ``samples`` 的 dict，样本 tensor 的首维为 batch。模型负责状态采样、时间单位、加噪和解码，样本布局与 scorer 保持一致。``BasePolicy.forward`` 根据 ``ForwardType.REFL`` 调用这个方法。重写 ``forward`` 时保留这一分支。

actor 从 ``algorithm.refl_xt_source`` 读取 ``xt_source``。返回值中的 ``forward_inputs`` 用作 scorer 上下文，默认沿用原始输入。``scorer(samples, forward_inputs)`` 返回 shape 为 ``[B]`` 的奖励，数值越大越好。冻结 scorer 的参数，并保留输入样本的梯度。

SD3 的输入为 ``forward_inputs={"prompts": prompts}``，其中 ``prompts`` 是字符串列表。模型用当前权重采样，并将原始提示词传给 ImageReward scorer 分词。传入已有状态时，``refl_inputs`` 提供 ``x_t`` 和 ``timesteps``，``forward_inputs`` 提供 ``prompt_embeds`` 与 ``pooled_prompt_embeds``。SD3 的时间范围为 ``[0, 1]``，0 对应数据，1 对应噪声。

使用 ``register_refl_scorer`` 注册 scorer 的 builder，再通过 ``actor.refl_reward_model.type`` 选择。builder 接收完整的 ``actor.refl_reward_model`` 配置和 actor device，返回 scorer。将下面的扩展模块保存为 ``my_refl_ext.py``，注册 ImageReward scorer：

.. code-block:: python

   # my_refl_ext.py
   from rlinf.algorithms.refl_scorers import register_refl_scorer


   def build_image_scorer(cfg, device):
       from rlinf.envs.sim.diffusion.rewards.visual.image_reward import ImageRewardScorer

       return ImageRewardScorer.from_config(cfg, device)


   def register():
       register_refl_scorer("custom_image_reward", build_image_scorer)

按 :doc:`SD3 示例 </rst_source/examples/embodied/refl>` 准备模型、数据和启动参数数组。将 ``<ext_dir>`` 替换为 ``my_refl_ext.py`` 所在目录，再启动训练：

.. code-block:: bash

   export PYTHONPATH="<ext_dir>:$PYTHONPATH"
   export RLINF_EXT_MODULE=my_refl_ext
   rlinf train sd3_refl_imagereward \
     "${REFL_ARGS[@]}" \
     actor.refl_reward_model.type=custom_image_reward

每个 worker 导入 ``RLINF_EXT_MODULE`` 并调用 ``register()``。更换打分器时，修改 builder 中的 scorer 构造逻辑。

按 Wrapper 配置 Mixed Precision
-------------------------------

FSDP1 与 FSDP2 都以 ``mixed_precision`` 作为全局默认混合精度 policy。在 ``wrappers`` 中划定模块范围，在 ``mixed_precision_policies`` 中定义命名 policy，再通过 ``mixed_precision_rules`` 绑定两者，即可覆盖对应模块的默认精度。

启用 ``mixed_precision_rules`` 时需保持 ``amp_autocast.enabled: false`` 和 ``disable: false``。

.. tab-set::

   .. tab-item:: FSDP1
      :sync: fsdp-mp-fsdp1

      下面的 Pi05 配置将精度敏感模块保持在 FP32，其余部分运行在 BF16。配置 OpenPI 时，把 ``actor.model.precision`` 设为 ``fp32`` 以保留原始参数精度，同时将 ``actor.model.openpi.embed_dtype`` 设为 ``bf16`` 用于主干激活与残差计算。

      .. code-block:: yaml

         actor:
           fsdp_config:
             strategy: fsdp
             sharding_strategy: no_shard
             use_orig_params: true
             mixed_precision:
               param_dtype: bf16
               reduce_dtype: fp32
               buffer_dtype: fp32
               cast_forward_inputs: false
               cast_root_forward_inputs: false
             wrappers:
               projections:
                 wrap_names: [action_in_proj, action_out_proj, time_mlp_in, time_mlp_out]
               norms:
                 module_classes: [RMSNorm]
               vision_embedding:
                 module_names: [img, img.stem]
               vision_mlps:
                 module_names: ["img.encoder.layers.*.mlp"]
                 wrap_mode: subtree
             mixed_precision_policies:
               fp32:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 buffer_dtype: fp32
                 cast_forward_inputs: true
               fp32_preserve_inputs:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 buffer_dtype: fp32
                 cast_forward_inputs: false
             mixed_precision_rules:
               projections: fp32
               norms: fp32_preserve_inputs
               vision_embedding: fp32_preserve_inputs
               vision_mlps: fp32
             amp_autocast:
               enabled: false

   .. tab-item:: FSDP2
      :sync: fsdp-mp-fsdp2

      在 FSDP2 下，每条命名 policy 直接对应 PyTorch 的 ``MixedPrecisionPolicy``。可选的 ``output_dtype`` 用于将单元的 forward 输出 cast 到目标精度，省略则保留模块原生输出精度。实现了自定义 ``apply_fsdp2`` hook 的模型会绕过 ``apply_fsdp2_to_model`` 和命名 wrapper。

      .. code-block:: yaml

         actor:
           fsdp_config:
             strategy: fsdp2
             mixed_precision:
               param_dtype: bf16
               reduce_dtype: fp32
               cast_forward_inputs: true
             wrappers:
               norms:
                 module_classes: [RMSNorm]
               head_group:
                 module_names: [head]
                 wrap_mode: subtree
             mixed_precision_policies:
               fp32:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 output_dtype: fp32
                 cast_forward_inputs: true
               fp32_preserve_inputs:
                 param_dtype: fp32
                 reduce_dtype: fp32
                 cast_forward_inputs: false
             mixed_precision_rules:
               norms: fp32_preserve_inputs
               head_group: fp32
             amp_autocast:
               enabled: false

每个 wrapper 从以下三种选择器中任选一种：

- ``module_names``：匹配完整模块路径或 glob 通配符，例如 ``img.encoder.layers.*.mlp``。
- ``module_classes``：支持短类名与完整限定名，解析规则与 ``wrap_policy.module_classes_to_wrap`` 一致。
- ``wrap_names``：匹配模块上已标记的 ``_fsdp_wrap_name`` 属性（Pi05 会在初始化时为 projection 模块打上这些标签）。

用 ``wrap_mode`` 控制 wrapper 边界：

- ``individual``\ （默认）：为每个命中模块单独创建 wrapper，并保留自动子模块 wrap。
- ``subtree``：将每个命中模块的整棵子树包成一个 wrapper，内部不再切分。
- ``combined``：将所有命中模块合并到共同父模块下统一 wrap，内部不再切分；所选范围必须覆盖该父模块的全部参数与 buffer。

未绑定规则的 wrapper（包括 ``individual`` 模式下自动 wrap 的子模块）沿用全局 policy，不会继承外层 wrapper 的覆盖规则。subtree 和 combined 边界不能与其他显式 wrapper 重叠。全局与命名 policy 的 ``cast_forward_inputs`` 默认均为 ``true``；如果模块在 forward 中自行 cast 输入精度（如 OpenPI 的 ``RMSNorm``\ ），将其设为 ``false``。

在 FSDP2（PyTorch >= 2.7）下，可在 ``fsdp_config`` 或 ``fsdp_config.wrap_policy`` 中设置 ``ignored_module_classes``；PyTorch < 2.7 会给出警告并忽略该项。individual wrapper 可以包含被忽略的子模块并转发 ``ignored_params``，直接选中被忽略模块或用 subtree、combined wrapper 包含它都会报错。

FSDP1 与 FSDP2 在 policy 字段和参数约束上的差异如下：

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - 对比项
     - FSDP1（\ ``strategy: fsdp``\ ）
     - FSDP2（\ ``strategy: fsdp2``\ ）
   * - 命名 policy dtype 字段
     - 必填 ``param_dtype``、``reduce_dtype`` 和 ``buffer_dtype``。
     - 必填 ``param_dtype`` 和 ``reduce_dtype``，可选 ``output_dtype``。
   * - 原始参数 dtype
     - 同一 wrapper 内的全部参数必须具有相同的原始 dtype。
     - PyTorch < 2.8 下同一 wrapper 内所有参数的原始 dtype 必须一致；PyTorch >= 2.8 下仅要求可训练参数一致，允许混入不同 dtype 的冻结参数，也允许全冻结的混合 dtype wrapper。
   * - 混合 ``requires_grad``
     - 需开启 ``use_orig_params: true``。
     - 原生支持，无需额外配置。
   * - 根模块 forward 输入 cast
     - 同时设置全局 ``cast_forward_inputs: false`` 和 ``cast_root_forward_inputs: false``，以保留 FP32 原始输入（如 Pi05 的 action 与 timestep）。
     - 将全局 ``cast_forward_inputs`` 设为 ``false`` 即可；配置 ``cast_root_forward_inputs`` 会报错。
   * - Buffer 精度
     - ``buffer_dtype`` 控制浮点 buffer 的计算精度。完整和 shard checkpoint 会还原原始 buffer dtype，``LOCAL_STATE_DICT`` 与 ``summon_full_params()`` 不会还原。
     - ``MixedPrecisionPolicy`` 不支持 ``buffer_dtype``；命名 policy 中配置会报错，全局 ``mixed_precision`` 中会自动忽略（以兼容共享模板）。
   * - 低精度梯度保留
     - 支持 ``keep_low_precision_grads``\ （默认 ``false``\ ）。
     - 不支持；全局和命名 policy 中配置均会报错。

保留低精度梯度（FSDP1）
~~~~~~~~~~~~~~~~~~~~~~~

在 FSDP1 下，全局与命名 policy 的 ``keep_low_precision_grads`` 默认均为 ``false``，梯度会 cast 回参数原始 dtype 再交给 optimizer。设为 ``true`` 后可以减少梯度显存占用：shard 策略与 CPU 参数 offload 会按计算 dtype（\ ``param_dtype``，未设时为原始 dtype）保留梯度，未启用 CPU offload 的 ``no_shard`` 则保留实际 reduce dtype。

在 ``no_shard`` 模式下设置 ``actor.optim.use_fp32_master_params: true`` 以启用 ``FP32MasterAdamW``，用低精度梯度更新整个 actor 的参数：

.. code-block:: yaml

   actor:
     model:
       precision: fp32
     optim:
       use_fp32_master_params: true
     fsdp_config:
       strategy: fsdp
       sharding_strategy: no_shard
       mixed_precision:
         param_dtype: bf16
         reduce_dtype: bf16
         buffer_dtype: fp32
         keep_low_precision_grads: true

也可以只在 ``mixed_precision_policies`` 的特定条目里开启 ``keep_low_precision_grads``。``FP32MasterAdamW`` 会保留原有参数分组与 optimizer 超参，更新时将梯度 cast 为 FP32 并维护 FP32 optimizer state，同时为 BF16/FP16 原始参数保存一份 FP32 master weights。使用原生 ``AdamW`` 时，保持 ``keep_low_precision_grads: false`` 即可。

将混合精度镜像到未分片模型（FSDP1）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

未分片的 rollout 副本和 off-policy NFT reference model 不在 FSDP1 wrapper 内运行，需要在权重同步前复现 FSDP1 actor 各 wrapper 的参数 dtype、buffer dtype 和输入 cast pre-hook。先按 actor 的原始参数 dtype 构建模型，再在权重同步前调用 ``rlinf/hybrid_engines/fsdp/mixed_precision.py`` 中的 ``apply_mixed_precision(model, actor_cfg)``。

由于 rollout 直接调用 policy 的任务方法而不是 ``model.forward``，未分片模型没法拦截根模块的输入 cast；因此配置了全局 ``param_dtype`` 时，必须关闭全局 ``mixed_precision.cast_forward_inputs`` 和 ``mixed_precision.cast_root_forward_inputs``。

要给其他 FSDP1 模型接入 ``rollout.match_actor_precision``，在 ``rlinf/models/__init__.py`` 调用 ``register_model`` 时设置 ``supports_rollout_precision_match=True``\ （如需校验额外激活 dtype，可同时传入 ``validate_rollout_precision_cfg`` 回调），并满足下表的校验要求（配置示例见 :ref:`对齐 rollout 与 actor 的 FSDP 混合精度 <openpi-rollout-precision>`）：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 校验项
     - 要求
   * - 任务与模式
     - ``runner.task_type`` 为 ``embodied`` 或 ``offline``，且 ``runner.only_eval=False``\ （不支持 ``embodied_eval``）。
   * - 后端与 strategy
     - ``rollout.rollout_backend='huggingface'``、``actor.training_backend='fsdp'``，且 ``actor.fsdp_config.strategy='fsdp'``。
   * - AMP 与根输入 cast
     - ``actor.fsdp_config.amp_autocast.enabled=False``；设置全局 ``param_dtype`` 时，全局 ``mixed_precision.cast_forward_inputs`` 和 ``mixed_precision.cast_root_forward_inputs`` 必须都为 ``False``。
   * - 模型与同步 dtype
     - ``rollout.model.precision``\ （如显式配置）须与 ``actor.model.precision`` 一致，模型专属的激活 dtype（如 OpenPI ``embed_dtype``）须与 actor 有效 dtype 一致；使用 bucket 权重同步时 ``weight_syncer.bucket.bucket_dtype`` 为 ``null`` 或 ``fp32``。

在 off-policy NFT（``tau < 1.0``）中，对于注册了 ``supports_rollout_precision_match=True`` 的模型，只要 actor 启用了 FSDP1 混合精度或 wrapper 规则，并关闭了 AMP 与根输入 cast，``EmbodiedNFTFSDPPolicy`` 会自动对缓存的 reference model 调用 ``apply_mixed_precision``，不依赖 ``rollout.match_actor_precision``。
