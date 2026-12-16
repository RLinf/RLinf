仿真 Env
========

将向量化模拟器封装为 ``gym.Env`` 并注册后，任意具身 RL 配置都可以用 ``env.train.env_type`` 或 ``env.eval.env_type`` 启用该环境。

接入速览
--------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 项目
     - 说明
   * - 新增或修改的文件
     - ``rlinf/envs/sim/<name>/``\ （或外部包）与 ``examples/embodiment/config/env/<name>.yaml``
   * - 扩展点
     - ``register_env`` 与 ``RLINF_EXT_MODULE``\ （外部仓库），或 ``rlinf/envs/__init__.py``\ （主仓库内）
   * - 必选接口
     - 继承 ``gym.Env``，提供 ``reset``、``step``、``num_envs``、``total_num_group_envs`` 与 ``device``
   * - 本地 CPU 验证
     - 不启动 Ray，直接验证示例环境的注册、``reset`` 与 ``step``

1. 实现向量化环境
-----------------

在 ``rlinf/envs/sim/<name>/`` 下创建模拟器包并添加 ``__init__.py``\ （或放在外部包中）。每个模拟器封装类都继承自 ``gym.Env``，并在单个 worker stage 内管理 ``num_envs`` 个并行实例。

下面的示例仅依赖 ``torch`` 和 ``gymnasium`` 实现了一个可直接运行的二维点位到达环境（PointReachEnv），完整展示了并行张量形状，可直接在 CPU 上运行验证。将其保存为 ``rlinf/envs/sim/point_reach/point_reach_env.py``\ （或放在外部包中，如 ``my_pkg/point_reach_env.py``\ ）：

.. code-block:: python

   import gymnasium as gym
   import numpy as np
   import torch


   class PointReachEnv(gym.Env):
       """运行在 CPU 上的向量化二维点位到达环境。"""

       def __init__(
           self,
           cfg,
           num_envs: int,
           seed_offset: int = 0,
           total_num_processes: int = 1,
           worker_info=None,
       ):
           self.cfg = cfg
           self._num_envs = num_envs
           self.seed = cfg.seed + seed_offset
           self.total_num_processes = total_num_processes
           self.worker_info = worker_info
           self.group_size = cfg.group_size
           self.num_group = self._num_envs // self.group_size
           self.max_episode_steps = cfg.max_episode_steps
           self._device = torch.device("cpu")
           self._generator = torch.Generator(device=self._device).manual_seed(self.seed)

           self.action_space = gym.spaces.Box(
               low=-1.0, high=1.0, shape=(2,), dtype=np.float32
           )
           self.observation_space = gym.spaces.Dict(
               {
                   "states": gym.spaces.Box(
                       low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
                   )
               }
           )
           self.pos = torch.zeros(self._num_envs, 2, device=self._device)
           self.target = torch.zeros(self._num_envs, 2, device=self._device)
           self.elapsed_steps = torch.zeros(
               self._num_envs, dtype=torch.long, device=self._device
           )

       @property
       def num_envs(self) -> int:
           return self._num_envs

       @property
       def total_num_group_envs(self) -> int:
           return self.num_group

       @property
       def device(self) -> torch.device:
           return self._device

       def _get_obs(self) -> dict[str, torch.Tensor]:
           return {"states": torch.cat([self.pos, self.target], dim=-1)}

       def reset(self, *, seed: int | None = None, options: dict | None = None):
           if seed is not None:
               self._generator.manual_seed(seed)
           self.pos.zero_()
           self.target = (
               torch.rand(
                   self._num_envs, 2, generator=self._generator, device=self._device
               )
               * 2.0
               - 1.0
           )
           self.elapsed_steps.zero_()
           return self._get_obs(), {}

       def step(self, actions: torch.Tensor | np.ndarray):
           actions = torch.as_tensor(
               actions, dtype=torch.float32, device=self._device
           ).clamp(-1.0, 1.0)
           self.pos = self.pos + 0.1 * actions
           self.elapsed_steps += 1

           dist = torch.linalg.norm(self.pos - self.target, dim=-1)
           reward = -dist
           terminated = dist < 0.05
           truncated = self.elapsed_steps >= self.max_episode_steps
           info = {"distance": dist, "success": terminated}
           return self._get_obs(), reward, terminated, truncated, info

``EnvWorker`` 按调用顺序依赖以下接口：

- ``__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)``：``EnvWorker`` 传入 Hydra 环境配置、当前流水线 stage 的并行环境数、各 stage 独立的 ``seed_offset``、总进程数 ``total_num_processes`` 以及 ``worker_info``。用 ``cfg.seed + seed_offset`` 初始化随机种子，避免不同 rank 采出完全相同的轨迹。
- ``reset(seed=None, options=None)``：重置全部 ``num_envs`` 个实例并返回 ``(obs, info)``，``obs`` 中每个张量的首维均为 ``num_envs``\ （本例中 ``states`` 的形状为 ``[num_envs, 4]``\ ）。
- ``step(actions)``：接收形状为 ``[num_envs, action_dim]`` 的动作，返回 ``(obs, reward, terminated, truncated, info)``，其中 ``reward`` 为形状 ``[num_envs]`` 的浮点张量，``terminated`` 与 ``truncated`` 为形状 ``[num_envs]`` 的布尔张量。
- ``num_envs``、``total_num_group_envs`` 与 ``device``：供 ``EnvWorker`` 及封装器读取，用于批处理、GRPO 分组索引和设备放置。

.. note::

   输出多步动作块的具身策略会调用环境的 ``chunk_step(chunk_actions)``\ （完整实现和 ``auto_reset`` 处理可参考 ``rlinf/envs/sim/maniskill/maniskill_env.py``\ ）。

2. 支持状态卸载（可选）
-----------------------

如果 GPU 模拟器需要与 actor 或 rollout worker 共享显存，可以实现 ``get_state()`` 和 ``load_state()`` 将模拟状态与随机数状态序列化到 CPU 内存并按需恢复（完整代理模式见 ``rlinf/envs/sim/maniskill/maniskill_offload_env.py`` 中的 ``EnvOffloadMixin`` 和 ``ManiskillOffloadEnv``\ ）：

.. code-block:: python

   import io
   import torch


   class PointReachOffloadEnv(PointReachEnv):
       def get_state(self) -> bytes:
           state = {
               "pos": self.pos.cpu(),
               "target": self.target.cpu(),
               "elapsed_steps": self.elapsed_steps.cpu(),
               "rng_state": self._generator.get_state(),
           }
           buffer = io.BytesIO()
           torch.save(state, buffer)
           return buffer.getvalue()

       def load_state(self, state_buffer: bytes) -> None:
           state = torch.load(
               io.BytesIO(state_buffer), map_location="cpu", weights_only=True
           )
           self.pos = state["pos"].to(self._device)
           self.target = state["target"].to(self._device)
           self.elapsed_steps = state["elapsed_steps"].to(self._device)
           self._generator.set_state(state["rng_state"])

3. 注册环境并适配动作格式
-------------------------

注册 ``env_type`` 后，RLinf 即可在配置中识别该环境类型，且只在选中时才导入可选模拟器依赖。``register_env`` 既支持直接传入 ``gym.Env`` 子类，也支持传入延迟加载函数 ``loader(env_cfg)``。

如果模拟器直接使用 policy 输出的动作，省略 ``prepare_actions`` 即可，RLinf 会原样传入。按代码存放位置选择注册方式：

.. tab-set::

   .. tab-item:: 主仓库内注册（In-Tree）
      :sync: ext-in-tree

      在 ``rlinf/envs/__init__.py`` 的 ``_register_builtin_envs`` 中用 ``register_env`` 注册延迟加载函数与可选动作转换函数（通用动作转换辅助函数可放在 ``rlinf/envs/action_utils.py``\ ）：

      .. code-block:: python

         def _load_point_reach(_env_cfg):
             from rlinf.envs.sim.point_reach.point_reach_env import PointReachEnv

             return PointReachEnv


         def _prepare_point_reach(*, raw_chunk_actions, action_scale=1.0, **_kwargs):
             import numpy as np

             return np.clip(raw_chunk_actions * action_scale, -1.0, 1.0)


         SupportedEnvType.POINT_REACH = register_env(
             "point_reach",
             _load_point_reach,
             prepare_actions=_prepare_point_reach,
             force=True,
         )

   .. tab-item:: 外部仓库注册（Out-of-Tree）
      :sync: ext-out-of-tree

      先通过 ``pip install -e .`` 安装外部包（或将其父目录加入 ``PYTHONPATH``\ ），再在包内定义 ``register()`` 函数，让 RLinf 在校验配置和创建 env worker 前自动注册（详见 :ref:`out-of-tree-extensions`\ ）：

      .. code-block:: python

         # my_pkg/rlinf_ext.py
         import numpy as np

         from rlinf.envs import register_env


         def load_point_reach(env_cfg):
             from my_pkg.point_reach_env import PointReachEnv

             return PointReachEnv


         def prepare_point_reach_actions(raw_chunk_actions, action_scale=1.0, **_kwargs):
             return np.clip(raw_chunk_actions * action_scale, -1.0, 1.0)


         def register():
             register_env(
                 "point_reach",
                 load_point_reach,
                 prepare_actions=prepare_point_reach_actions,
             )

      启动前导出模块路径：

      .. code-block:: bash

         export PYTHONPATH="/path/to/ext_parent:${PYTHONPATH}"
         export RLINF_EXT_MODULE=my_pkg.rlinf_ext

如果模拟器不支持挂起和恢复，传入 ``supports_offload=False``；需要自定义配置校验或覆盖内置环境时，传入 ``validate_cfg`` 或 ``force=True``\ （完整参数见 :doc:`../reference/api/env`\ ）。

4. 添加 Hydra 配置预设
----------------------

在 ``examples/embodiment/config/env/point_reach.yaml`` 中创建静态默认配置：

.. code-block:: yaml

   env_type: point_reach
   total_num_envs: 8
   group_size: 4
   max_episode_steps: 50
   seed: 42
   auto_reset: true
   ignore_terminations: false

   video_cfg:
     save_video: false
     video_base_dir: ${runner.logger.log_path}/video/train

在具身 RL YAML 配置的 defaults 列表中引用该预设（``- env/point_reach@env.train``\ ），或在命令行直接覆盖（外部仓库环境需先导出 ``RLINF_EXT_MODULE``\ ）：

.. code-block:: bash

   RLINF_EXT_MODULE=my_pkg.rlinf_ext bash examples/embodiment/run_embodiment.sh <config_name> env@env.train=point_reach

5. 在本地 CPU 上验证
--------------------

启动 Ray 训练前，运行下面的脚本验证注册、``prepare_actions``、``reset`` 与 ``step``。如果已导出 ``RLINF_EXT_MODULE``，可省去下方内联的 ``register_env`` 调用：

.. code-block:: python

   import numpy as np
   import torch
   from omegaconf import OmegaConf

   from rlinf.envs import SupportedEnvType, get_env_cls, register_env
   from rlinf.envs.action_utils import prepare_actions
   from rlinf.envs.sim.point_reach.point_reach_env import (  # 外部包改为 from my_pkg.point_reach_env
       PointReachEnv,
   )

   register_env(
       "point_reach",
       PointReachEnv,
       prepare_actions=lambda raw_chunk_actions, action_scale=1.0, **_kwargs: np.clip(
           raw_chunk_actions * action_scale, -1.0, 1.0
       ),
       force=True,
   )
   assert SupportedEnvType("point_reach").value == "point_reach"

   cfg = OmegaConf.create(
       {
           "env_type": "point_reach",
           "total_num_envs": 8,
           "group_size": 4,
           "max_episode_steps": 50,
           "seed": 42,
       }
   )
   env_cls = get_env_cls(cfg.env_type, cfg)
   env = env_cls(cfg, num_envs=cfg.total_num_envs)

   obs, info = env.reset(seed=42)
   assert obs["states"].shape == (8, 4) and info == {}

   raw_chunk = np.full((env.num_envs, 1, 2), 2.0, dtype=np.float32)
   prepared = prepare_actions(
       raw_chunk_actions=raw_chunk,
       env_type=cfg.env_type,
       model_type="mlp_policy",
       num_action_chunks=1,
       action_dim=2,
   )
   assert np.allclose(prepared, 1.0)

   next_obs, reward, terminated, truncated, step_info = env.step(prepared[:, 0])
   assert next_obs["states"].shape == (8, 4)
   assert reward.shape == (8,) and reward.dtype == torch.float32
   assert terminated.shape == (8,) and terminated.dtype == torch.bool
   assert truncated.shape == (8,) and truncated.dtype == torch.bool
   assert "distance" in step_info and "success" in step_info
   assert env.total_num_group_envs == 2 and env.device == torch.device("cpu")
   print("PointReachEnv check passed:", env.num_envs, env.device)

预期输出：

.. code-block:: text

   PointReachEnv check passed: 8 cpu
