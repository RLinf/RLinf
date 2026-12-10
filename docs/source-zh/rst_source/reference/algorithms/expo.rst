EXPO
====

EXPO 将冻结模型给出的动作块和小幅修正后的动作块放在一起评分，执行得分最高的一组。训练和评测都会随机采样修正量和 critic 组合。运行示例见 :doc:`FlexRLT <../../examples/embodied/flexrlt>`。

ManiSkill 配置每次采样 8 组候选动作，每组再产生 1 个修正版。从 10 个目标 critic 中抽出 2 个，以两者较小的 Q 值为这 16 组动作打分。训练 critic 时，先累加已执行动作块的奖励，再独立抽取 2 个目标 critic 估计下一动作的价值，折扣 ``algorithm.gamma`` 只乘一次。任务终止后不再累加后续价值；因超时结束时，``algorithm.bootstrap_time_limits`` 决定是否保留这一项。

actor 学习修正回放中实际执行的动作。它的目标是提高在线 critic 的平均 Q 值，同时用熵温度调节修正量的随机性。温度更新使用同一条件分布。计算 critic 目标时，配置取 ``algorithm.backup_entropy: false``。

每个坐标的修正上限取自 ``actor.model.actor_head.edit_scale``，末端控制使用归一化坐标。计算对数概率时计入 tanh 变换和缩放因子。配置为 ``algorithm.entropy_tuning.target_entropy: null`` 时，对整个动作块逐坐标累加 :math:`\log s_i - 0.5` 得到目标熵，其中 :math:`s_i` 是第 :math:`i` 个坐标的修正上限。
