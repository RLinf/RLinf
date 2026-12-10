EXPO
====

EXPO ranks action chunks from a frozen policy alongside bounded edits of those chunks. Both training and evaluation sample the edits and the critic pair. For launch commands, see :doc:`FlexRLT <../../examples/embodied/flexrlt>`.

The ManiSkill presets draw 8 proposals and edit each one. Two of the 10 target critics score all 16 choices using the smaller Q value. Rollout executes the highest-scoring chunk. The critic target sums the rewards in the executed chunk and applies ``algorithm.gamma`` once. A second, independently sampled pair evaluates the next action. For terminal chunks, the target contains only the observed rewards. A time limit permits bootstrapping when ``algorithm.bootstrap_time_limits`` is true.

The actor edits the executed replay action. It minimizes the temperature-weighted log probability of the edit minus the mean online Q value. The temperature uses the same conditional distribution. The critic backup excludes entropy (``algorithm.backup_entropy: false``).

Each coordinate’s edit bound comes from ``actor.model.actor_head.edit_scale``. For EEF actions the bound applies in normalized coordinates. The log density accounts for the tanh transform and edit scale. With ``algorithm.entropy_tuning.target_entropy: null``, the target sums :math:`\log s_i - 0.5` over the chunk, where :math:`s_i` is the bound for coordinate :math:`i`.
