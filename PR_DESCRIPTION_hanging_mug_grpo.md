# Add RoboTwin `hanging_mug` GRPO recipe for LingBotVLA 2.0

## Description

Add a Hydra-native GRPO training recipe for the RoboTwin `hanging_mug` task with LingBotVLA 2.0. The new configuration is self-contained within RLinf's existing `examples/embodiment/config` layout and does not depend on local shell scripts, private absolute paths, or machine-specific overrides.

The existing PPO recipe remains available as the baseline. This change adds a group-relative alternative that uses eight rollouts per group and trains the action expert without a value head.

## What changed

### New environment configuration

Added [`examples/embodiment/config/env/robotwin_hanging_mug.yaml`](../examples/embodiment/config/env/robotwin_hanging_mug.yaml), which defines:

- RoboTwin task: `hanging_mug`
- `aloha-agilex` embodiment
- D435 head and wrist cameras
- RGB and qpos observations
- custom relative rewards
- 900-step rollout and episode limits
- configurable assets through `ROBOTWIN_ASSETS_PATH`
- train/evaluation video output under the RLinf logger path
- task-level domain-randomization and data-collection settings

The environment file is separated from the algorithm recipe so that it can be reused by future PPO or other policy configurations.

### New GRPO training configuration

Added [`examples/embodiment/config/robotwin_hanging_mug_grpo_lingbotvlav2.yaml`](../examples/embodiment/config/robotwin_hanging_mug_grpo_lingbotvlav2.yaml), which configures:

- GRPO advantages with `group_size: 8`
- four rollout epochs and 64 training environments
- `global_batch_size: 256`
- actor and replay micro-batch size of 16
- LingBotVLA 2.0 with FSDP2 and gradient checkpointing
- no critic and no value head (`add_value_head: false`)
- bf16 rollout/FSDP computation with fp32 trainable actor weights
- token-level log-probability and entropy accounting
- log-probability recomputation checks
- evaluation with fixed reset state IDs and dedicated evaluation videos

### Training and evaluation entry point

The recipe is launched through the repository's existing embodied training entry point:

```bash
cd /path/to/r-linf-20261201
export ROBOTWIN_ASSETS_PATH=/path/to/robotwin/assets
python3 examples/embodiment/train_embodied_agent.py \\
  --config-name robotwin_hanging_mug_grpo_lingbotvlav2
```

Model-specific checkpoint, tokenizer, LingBotVLA configuration, normalization statistics, and other experiment paths should be supplied through the normal Hydra/environment configuration used by the target deployment. No private path is embedded in the new task environment YAML.

For an evaluation-only run, set `runner.only_eval: true` and provide `runner.ckpt_path` through a local override or an experiment-specific wrapper configuration.

## PPO vs. GRPO comparison

The attached comparison is an early, truncated diagnostic snapshot for RLinf 8B on RoboTwin `hanging_mug` (global steps 0–30). PPO contains 50 steps and GRPO contains 31/50 steps at the time of collection. The curves should therefore be read as a training-health and metric-behavior comparison, not as a final benchmark claim.

![RoboTwin hanging_mug PPO vs GRPO metrics](pr_assets/ppo_vs_grpo_metrics.webp)

The plot compares normalized chunk reward, success rate, rollout reward, loss-mask fraction, actor losses and ratios, KL, gradient norm, timing, rollout advantages, and trajectory counts. In this snapshot:

- GRPO uses `global_batch_size=256`, `group_size=8`, and no critic.
- PPO uses the existing baseline setup with `global_batch_size=128`, `group_size=1`, and GAE plus critic.
- `env/success_once` is the task success-rate signal and is equal to `env/return` for this environment.
- `env/num_trajectories` remains stable for both runs, while GRPO has higher rollout and training wall time because it evaluates multiple samples per group.
- The data is truncated at global step 30 and should not be interpreted as a converged PPO-versus-GRPO result.

## Motivation and context

RoboTwin task environments and training recipes should be reproducible from the repository's native Hydra configuration structure. Keeping the task environment in a reusable `env/` YAML and the algorithm/model/placement settings in a separate top-level YAML makes the recipe easier to review, reuse, and extend.

This change provides a GRPO counterpart for the existing PPO-style LingBotVLA 2.0 examples while keeping the PPO baseline unchanged.

## How has this been tested?

- Parsed both new YAML files successfully with PyYAML.
- Compared the copied configuration files byte-for-byte against the source files.
- Verified that the new files are registered as the only untracked changes in the RLinf checkout.
- Ran the repository route check: the code check reported no findings; the code check was skipped because `pre-commit` is not installed.
- The documentation check could not run because the repository `.docs-venv` is missing `pip`/`docutils`.
- A full RoboTwin training run was not performed in this environment because it requires the simulator assets, LingBotVLA checkpoints, and the target accelerator setup.

## Files

- `examples/embodiment/config/env/robotwin_hanging_mug.yaml`
- `examples/embodiment/config/robotwin_hanging_mug_grpo_lingbotvlav2.yaml`
- `pr_assets/ppo_vs_grpo_metrics.webp`

AI assistance was used for implementation, configuration review, and verification.
