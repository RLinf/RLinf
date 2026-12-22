# RUA-R1 Training Guide (`examples/agent/rpent`)

This directory provides the training entry point (`train.py`), dataset preparation utility (`prepare_tasks.py`), and Hydra configuration suite (`config/`) for **RUA-R1** in **[RLinf](https://github.com/RLinf/RLinf)**. It implements **DAGPO** (Decoupled Asynchronous Group Policy Optimization) and the RL compute side of **RUA-Infra**, pairing with **[`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)** (`robots/rl/`) for **RUA-Harness**, disaggregated simulator pools, evaluation, and physical robot deployment.

## Architecture & Scope

RUA-R1 scales demonstration-free online RL directly on `Qwen3.8-27B` across seven heterogeneous simulators using a two-stage curriculum:

- **Stage 1 (Foundational 3D Grounding, Steps 1–65)**: 5 single-arm and continuous-brushwork simulators (`libero`, `robolab`, `maniskill`, `metaworld`, `robopaint`) to internalize canonical base-frame geometry, RGB-D unprojection, and chunked physical control.
- **Stage 2 (Multi-Embodiment Frontier Expansion, Steps 66–200)**: All 7 simulators (adding bimanual `robotwin` and articulated `robodojo`, plus `libero_10` and RoboPaint Stage 2) with hierarchical frontier difficulty sampling and dynamic per-simulator batch quotas.
- **Zero-Shot Evaluation**: Two strictly unseen simulation benchmarks (`liberopro` and `robouniverse`) plus physical robots, hosted in [`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1).

## Prerequisites

1. **Paired branches**: Check out `RLinf:reproduce/rua-r1` and `RPent:reproduce/rua-r1` with an RLinf training environment providing Megatron-LM and SGLang (`0.5.22+` recommended for 128-GPU SessionServer + NEXTN MTP runs; `0.5.12.post1` supported for legacy 4B / 80-GPU configs).
2. **External models and assets**: Prepare your HuggingFace base checkpoint (`Qwen3.8-27B`, or `Qwen3.5-4B` for single-node verification), frozen SAM 3 weights, and simulator assets in the paired RPent node environment.
3. **Environment variables**:

| Variable | Purpose |
| :--- | :--- |
| `RPENT_ROOT` | Workspace root containing `repos/{RLinf,RPent}`, `data/<env>/`, `models/`, and `runs/`. |
| `RPENT_MODEL_PATH` | Path to the base HuggingFace checkpoint (`Qwen3.8-27B` or `Qwen3.5-4B`). |
| `RPENT_ENV_HOST` | Hostname or IP of the simulator pool routers for multi-node training (default `127.0.0.1`). |
| `RPENT_STAGE_ROOT` | *(128-GPU `sgl0522_session_mtp` overlay)* Local runtime root containing `envs/rlinf_sgl0522/bin`, `envs/cuda13_home`, and `Megatron-LM` (or override `RPENT_PATH` / `CUDA_HOME` / `RPENT_PYTHONPATH` directly). |

## Quick Start

### 1. Prepare Task JSONL Datasets

Generate training task pools under `${RPENT_ROOT}/data/<env>/` with `prepare_tasks.py`. Four environments (`libero`, `metaworld`, `maniskill`, `robolab`) generate directly from bundled catalogs or installed simulator packages; `robotwin`, `robodojo`, and `robopaint` take external seed tables or task catalogs as noted below.

```bash
# LIBERO (3 suites for Stage 1, plus LIBERO-Long for Stage 2)
python examples/agent/rpent/prepare_tasks.py --output-dir "${RPENT_ROOT}/data/libero"
python examples/agent/rpent/prepare_tasks.py --libero-10 --output-dir "${RPENT_ROOT}/data/libero"

# MetaWorld ML45 training split (run inside the MetaWorld environment)
python examples/agent/rpent/prepare_tasks.py --metaworld --seeds 0-49 --output-dir "${RPENT_ROOT}/data/metaworld"

# RoboLab (catalog bundled in RPent) and ManiSkill (catalog bundled in RLinf)
python examples/agent/rpent/prepare_tasks.py \
  --robolab-catalog "${RPENT_ROOT}/repos/RPent/robots/robolab/task_catalog.json" \
  --seeds 0-19 --output-dir "${RPENT_ROOT}/data/robolab"
python examples/agent/rpent/prepare_tasks.py --maniskill --seeds 0-49 --output-dir "${RPENT_ROOT}/data/maniskill"

# RoboTwin (requires external training seed table JSON)
python examples/agent/rpent/prepare_tasks.py \
  --robotwin-seeds /path/to/robotwin_seed_table.json \
  --output-dir "${RPENT_ROOT}/data/robotwin"

# RoboDojo (requires external task/RoboDojo/config directory; layouts 0-19 for training)
python examples/agent/rpent/prepare_tasks.py \
  --robodojo /path/to/RoboDojo/config --layouts 0-19 \
  --output-dir "${RPENT_ROOT}/data/robodojo"

# RoboPaint (requires external Stage 1 / Stage 2 JSONL catalogs and image dataset)
python examples/agent/rpent/prepare_tasks.py \
  --robopaint-catalog /path/to/robopaint_stage1_catalog.jsonl \
  --output-dir "${RPENT_ROOT}/data/robopaint/stage1"
```

### 2. Start Simulator & SAM 3 Pools

In your paired **`RPent:reproduce/rua-r1`** checkout, launch the supervised simulator pools and SAM 3 service using a template from `robots/rl/deploy/` (see [`RPent/robots/rl/README.md`](https://github.com/RLinf/RPent/blob/reproduce/rua-r1/robots/rl/README.md)):

```bash
PYTHONPATH="${RPENT_ROOT}/repos/RPent" \
  python -m robots.rl.deploy.serve --config /path/to/sim_services.yaml
```

Confirm each active pool returns `{"ok": true, ...}` from `GET /health`.

### 3. Single-Node Verification (`Qwen3.5-4B`)

Run a 2-step collocated asynchronous GRPO check on one 8-GPU node (4 GPUs for RL, 4 GPUs for simulators and SAM 3) before launching multi-node jobs:

```bash
export RPENT_ROOT=/path/to/rpent_ppo
export RPENT_MODEL_PATH=/path/to/Qwen3.5-4B
export PYTHONPATH="${RPENT_ROOT}/repos/RLinf:${RPENT_ROOT}/repos/RPent:/opt/venv/reason/Megatron-LM"

python examples/agent/rpent/train.py \
  --config-name train_qwen3.5_4b_rpent_async_grpo \
  runner.max_steps=2 \
  runner.save_interval=1
```

**Expected output**: `validate_weight success` on rollout ranks, `Global Step: 2/2`, TensorBoard metrics under `${runner.output_dir}/${runner.experiment_name}/tensorboard`, and checkpoints under `checkpoints/global_step_1/{actor,data}`.

### 4. Two-Stage RUA-R1 Training (`Qwen3.8-27B`)

```bash
export RPENT_ROOT=/path/to/rpent_ppo
export RPENT_STAGE_ROOT=/path/to/rpent_stage
export RPENT_ENV_HOST=<ROUTER_HOST_IP>
export RPENT_MODEL_PATH="${RPENT_ROOT}/models/Qwen3.8-27B"
export PYTHONPATH="${RPENT_ROOT}/repos/RLinf:${RPENT_ROOT}/repos/RPent:/opt/venv/reason/Megatron-LM"

# Stage 1: 5 environments, Steps 1 -> 65 (80 GPUs)
python examples/agent/rpent/train.py \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu

# Stage 2: 7 environments, Steps 66 -> 120 (80 GPUs; actor-only resume from Stage 1 global_step_65)
python examples/agent/rpent/train.py \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu \
  runner.resume_dir=/path/to/handoff_from_stage1/global_step_65

# Stage 2 continuation: 7 environments, Steps 121 -> 200 (128 GPUs, SGLang 0.5.22 + SessionServer + MTP)
python examples/agent/rpent/train.py \
  --config-name train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu \
  runner.resume_dir=/path/to/checkpoints/global_step_120
```

> **Cross-stage checkpoint handoff**: When moving from Stage 1 (5 environments) to Stage 2 (7 environments), place only `actor/` inside the handoff directory (omitting `data/data.pt`) so Megatron restores model and optimizer state while `RolloutBuffer` resets cleanly for the expanded environment mix.

### 5. Evaluation & Real-Robot Deployment

Nine-benchmark simulation evaluation (`2,464` valid episodes) and zero-shot physical robot deployment live in [`RPent:reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) under `robots/rl/eval/` and `robots/rl/real_robot/`.

---

## Reference

<details>
<summary>Training Config Matrix & Optional Overrides (<code>examples/agent/rpent/config/</code>)</summary>

| Config | Scale | Simulators | Role |
| :--- | :--- | :--- | :--- |
| `train_qwen3.8_27b_rpent_async_base.yaml` | Base | — | Shared 27B DAGPO defaults (3-policy TIS + IcePop `[0.2, 5.0]`, Dr.GRPO, 48k dynamic compaction `keep=6/2/2`, `max_new_tokens=8192`, `lr=1e-6`). |
| `train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu.yaml` | 64 RL + 16 Sim | 5 (`robolab`, `robopaint` S1, `maniskill`, `libero`, `metaworld`) | Stage 1 foundational 3D grounding (Steps 1–65). |
| `train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu.yaml` | 64 RL + 16 Sim | 7 (`+robotwin`, `+robodojo`, `libero_10`, `robopaint` S1+S2) | Stage 2 multi-embodiment expansion (Steps 66–120). |
| `train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml` | 128 RL + 8 Sim nodes | 7 (same mix) | Stage 2 continuation (Steps 121–200) using `rpent_infra=sgl0522_session_mtp`. |
| `train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_rua_r1_128gpu.yaml` | 128 RL + 6 Sim nodes | 7 (`robopaint` S2+S3) | Optional Sim2Real perturbation hardening. |
| `train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu.yaml` | 128 RL + 8 Sim nodes | 1 (`libero`) | Compute-matched 1-simulator scaling ablation (65 steps). |
| `train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu.yaml` | 128 RL + 8 Sim nodes | 2 (`libero`, `robodojo`) | Compute-matched 2-simulator scaling ablation (65 steps; uses a 2-task RoboDojo subset JSONL). |
| `train_qwen3.5_4b_rpent_grpo.yaml` / `train_qwen3.5_4b_rpent_async_grpo.yaml` | 1 node (4 RL + 4 Sim) | 2 (`libero`, `robotwin`) | Single-node 4B sync/async verification. |

Key Hydra CLI switches:
- **Off-policy correction**: `rpent_algo=tis` (default, 3-policy TIS + IcePop `[0.2, 5.0]`) vs. `rpent_algo=bypass`.
- **Runtime infra**: `rpent_infra=sgl0522_session_mtp` (128-GPU default) vs. `rpent_infra=channel_legacy`.
- **Optional Stage 2 cosine LR schedule**: YAML configs default to constant `1.0e-6`; to enable cosine decay (`1.0e-6 -> 1.5e-7`) on Stage 2 resume, pass:
  `actor.lr_sched.lr_decay_style=cosine actor.lr_sched.min_lr=1.5e-7 actor.lr_sched.lr_decay_iters=320 +actor.lr_sched.use_checkpoint_opt_param_scheduler=false +actor.lr_sched.override_opt_param_scheduler=true`.

</details>

<details>
<summary>Unit Tests</summary>

```bash
# Config & path hygiene check (CPU only)
PYTHONPATH="/path/to/RLinf" \
  pytest tests/unit_tests/rpent_rl/test_rlinf_rpent_path_hygiene.py -q

# Full RUA-R1 RLinf unit test suite (inside the RL training environment)
PYTHONPATH="/path/to/RLinf:/path/to/RPent:/path/to/Megatron-LM" \
  pytest tests/unit_tests/rpent_rl/ tests/unit_tests/test_rollout_buffer.py -q
```

</details>

## Explore RLinf & RPent

- **[RLinf (`main`)](https://github.com/RLinf/RLinf)** — Open-source RL infrastructure for Embodied and Agentic AI ([Docs](https://rlinf.readthedocs.io/en/latest/) · [Paper](https://arxiv.org/abs/2509.15965) · [HuggingFace](https://huggingface.co/RLinf)).
- **[RPent (`main`)](https://github.com/RLinf/RPent)** — Service-oriented, composable agentic infrastructure for the physical world ([Docs](https://rpent.readthedocs.io/en/latest/) · [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html) · [RUA-R1 Branch](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)).
