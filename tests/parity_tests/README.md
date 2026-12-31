# Automated Testing

The RLinf automated testing toolkit batch-runs embodied training experiments, detects run status, and performs automatic baseline comparison analysis. It supports automatic sequential execution, automatic Python environment switching, and log-based completion/crash detection.

## Environment and Configuration

### Task List

Define the experiments to run in the `TASKS` array in [`run_all.sh`](run_all.sh). Each entry has the format `ENV_NAME MODEL_NAME VENV_NAME YAML_ARG T_NODES T_STEPS T_SAVE`:

- `ENV_NAME` — environment name (e.g. `maniskill_libero`, `behavior`, `isaaclab`, `metaworld`, `calvin`)
- `MODEL_NAME` — model name (e.g. `openvla`, `openvla-oft`, `openpi`, `gr00t`, `mlp`)
- `VENV_NAME` — virtual environment name under `VENV_BASE_DIR` (typically matches `MODEL_NAME`; override per-task when needed)
- `YAML_ARG` — corresponding YAML configuration file name
- `T_NODES` — number of nodes required
- `T_STEPS` — total training steps
- `T_SAVE` — save interval (`-1` means no checkpoint saving)

Example:

```bash
TASKS=(
    "maniskill_libero openvla-oft openvla-oft maniskill_ppo_openvlaoft 1 100 -1"
    "maniskill_libero openpi openpi libero_goal_ppo_openpi 1 100 -1"
    "maniskill_libero openpi openpi maniskill_ppo_mlp 1 100 -1"
)
```

### Python Environments and Model Assets

Install the corresponding Python virtual environments and update `VENV_BASE_DIR` in `run_all.sh`:

```bash
# Install a single model+environment combination
# --venv = <parent_dir>/<venv_name>; the parent dir is the install location
# and the trailing segment is the venv name (should match MODEL_NAME).
bash requirements/install.sh embodied --model openvla --env maniskill_libero --venv /workspace/venv/openvla

# Point VENV_BASE_DIR at the directory holding your venvs
export VENV_BASE_DIR="/path/to/venvs"
```

`VENV_BASE_DIR` should follow the layout used by the official RLinf images — one subdirectory per `VENV_NAME`, each a standard Python virtual environment:

```text
/path/to/venvs/
├── openvla/bin/activate
├── openvla-oft/bin/activate
├── openpi/bin/activate
└── ...
```

Download model weights and asset files, then update paths in the YAML configs:

```bash
# Model weights
hf download gen-robot/openvla-7b-rlvla-warmup --local-dir openvla-7b-rlvla-warmup

# ManiSkill assets
hf download --repo-type dataset RLinf/maniskill_assets --local-dir ./assets
```

> Tip: instead of downloading model weights and LoRA checkpoints by hand, you can ask a coding agent (e.g. Claude Code) to scan every YAML config referenced by `run_all.sh`, collect all `model.*` paths and `lora_path` entries, and download/place them automatically under `/workspace/models/`.

### Baseline Logs Directory

Baseline comparison is driven by `BASELINE_DIR` in [`run_all.sh`](run_all.sh), which defaults to `$REPO_PATH/logs_baseline`. Before running the tests, create this directory and populate it with a reference (baseline) run log for **every** experiment listed in `TASKS`; missing baselines are skipped with a warning and no similarity metric is produced for that task.

Layout — one subdirectory per experiment, whose name **ends with** `-<YAML_ARG>`, containing a `run_embodiment.log` file:

```text
$REPO_PATH/logs_baseline/
├── 2025-01-15_10-00-00-maniskill_ppo_openvla/
│   └── run_embodiment.log
├── 2025-01-15_11-00-00-libero_goal_ppo_openpi/
│   └── run_embodiment.log
├── 2025-01-15_12-00-00-maniskill_ppo_mlp/
│   └── run_embodiment.log
└── ...
```

The `<YAML_ARG>` suffix must match the fourth field of the corresponding `TASKS` entry exactly (that's how `_find_baseline_log` in [`compare_baseline.py`](compare_baseline.py) locates the reference run). Any prefix (timestamp, run id, machine name, …) is fine — only the trailing `-<YAML_ARG>` matters.

To generate baselines, run `run_all.sh` once on a known-good commit, then copy the produced experiment directories from `$REPO_PATH/logs/` into `$REPO_PATH/logs_baseline/`. To point at a different location, edit `BASELINE_DIR` in [`run_all.sh`](run_all.sh).

## Running the Tests

Start automated testing:

```bash
bash ./tests/parity_tests/run_all.sh
```

`run_all.sh` accepts `--similarity-method` to choose the baseline-comparison metric (default `pearson`). Available options: `spearman`, `mse`, `mae`, `cosine`, `dtw`, `all`:

```bash
bash ./tests/parity_tests/run_all.sh --similarity-method pearson
```

Execution flow: the node runs each task sequentially, checking logs to decide whether the threshold has been reached or the run has crashed. If the threshold is reached, the task is skipped; if all runs crashed, it is marked failed; otherwise the matching virtual environment is activated and training begins. After all tasks complete, a final summary is printed and automatic log analysis, curve plotting, and baseline comparison are performed.

## Output

After all tasks complete, a final summary is printed:

```text
=========================================================
                    FINAL SUMMARY
=========================================================
Total tasks:        6
Success:            4
Skipped (crashed):  2
=========================================================
```

A detailed running summary is also generated, showing each task's status. Comparison analysis runs automatically, producing a `success_once` curve plot under `logs/` along with similarity metrics against the baseline.

## Pi0.5 parity with vLLM-Omni

Run this check on one CUDA or ROCm GPU with separate RLinf OpenPI and vLLM-Omni
Python environments (Python 3.10 or newer). The RLinf environment also needs
PyArrow, Pillow and SentencePiece. Use a vLLM-Omni checkout matching its environment. The
reference run used vLLM-Omni revision
`119044e4754673a77f6ea440a6a66027e27298f3` with vLLM 0.34.0.

Download the checkpoint, tokenizer, and two LIBERO episodes from the
repository root:

```bash
hf download RLinf/RLinf-Pi05-LIBERO-SFT model.safetensors \
  --revision 45ccfcc4e28634f1576ebf78cab0fbe2fd82432d --local-dir ./pi05-checkpoint
hf download RLinf/openpi_tokenizer big_vision/paligemma_tokenizer.model \
  --revision befaa248e4f82954b625a421658f933dfd1a97a0 --local-dir ./pi05-tokenizer
hf download physical-intelligence/libero --repo-type dataset \
  --revision a4336d589d589045d1c56423ffdf3b88a0e19b1f --local-dir ./pi05-libero \
  meta/tasks.jsonl data/chunk-000/episode_000000.parquet data/chunk-000/episode_000100.parquet
```

Use the RLinf OpenPI environment to launch the check. Both output paths
should have existing parent directories and be distinct from the inputs.

```bash
python tests/parity_tests/check_pi05_omni.py run \
  --checkpoint-dir ./pi05-checkpoint \
  --tokenizer ./pi05-tokenizer/big_vision/paligemma_tokenizer.model \
  --libero-root ./pi05-libero \
  --omni-python /path/to/omni-env/bin/python --omni-src /path/to/vllm-omni \
  --rlinf-pytorch-numerics --atol 0.00001 --rlinf-batch-atol 0.00001 --omni-batch-atol 0.00001 --reorder-atol 0.000001 \
  --output ./pi05-parity.json --reference-output ./pi05-reference.npz
```

The check uses frame 0 of episodes 0 and 100 from
[Physical Intelligence's LIBERO dataset](https://huggingface.co/datasets/physical-intelligence/libero).
Both samplers receive the same prepared camera and prompt tensors and per-sample
noise. They run three eager FP32 denoising steps, with matmul precision set to
`highest` after model construction, and return ten action steps with 32 model
dimensions each. The report separates matched batch sizes (one and two),
single-vs-batch drift for each backend, and output order after input reversal.

The command reports mean and maximum absolute error. It exits with status 1
when an error exceeds its tolerance. To test the default RLinf numerics,
omit `--rlinf-pytorch-numerics` and keep `--atol 0.00001` in `run`.
On this two-frame fixture with RLinf `6f7d569a` and an RTX 6000 Ada, the
maximum cross-backend error across both batch sizes was `7.45e-7` with the
default numerics and `7.15e-7` with native OpenPI PyTorch numerics.
The report and reference bundle record the effective RLinf setting. Use a
distinct output path for each mode to retain both bundles. BF16 rollouts
and actor log-probability recomputation require separate tolerances.

The report is replaced for each run. A failed comparison leaves an existing
reference bundle in place. Use the reference
SHA-256 in a successful report to identify the new bundle. This check covers the model sampler. Serving, SDE traces,
training, and real robot behavior require separate tests.

To regenerate the reference without a vLLM-Omni checkout, use
`reference` with the same checkpoint, tokenizer and LIBERO paths. It checks
RLinf's batch-size drift and sample order before exporting and reports
`status: exported` on success:

```bash
python tests/parity_tests/check_pi05_omni.py reference \
  --checkpoint-dir ./pi05-checkpoint \
  --tokenizer ./pi05-tokenizer/big_vision/paligemma_tokenizer.model \
  --libero-root ./pi05-libero --rlinf-pytorch-numerics --rlinf-batch-atol 0.00001 --reorder-atol 0.000001 \
  --output ./pi05-reference.json --reference-output ./pi05-reference.npz
```

Load the bundle with `numpy.load(path, allow_pickle=False)`. Its `input_*`
arrays have batch rows in episode order. `input_images` is FP32
`(batch, camera, C, H, W)` in `[-1, 1]`, in the camera order stored in the
metadata. Omni consumes the images, camera masks, tokens, token mask and
noise. The LIBERO profile uses plain task tokens without discretized state.
`rlinf_singles` stacks the two
B=1 results in the same order, `rlinf_batch` holds the B=2 result, and
`rlinf_swapped` holds the B=2 result for reversed input rows. The scalar
`metadata` field contains JSON with model, input, code and runtime
provenance. The input hash covers each tensor's unprefixed name, dtype,
shape, and C-order bytes. The report also records the bundle SHA-256 and
whether the model source has local changes. For a shareable reference,
use committed RLinf model code so the recorded Git revision identifies it.
