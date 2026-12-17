# mjlab Deployment Toolkit

Utilities for exporting RLinf-trained `mjlab` MLP policies to standalone ONNX files and verifying custom hardware (Feetech HD-1910 Microduck) checkpoints in pure MuJoCo before real-robot deployment.

## Export an Actor Checkpoint to ONNX

Install `onnx` in your active environment if it is not already installed (`uv pip install "onnx>=1.20.1"`), then run from the repository root (where `<train_log_path>` is the training run directory, such as `./logs/<timestamp>-mjlab_microduck_ppo_mlp`):

```bash
PYTHONPATH=$(pwd) python3 toolkits/mjlab/export_onnx.py \
    --ckpt <train_log_path>/mjlab_microduck_ppo_mlp/checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt \
    --output microduck_walk.onnx \
    --opset 17
```

The exported graph fuses the running observation normalizer into the deterministic actor, taking `obs` (`[1, 61]`) and returning `actions` (`[1, 14]`). Using `--opset 17` keeps compatibility with ARM64 `onnxruntime` builds on edge boards.

## Verify an HD-1910 Checkpoint in Pure MuJoCo

Run the standalone 50 Hz closed-loop verifier to check upright ankle preload, push recovery, walking speed tracking, and tilt under matched HD-1910 actuator dynamics (defaults to `kp=3.5`, `kd=0.22`, and `15 ms` pure command delay; sweep with `--kp`, `--kd`, and `--delay-substeps`):

```bash
PYTHONPATH=$(pwd) python3 toolkits/mjlab/verify_hd1910_mujoco.py \
    --ckpt <train_log_path>/mjlab_microduck_hd1910_ppo_mlp/checkpoints/global_step_2500/actor/model_state_dict/full_weights.pt
```

## Render an HD-1910 Evaluation Preview MP4

Render a 50 fps preview covering standing push recovery, forward walking, and walking with turning:

```bash
MUJOCO_GL=egl PYTHONPATH=$(pwd) python3 toolkits/mjlab/render_hd1910_video.py \
    --ckpt <train_log_path>/mjlab_microduck_hd1910_ppo_mlp/checkpoints/global_step_2500/actor/model_state_dict/full_weights.pt \
    --out hd1910_preview.mp4
```
