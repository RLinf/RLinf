# mjlab Deployment & Verification Toolkit

Utilities for exporting RLinf-trained `mjlab` MLP policies to standalone ONNX files and verifying custom hardware (e.g., Feetech HD-1910 Microduck) checkpoints in pure MuJoCo before real-robot deployment.

## 1. Export an Actor Checkpoint to ONNX

Install `onnx` in your active environment if it is not already installed (`uv pip install "onnx>=1.20.1"`), then run:

```bash
PYTHONPATH=$(pwd) python3 toolkits/mjlab/export_onnx.py \
    --ckpt logs/<run_dir>/mjlab_microduck_ppo_mlp/checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt \
    --output microduck_walk.onnx \
    --opset 17
```

The exported graph fuses the running observation normalizer into the deterministic actor (`actor_mean(backbone(actor_obs_normalizer(obs)))`), taking `obs` (`[1, 61]`) and returning `actions` (`[1, 14]`). Using `--opset 17` ensures broad compatibility with ARM64 `onnxruntime` builds on edge boards such as Radxa Cubie A7Z.

## 2. Closed-Loop Pure-MuJoCo Verification (HD-1910)

Before deploying to the real robot, run the standalone 50 Hz MuJoCo closed-loop verifier to check upright ankle preload, push recovery, walking speed tracking, and tilt under matched loaded-actuator dynamics (`kp=2.0, kd=0.22, delay=50 ms`):

```bash
PYTHONPATH=$(pwd) python3 toolkits/mjlab/verify_hd1910_mujoco.py \
    --ckpt logs/<run_dir>/mjlab_microduck_hd1910_ppo_mlp/checkpoints/global_step_2500/actor/model_state_dict/full_weights.pt
```

You can also sweep hardware stiffness/damping or delay via `--kp`, `--kd`, and `--delay-substeps` (each substep = 5 ms) to confirm stability margin before putting the policy on hardware.

## 3. Render a Multi-Scenario Evaluation Preview MP4 (HD-1910)

Render a 50 fps MP4 covering standing push recovery, forward walking, and walking + turning:

```bash
MUJOCO_GL=egl PYTHONPATH=$(pwd) python3 toolkits/mjlab/render_hd1910_video.py \
    --ckpt logs/<run_dir>/mjlab_microduck_hd1910_ppo_mlp/checkpoints/global_step_2500/actor/model_state_dict/full_weights.pt \
    --out hd1910_preview.mp4
```
