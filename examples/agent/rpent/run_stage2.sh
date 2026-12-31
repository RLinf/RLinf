#!/usr/bin/env bash
# Start the seven-simulator run or resume it after its first saved checkpoint.
set -euo pipefail

root="${RPENT_ROOT:?Set RPENT_ROOT to the shared RUA-R1 workspace}"
case "${1:-start}" in
    start)
        s1="$root/runs/rua-stage1/checkpoints/global_step_65"
        if [[ ! -s "$s1/data/data.pt" || ! -d "$s1/actor" ]]; then
            echo "Expected a complete Stage 1 training checkpoint at $s1" >&2
            exit 1
        fi
        # Keep the actor and step, but start a fresh buffer for the new task mix.
        resume="$(mktemp -d "$root/runs/handoff.XXXXXXXX")/global_step_65"
        mkdir "$resume"
        ln -s "$s1/actor" "$resume/actor"
        ;;
    resume)
        # Auto-resume falls back to the base model if no checkpoint is complete.
        resume=""
        for checkpoint in "$root"/runs/rua-stage2/checkpoints/global_step_*; do
            if [[ -d "$checkpoint/actor" && -s "$checkpoint/data/data.pt" ]]; then
                resume=auto
                break
            fi
        done
        if [[ -z $resume ]]; then
            echo "No complete Stage 2 checkpoint. Run with 'start' to use step 65." >&2
            exit 1
        fi
        ;;
    *)
        echo "Usage: bash $0 [start|resume]" >&2
        exit 2
        ;;
esac

exec bash "$root/repos/RLinf/examples/agent/rpent/run_train.sh" \
    --config-name train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu \
    runner.experiment_name=rua-stage2 "runner.resume_dir=$resume"
