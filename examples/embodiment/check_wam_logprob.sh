#!/usr/bin/env bash
set -eo pipefail

_wam_check_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$_wam_check_dir/../.."
source "$_wam_check_dir/cosmos3_ppo_env.sh"

if [[ -z "${RLINF_LOG_DIR:-}" ]]; then
    mkdir -p -- "$PWD/logs_renhongyi"
    export RLINF_LOG_DIR
    RLINF_LOG_DIR="$(mktemp -d "$PWD/logs_renhongyi/$(date +%Y%m%d-%H%M%S)-frozen-logprob.XXXXXX")"
fi
if [[ -e "$RLINF_LOG_DIR/run_embodiment.log" || -e "$RLINF_LOG_DIR/frozen_logprob/summary.json" ]]; then
    printf 'A previous run exists in %s; choose a new RLINF_LOG_DIR.\n' "$RLINF_LOG_DIR" >&2
    exit 2
fi

# Keep training-shell overrides from extending or changing this verification.
unset STEPS SAVE_INTER NODES PPO_STEP_DIAGNOSTICS ACTOR_MICRO_BATCH_SIZE
printf 'Frozen WAM logprob verification; results: %s\n' "$RLINF_LOG_DIR"
_wam_run_status=0
bash "$_wam_check_dir/run_embodiment.sh" libero_10_ppo_cosmos3_frozen_logprob || _wam_run_status=$?

_wam_report_status=0
python - "$RLINF_LOG_DIR" <<'PY' || _wam_report_status=$?
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "frozen_logprob" / "summary.json"
if not path.is_file():
    print(f"No comparison report was produced. Inspect {path.parent.parent / 'run_embodiment.log'}", file=sys.stderr)
    raise SystemExit(1)
report = json.loads(path.read_text())
print(f"Report: {path}")
print(f"Parameters and update counters unchanged: {report['unchanged']}")
print(f"Exact old/new logprob agreement: {report['exact_logprobs']}")
for name, stats in report["comparisons"].items():
    if name.endswith("_vs_rollout"):
        print(
            f"{name}: samples={stats['samples']} "
            f"element_max_diff={stats['element_logprob_abs_max']:.9g} "
            f"ratio={stats['ratio_mean']:.9g} "
            f"ratio_max_deviation={stats['ratio_abs_max']:.9g} "
            f"approx_kl={stats['approx_kl']:.9g}"
        )
passed = (
    report["unchanged"]
    and report["exact_logprobs"]
    and report["forward_only"]
    and all(
        stats["finite"]
        and stats["exact_equal_fraction"] == 1.0
        and stats["within_tolerance"]
        for stats in report["comparisons"].values()
    )
)
print("LOGPROB CHECK PASS" if passed else "LOGPROB CHECK FAIL")
raise SystemExit(0 if passed else 1)
PY
if (( _wam_run_status != 0 )); then
    exit "$_wam_run_status"
fi
exit "$_wam_report_status"
