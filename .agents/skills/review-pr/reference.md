# PR review checklist

Checklist for step 5 of [SKILL.md](SKILL.md), ordered by finding category. Design rules live in [code/patterns.md](../code/patterns.md); area checks live in `code`, `install`, and `docs`. Cross-reference `main` via `git show "$BASE:<path>"` and `git grep <pattern> "$BASE"`, citing `path:line` on `$PR_HEAD` (plus `main:path:line` for cross-checks).

## correctness

- [ ] **Logic & boundaries**: off-by-one, inverted conditions, wrong defaults, swapped args, mutated shared state, missing `await`/sync, integer floor-division yielding `0`, empty collections (`all([]) == True`), `None`/NaN inputs, batch size 1, zero-size tensors, all-masked micro-batches disconnecting parameters under FSDP/DDP, first/last step, eval-only, checkpoint resume, CPU-only (`NO_ACCEL`) vs. multi-GPU and multi-node.
- [ ] **Runtime invariant preservation**: runtime overrides (`reset(options=...)`, setters, `load_state_dict`, re-config) enforce the same validation as `__init__` and reject incompatible option combinations (e.g., new optimizer or offload combined with EMA, `grad_scaler`, FP32 master params, or mid-run rebuilds).
- [ ] **Lifecycle & teardown ordering**: `stop`/`close`/`load` before `start`/`run`; repeated calls resetting sticky stop flags or reusing stale futures/handles; teardown running *before* flushing/logging computed results (dropping metrics or checkpoints on close error); accessing child attributes after `super().close()`; partial-failure idempotency (second `close()` failing on a shut-down executor or handle); teardown writing to a different path or subdir than normal completion; GPU memory leaks (missing offload/free) and leaked handles/actors.
- [ ] **Concurrency, async & signals**: rank-asymmetric collectives, device placement, single-event/single-flag races across concurrent leases/streams/RPCs, blocking sync calls on async actor event loops, sync `def` ↔ `async def` contract mismatches across subclasses (guard dynamically or fix every subclass), and `SIGINT`/signal masking scope, repeated-interrupt escape hatches, and exit codes.
- [ ] **Numerics**: dtype mismatches (fp16/bf16/fp32), in-place ops breaking autograd, unsafe casts, accumulator precision, loss masks and reduction denominators.
- [ ] **Error handling**: silent `except`, hot-path exceptions, swallowing failures as clean stops (e.g., reusing a stop exception for timeouts), missing boundary validation, or over-validating internal state ([patterns.md](../code/patterns.md#no-unnecessary-protection-code)).
- [ ] **Refactor regressions & feature matrix**: compare every changed function against `main` across all affected backends (`FSDP1`/`FSDP2`/`Megatron`, `HF`/`SGLang`/`vLLM`), envs, models, and tasks.
- [ ] **Caller, subclass & config sweep**: when a signature, return shape, sync/async contract, base-class hook, shared helper, or config key changes, grep all callers, subclasses, YAMLs, tests, and docs at `$PR_HEAD`; verify every YAML key introduced or referenced has an active consumer on `$BASE` + `$PR_HEAD` (no unread keys in shared configs or dangling keys from unmerged stacked PRs).
- [ ] **Claims vs. diff**: verify PR description claims (no behavior change, test coverage, metrics/baselines) against the actual diff and tests.

## design

A mismatch with RLinf conventions, bloated workaround, or dead boilerplate is a design defect, not a style nit.

- [ ] **Sibling**: matches the newest idiomatic sibling on `main` (`git log "$BASE" -- <dir>`), not legacy boilerplate.
- [ ] **Patterns & hook purity**: follows [patterns.md § Design](../code/patterns.md#design) (no component branches in shared code, no piggybacking unrelated feature behavior onto an existing capability/boolean flag, contained component files, fix at owning layer, direct common path, preserved behavior).
- [ ] **Ownership & process-wide state**: explicit instance ownership with clear create/close lifecycle; avoid mutable process-wide singletons or global monkey-patches on third-party classes.
- [ ] **Test-driven guards**: no product code weakened for incomplete test mocks/stubs (replacing `obj.attr` with `getattr`/`hasattr` or adding fallback branches); fix the test instead.
- [ ] **Extension points & interfaces**: plugs into existing registries/enums (`register_*`, `SupportedModel`, `SupportedEnvType`, `validate_cfg`) and sibling contracts (`Worker`, `BasePolicy`).
- [ ] **Install style & layout**: `requirements/install.sh` keeps `main()` and shared helpers component-agnostic (no `$ENV_NAME`/`$MODEL` branches or component steps outside dispatchers and `apply_*_default_torch`) and keeps `install_<env>_env()` model-agnostic; `requirements/embodied/{models,envs}/` hold one file per model or env with no cross-product `<env>_<model>.txt` files or chained `-r` includes; new models/envs wire cleanly into `SUPPORTED_*`, `main()`, and `install_<model>_model()`/`install_env_only()` ([install § Conventions](../install/SKILL.md#conventions)).
- [ ] **Scope, dead code & CI minimalism**: every changed file belongs to the PR's stated scope; every added or refactored product file, class, function, field, re-export/compat shim, and config key has a non-test production consumer (or is a documented public API / registry entry)—flag dead, redundant, and test-only symbols or backward-compatible alias shims for internal modules; no unrelated reformatting, renames, or stray skill/config edits; every added line in `.github/workflows/ci-tests.yml` is not already covered by a broader filter unless it genuinely needs to trigger that job.
- [ ] **YAML & hacks**: static YAML copied from a current sibling, overriding only non-default keys; user fields stay read-only; no hardcoded paths/GPUs, sleep sync, or monkey-patches.

## reuse

- [ ] **Duplication**: reuses existing `main` helpers (`rlinf/utils/`, `rlinf/models/embodiment/`, `rlinf/envs/`, `rlinf/data/`, `requirements/install.sh` helpers such as `create_and_sync_venv`, `install_common_embodied_deps`, `clone_or_reuse_repo`, `install_flash_attn`, `install_apex`, `install_lerobot`, `use_opencv_gui_wheel`, `detect_cuda_major_minor`, `detect_rocm_version`, and `GITHUB_PREFIX`, plus shared doc setup pages/partials like `video_models.rst`, `_setup_common.rst`, `_model_path.rst`).
- [ ] **Citation**: cite the existing helper as `main:<path>:<line>` when flagging reuse; name the closest comparison when nothing applies.

## tests, docs, and docs-style

Area scripts and checklists run in step 6 ([code § Check](../code/SKILL.md#check), [install § Check](../install/SKILL.md#check), [docs § Check](../docs/SKILL.md#check)). Review these PR-wide checks alongside them:

- [ ] **Test substance & coverage**: user-facing changes include deterministic tests that actually invoke the claimed execution paths (not just config/setup), fail without the change, run on CPU CI runners (`NO_ACCEL`) unless hardware is required, and avoid flaky wall-clock assertions; new models/envs ship install, Docker (where comparable targets have it), e2e config, CI filter, EN/ZH docs, and README highlight (ping maintainers for large new assets/images).
- [ ] **Docs readability & identity (fresh agent)**: run a fresh-agent pass (no `rlinf/` context) following [docs § Check](../docs/SKILL.md#check) for plain human prose, native Chinese (no direct machine translation), concise explanations, no internal code citations, clean commands, no negative-contrast restatement ("not A, not B, but C"), and H1 title / `index.rst` sidebar / index card consistency with sibling pages. Ask to fix YAML defaults/scripts or link Reference rather than adding prose workarounds.
- [ ] **Sibling alignment**: compare recipes side by side with closest model/domain-family siblings on `main`; flag duplicated shared setup or non-standard commands even when reproduction passes.

## style

Flag only real problems; lint, formatting, `__init__.py`, and license headers come from `code/check.py`, and code conventions from [patterns.md § Code](../code/patterns.md#code).

- [ ] **Commits & PR metadata**: `Signed-off-by:` and Conventional Commits on commits; valid PR title, filled Description/Checklist, and performance/training curves when applicable (`lint_pr.py lint --pr <N>`).
