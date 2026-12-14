# PR review domain lenses

Domain checklist for step 4 of [SKILL.md](SKILL.md). Architectural patterns live in [code/patterns.md](../code/patterns.md); area rules live in `code`, `install`, and `docs`. Cite `path:line` on `$PR_HEAD` (plus `main:path:line` for cross-checks).

## correctness

- [ ] **Boundaries & numerics**: off-by-one, inverted conditions, wrong defaults, integer floor-division to `0`, empty collections (`all([]) == True`), `None`/NaN, batch size 1, zero-size tensors, all-masked micro-batches under FSDP/DDP, dtype/cast/autograd/loss-mask errors, CPU-only (`NO_ACCEL`) vs. multi-GPU and multi-node.
- [ ] **Runtime invariants, default paths & lifecycle**: default-mode behavior matches `main` end to end (e.g. fast failover on first rank failure, no opt-in background threads or retry loops active by default, preserved actor startup order); runtime setters/re-config/resume enforce `__init__` invariants and reject incompatible feature pairs; teardown flushes/logs results before closing, handles partial failure idempotently, and never reads closed child state or leaks GPU memory/actors/handles.
- [ ] **Concurrency, async, timeouts & signals**: rank-asymmetric collectives, lock-order inversions (such as settling futures or invoking callbacks while holding global locks), concurrent stream/RPC/init races, blocking sync calls on async actor loops, sync↔async subclass overrides, unbounded `ray.get`/loop/lock waits on teardown or recovery paths, non-NVIDIA CCL backends (`Ascend`/`MUSA`/`ROCm`/`CPU` without `ProcessGroupNCCL`), and signal handling (`SIGINT`/`SIGUSR1` masking, escape hatches, exit codes).
- [ ] **Error handling & external boundaries**: no silent `except` or swallowed failures; validate external inputs/events (CLI args, env vars, GitHub release `tag_name`/`prerelease`, HTTP status codes); avoid over-validating internal state ([patterns.md](../code/patterns.md#no-unnecessary-protection-code)).
- [ ] **Cross-repo consumers & regressions**: every changed signature, CLI command, env var, config key, or workflow syntax has its whole-repo callers, subclasses, YAMLs, tests, docs, and `.agents/` checkers verified across affected backends (`FSDP1`/`FSDP2`/`Megatron`, `HF`/`SGLang`/`vLLM`).

## design

- [ ] **OOP & no global sprawl**: follows [patterns.md § Small abstractions with one owner](../code/patterns.md#small-abstractions-with-one-owner)—state and behavior live on cohesive classes (with `@staticmethod` for stateless helpers; module-level functions only in `utils/` modules), with no mutable module globals, sprawling module-level lookup tables, or procedural bags of free functions.
- [ ] **Generalize, don't special-case**: follows [patterns.md § Generalize; don't special-case](../code/patterns.md#generalize-dont-special-case)—replace feature/model/env/family/profile/backend `if/elif` chains and substring switches with polymorphism, registries, specs, or subclass hooks; keep component logic contained in its owning layer with explicit single-owner lifecycle and no global monkey-patches.
- [ ] **Extension points & sibling fit**: plugs into existing registries/enums (`register_*`, `SupportedModel`, `SupportedEnvType`, `validate_cfg`) and matches the newest idiomatic `main` sibling, not legacy boilerplate.
- [ ] **Boundary-only validation & dead code**: validate external inputs once at the boundary, not via internal `hasattr`/`getattr` or mock-appeasing guards—audit every hit in `preflight.py`'s `added_attr_probes` and `code/defensive-attr-probe` (reserve `hasattr`/`getattr` for optional third-party/runtime-version APIs); every added/refactored product file, symbol, config key, or compat shim has a non-test production consumer (or is a documented public API / registry entry).
- [ ] **No over-defensive fallbacks or state-machine sprawl**: flag runtime safety nets, N+1 staleness probes, background sweep threads, cascading `ignore_*`/`skip_*`/`allow_*` bypass kwargs, or proliferating locks/tracking sets (`lock-sprawl`, `bypass-kwargs`, `daemon-thread-sprawl` in `preflight.py`) added to accommodate non-canonical or invalid callers instead of enforcing a single-owner contract at the boundary and failing fast ([patterns.md § No unnecessary protection code](../code/patterns.md#no-unnecessary-protection-code)); keep every `Suggested fix` aligned with boundary rejection rather than defensive workarounds.
- [ ] **Install, tooling & CI taste**: `requirements/install.sh` keeps `main()` and shared helpers component-agnostic and `install_<env>_env()` model-agnostic; `requirements/embodied/{models,envs}/` has one file per component with no cross-product wrappers ([install § Conventions](../install/SKILL.md#conventions)); `toolkits/`, `ray_utils/`, and e2e wrappers stay minimal, reusable, and free of ad-hoc shell glue; static YAMLs keep user fields read-only; added `.github/workflows/ci-tests.yml` lines are non-redundant.

## reuse

- [ ] **Existing helpers**: reuse `main` helpers (`rlinf/utils/`, `rlinf/models/embodiment/`, `rlinf/envs/`, `rlinf/data/`, `requirements/install.sh` shared helpers, and shared doc partials like `_setup_common.rst`, `_model_path.rst`, `video_models.rst`). Cite `main:<path>:<line>` when flagging reuse.

## tests, docs, and docs-style

- [ ] **Tests**: deterministic tests that invoke real objects, real process groups, and real Ray workers through the public contract—flag mocks of internal RLinf classes/methods unless forced by hardware limits, external vendor SDKs/services, or fault cases that cannot be triggered reliably on real objects; verify tests fail without the change (including fail-fast timing when sibling ranks block), run on CPU (`NO_ACCEL`) and non-NVIDIA runners (`Ascend`/`MUSA`/`ROCm`) unless hardware is required, and avoid host-package or wall-clock assumptions; new models/envs ship install, Docker, e2e, CI filter, EN/ZH docs, and README highlight.
- [ ] **Docs & fresh-user usability**: follow [docs § Check](../docs/SKILL.md#check) for accurate commands, zero-state prerequisites, EN/ZH parity, plain human prose, native Chinese, H1/`index.rst`/sidebar consistency, and sibling alignment—fix YAML defaults or scripts instead of adding prose workarounds.

## style

- [ ] **Commits & PR metadata**: `Signed-off-by:` and Conventional Commits; valid PR title, filled Description/Checklist, and training curves when behavior can move curves (`lint_pr.py lint --pr <N>`).
