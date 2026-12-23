# PR review checklist

Checklist for step 4 of [SKILL.md](SKILL.md). Architectural patterns live in [code/patterns.md](../code/patterns.md); area rules live in `code`, `install`, and `docs`. Cite `path:line` on `$PR_HEAD` (plus `main:path:line` for cross-checks).

## correctness

- [ ] **Boundaries & numerics**: off-by-one, inverted conditions, wrong defaults, integer floor-division to `0`, empty collections (`all([]) == True`), `None`/NaN, batch size 1, zero-size tensors, all-masked micro-batches under FSDP/DDP, dtype/cast/autograd/loss-mask errors, CPU-only (`NO_ACCEL`) vs. multi-GPU and multi-node.
- [ ] **Default paths & lifecycle**: default-mode behavior matches `main` end to end (fast failover, no extra opt-in background threads or retry loops active by default, preserved startup order); runtime setters/re-config/resume keep `__init__` invariants and reject incompatible options; teardown flushes/logs before closing, handles partial failure idempotently, and frees GPU memory, actors, and handles.
- [ ] **Concurrency, async, timeouts & signals**: rank-asymmetric collectives, lock-order inversions (such as settling futures or invoking callbacks while holding a lock), concurrent stream/RPC/init races, blocking sync calls on async actor loops, sync↔async subclass overrides, unbounded waits on teardown or recovery paths, non-NVIDIA CCL backends (`Ascend`/`MUSA`/`ROCm`/`CPU` without `ProcessGroupNCCL`), and signal handling (`SIGINT`/`SIGUSR1` masking, exit codes).
- [ ] **Error handling & external boundaries**: no silent `except` or swallowed failures; validate external inputs and events (CLI args, env vars, release metadata, HTTP status codes); avoid over-validating internal state ([patterns.md](../code/patterns.md#no-unnecessary-protection-code)).
- [ ] **Cross-repo consumers & regressions**: every changed signature, CLI command, env var, config key, or workflow syntax has its callers, subclasses, YAMLs, tests, docs, and `.agents/` checkers verified across affected backends (`FSDP1`/`FSDP2`/`Megatron`, `HF`/`SGLang`/`vLLM`).

## design

- [ ] **Root-cause fixes & clear APIs**: when repeated edge-case patches pile up, fix the underlying abstraction or ownership boundary instead of adding another patch ([patterns.md § Fix at the owning layer](../code/patterns.md#fix-at-the-owning-layer)); use explicit types, enums, or parsers instead of brittle string or error-message heuristics; keep public APIs small and intuitive with sensible defaults, brief phase comments on core hot paths, and one clear PR scope.
- [ ] **Simplification & deletion before patching**: audit `monolith-file`, `long-method`, `deep-nesting`, and `churn_hotspots` in `preflight.py`; when a state machine or edge mode accumulates repeated bugs (especially with zero real non-test callers) or sibling modules maintain parallel mechanisms for the same lifecycle concern, prefer deleting the edge mode, tightening the invariant, or collapsing both paths into one owner over adding another local guard.
- [ ] **Small cohesive classes & OOP encapsulation**: follow [patterns.md § Small abstractions with one owner](../code/patterns.md#small-abstractions-with-one-owner)—keep state, argument binding (`metaclass.__call__`/`__new__`), and public surfaces owned by the class itself (no external `inspect.signature` parameter sniffing, cross-module `OtherClass._private` access, or proxy `isinstance` ladders); make proxies honest by binding only supported public methods and marking host-only helpers `@local_only`; derive sibling modules, public methods, reserved sets, and dataclass fields dynamically instead of maintaining parallel hardcoded lists; audit `preflight.py`'s `brittle_hacks` (frame/layout/`PYTHONPATH`/string-type heuristics).
- [ ] **Generalize, don't special-case**: follow [patterns.md § Generalize; don't special-case](../code/patterns.md#generalize-dont-special-case)—replace feature/model/env/backend `if/elif` chains with polymorphism, registries, specs, or subclass hooks; keep component specifics in their owning layer with no global monkey-patches.
- [ ] **Extension points & sibling fit**: plug into existing registries/enums (`register_*`, `SupportedModel`, `validate_cfg`) and match the newest `main` sibling rather than legacy boilerplate.
- [ ] **Boundary validation & dead code**: validate external inputs once at the boundary, not via internal `hasattr`/`getattr` or mock-appeasing guards—audit `preflight.py`'s `added_attr_probes` and `code/defensive-attr-probe` (reserve `hasattr`/`getattr` for optional third-party or runtime-version APIs); confirm every added or refactored product symbol, config key, or compat shim has a real non-test consumer.
- [ ] **No defensive bloat**: flag unnecessary fallback paths, polling/cleanup threads, bypass flags, or growing locks and tracking sets (`lock-sprawl`, `bypass-kwargs`, `daemon-thread-sprawl` in `preflight.py`) added to work around invalid callers instead of enforcing ownership at the boundary ([patterns.md § No unnecessary protection code](../code/patterns.md#no-unnecessary-protection-code)). Make sure every `Suggested fix` changes or simplifies the design when ownership or abstraction is wrong, rather than adding defensive workarounds.
- [ ] **Install, tooling & CI**: follow [install § Conventions](../install/SKILL.md#conventions) (component-agnostic `install.sh` and shared helpers, one requirements file per component, minimal shell/CI glue, `rlinf-cli` for install/train/eval/collect in CI and e2e); keep static YAMLs read-only for user fields and `.github/workflows/ci-tests.yml` filters non-redundant.

## reuse

- [ ] **Existing helpers**: reuse `main` helpers (`rlinf/utils/`, `rlinf/models/embodiment/`, `rlinf/envs/`, `rlinf/data/`, `requirements/install.sh` helpers, and shared doc partials like `_setup_common.rst`, `_model_path.rst`, `video_models.rst`). Cite `main:<path>:<line>` when flagging reuse.

## tests, docs, and docs-style

- [ ] **Tests**: deterministic tests that run real objects, real process groups, and real Ray workers through the public contract—flag mocks of internal RLinf classes unless forced by hardware limits, external vendor SDKs/services, or fault cases real objects cannot trigger reliably; check that tests fail without the change, run on CPU (`NO_ACCEL`) and non-NVIDIA runners unless hardware is required, and use `rlinf-cli` in e2e workflows; new models/envs ship install, Docker, e2e, CI filter, EN/ZH docs, and README entry.
- [ ] **Docs & usability**: follow [docs § Check](../docs/SKILL.md#check) for accurate `rlinf-cli` commands, prerequisites, EN/ZH parity, plain English, native Chinese, H1/`index.rst`/sidebar consistency, and sibling alignment; fix YAML defaults or scripts instead of adding prose workarounds.

## style

- [ ] **Commits & PR metadata**: `Signed-off-by:` and Conventional Commits; valid PR title, filled Description/Checklist, and training curves when behavior can move curves (`lint_pr.py lint --pr <N>`).
