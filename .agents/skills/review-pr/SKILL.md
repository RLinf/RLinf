---
name: review-pr
description: Reviews an RLinf pull request for correctness, design, and code reuse against RLinf's design patterns, runs the check of every area the PR touches (code, docs, install) through those skills and the reproduction when the host can, reports concise, deduplicated findings with evidence, and, when the user asks, posts them as one GitHub review. Use when the user asks to review a PR, check a PR before merge, or post review comments.
---

# Review a PR

Produce one concise, deduplicated review matching `lint_review.py template` plus `### Inline comments` and `## Check summary` (not posted). Never edit or push the PR branch; post to GitHub only when the user asks ([posting.md](posting.md)).

Area checks live in [code](../code/SKILL.md), [docs](../docs/SKILL.md), and [install](../install/SKILL.md). Read [code/patterns.md](../code/patterns.md) and [reference.md](reference.md) before step 3.

## 1. Set up

Cross-reference against `main` of `github.com/RLinf/RLinf`, never the local working tree:

```bash
N=<PR number>
REMOTE=$(git remote -v | awk '/github\.com[:\/]RLinf\/RLinf(\.git)? \(fetch\)/ {print $1; exit}')
git fetch "$REMOTE" main "pull/$N/head:pr-$N"
BASE="$REMOTE/main"; PR_HEAD="pr-$N"
SKILLS="$(git rev-parse --show-toplevel)/.agents/skills"

gh pr view "$N" --repo RLinf/RLinf --json title,body,author,headRefOid,commits,files
gh pr checks "$N" --repo RLinf/RLinf
git log --oneline "$BASE..$PR_HEAD"
git diff --stat "$BASE...$PR_HEAD"
gh api "repos/RLinf/RLinf/pulls/$N/comments" --paginate
```

Check out `$PR_HEAD` in a separate git worktree for area checks and verification. Without `gh`, read `<PR URL>.diff` and files on `github.com/RLinf/RLinf/blob/main/<path>`.

## 2. Harness-free design & taste pass first (0 subagents)

Before running `preflight.py` or `route.py check`—so no script output or blind spot anchors your judgment—read the PR goal, diff stat, closest current `main` siblings (`git log "$BASE" -- <dir>`), and raw changed files directly against RLinf's design bar:

- **Code** (when product `.py` files change; skip long unit-test files during design review): judge first-principles against `AGENTS.md` and [code/patterns.md](../code/patterns.md)—root-cause fixes over stacked symptom patches (when edge-case patches pile up, call out the underlying abstraction or ownership flaw), explicit structures/parsers over brittle string-parsing or ad-hoc heuristics, first-time-caller API intuitiveness (minimal surface, default-optimal without leaked tuning knobs or fragmented per-format methods, and no artificial sandbox or registration boilerplate on internal framework paths), OOP encapsulation and single ownership (no mutable globals or procedural function soups outside `utils/`), generalization over feature/model/env `if/elif` chains, naming, containment, clear phase comments on core hot paths, single-scope PR focus, boundary-only validation, and **no over-defensive fallback bloat** (flag runtime safety nets, N+1 staleness probes, background sweep threads, cascading `ignore_*`/`skip_*`/`allow_*` bypass kwargs, or proliferating locks/state sets built to accommodate non-canonical or invalid callers instead of rejecting them fast at the ownership boundary).
- **Install & tooling** (when `requirements/`, `docker/`, `toolkits/`, `ray_utils/`, `.github/`, or `tests/e2e_tests/` change): judge against [install/SKILL.md § Conventions](../install/SKILL.md#conventions)—component-agnostic `install.sh` and shared helpers, one-file-per-component requirements, clean CLI/script ergonomics, minimal CI/Docker glue, and **strict `rlinf-cli` usage in CI/e2e** (install `rlinf-cli` via `pip install -U --pre rlinf-cli`, create envs via `rlinf install`, launch via `rlinf train/eval/collect` directly—flag `requirements/install.sh`, `python -m rlinf.cli`, legacy `run*.sh` wrappers, or manual `source .venv*/bin/activate`).
- **Docs & IA** (when `docs/` or `README*.md` change): read newly added or architecture/index pages plus 3–5 representative modified pages (never read hundreds of mechanical bulk-edit pages one by one—leave bulk consistency to `route.py check` and one-shot scripts in step 4). Judge audience clarity (lead with problem, usage, and benefit—flag stacked systems jargon), sidebar/sibling fit, plain EN and native ZH prose, concise copy-pasteable commands, and **strict `rlinf-cli` adherence** (flag `requirements/install.sh`, `examples/.../run_*.sh`, `evaluations/run_eval.sh`, `tests/e2e_tests/.../run*.sh`, bare `python examples/...`, `python -m rlinf.cli`, or redundant `source .venv/bin/activate`) against [docs/SKILL.md](../docs/SKILL.md).

Write down your design and taste findings before proceeding so step 3 stays unanchored.

## 3. Run automated checks, live reproduction, and CI audit

In the PR worktree, run the preflight contract graph, area checks, PR linter, and live CI status check in one turn (for Round 2+ re-reviews, pass `--base "$BASE" --since <last_reviewed_sha>` to `preflight.py` so merged upstream commits stay excluded):

```bash
python3 "$SKILLS/review-pr/preflight.py" --base "$BASE"
python3 "$SKILLS/route.py" list --base "$BASE"
python3 "$SKILLS/route.py" check --base "$BASE"
python3 "$SKILLS/create-pr/lint_pr.py" lint --pr "$N"
```

Review unrouted files directly, follow each routed area's `SKILL.md § Check` judgment list, and report any script that could not run in `Check summary`.

**Always run live tests, reproduction, and CI-log audit (never skip because subagents = 0):**
1. **CI failures**: check `gh pr checks "$N" --repo RLinf/RLinf` at start and again before finalizing. Whenever any check fails, fetch its exact job log (`gh api --allow-escape-sequences repos/RLinf/RLinf/actions/jobs/<job_id>/logs`) and diagnose whether it is a real PR bug or host flake.
2. **Real tests & live reproduction**: check free host hardware (`nvidia-smi`, `ray status`) and preinstalled venvs/assets. Run unit tests matching CI layout (e.g., with `<repo>/.venv` present and from outside repo root when testing CLI/paths), and whenever user-facing workflows, CLI, models, envs, or metrics change and the host has free GPUs/assets, **actually run the shortest real end-to-end command from the PR's docs through `rlinf-cli`** (`pip install rlinf-cli` → `rlinf install` → `rlinf train`/`eval`/`collect`, without bypassing via `run.sh` or manual `source .venv/bin/activate`; record setup, first failure, every intervention, and functional vs. metric result). Run this directly in the lead (0 extra subagents) by default; spawn a lighter Fresh-User subagent (no `rlinf/` or `tests/`) only when strict docs-only isolation is needed.

**Minimize subagents (reuse one KV cache).** Default to **0 subagents**: the lead reviewer completes steps 2–6 directly in one context window so files and rules are read once instead of cold-started across multiple agents. On **Round 2+ re-reviews**, scope file reads to the delta since `<last_reviewed_sha>` plus verification of prior open threads. Spawn a fresh read-only subagent (**at most 1–2 total, never a fork, capped at ~12 turns with batched parallel reads**) only for a **Blind Correctness Pass** on large Round-1 PRs (`blind_pass_required=True` and >500 changed product lines; keep main model, pass only `preflight.py` + `$BASE...$PR_HEAD` + [reference.md](reference.md) with no PR narrative or prior comments) or a strict docs-only **Fresh-User Reproduction** (lighter model).

## 4. Audit through five core invariants

Do not review only changed hunks line by line. Apply these five invariants across code, tests, workflows, install, and docs using the domain lenses in [reference.md](reference.md):

1. **Contract & consumer graph (beyond the diff)**: List every contract the PR creates, renames, or replaces (API, CLI command, env var, config key, workflow trigger/command, doc title/prerequisite). `git grep` the **entire repository** (`rlinf/`, `tests/`, `.github/`, `.agents/`, `docs/`) at `$PR_HEAD` for **both old and new tokens** to catch broken untouched consumers, stale checkers/linters, dangling YAML keys, leftover old prose/sidebar labels, dead or test-only product symbols/compat shims, and any CI test or doc page bypassing `rlinf-cli` (audit every hit in `preflight.py`'s `cli_bypass_signals`, `install/ci-cli-bypass`, and `docs/command-launcher`).
2. **Symmetry & default-behavior preservation**: Diff every parallel entry point, sibling script/workflow, backend, EN/ZH doc pair, and `main` sibling side by side (`git show "$BASE:<path>"`, labeling `main`-derived findings as main-branch cross-checks). Trace the **unchanged default mode** end to end against `main`—verify that new opt-in features do not silently change default failover latency, spawn background threads, add infinite retries, or break startup ordering when left at defaults. Every divergence or omission must be intentional.
3. **Hostile environment, multi-platform & failure falsification**: Identify every implicit assumption about host/container state (system Python with pre-installed packages, CPU-only/`NO_ACCEL`, non-NVIDIA runners like Ascend/MUSA/ROCm that lack CUDA or `ProcessGroupNCCL`, different CWD/checkout, fresh machine with zero tools, Ray without dashboard), external event payloads (GitHub release `tag_name`/`prerelease`, HTTP/PyPI status codes), lifecycle/teardown ordering, unbounded waits (`ray.get` without timeout, `while True` loops, locks held across blocking IPC), concurrency/signals, or boundary inputs—then invert each assumption to construct a concrete breaking case.
4. **Programmatic whole-repo claim audit**: For any universal claim or migration ("every recipe is self-contained", "all scripts migrated", "behavior-preserving"), write a short script checking **every** matching file or symbol—never sample 2–3 examples.
5. **Non-vacuous automated checks**: Never accept an exit-0 / `no findings` area check blindly when a PR alters the command, workflow, or doc syntax that checker parses; verify the checker actually matched the changed files or jobs.

## 5. Skeptical verification, deduplication, and classification

Treat every candidate finding from steps 2–4 as a false positive by default until proven. Run cheap CPU probes in the PR worktree (`hydra.compose`, `validate_cfg`, imports, focused tests, `git grep`) instead of guessing, inspect installed third-party library source, and drop any candidate below **80/100 confidence** (or lacking a concrete path/evidence; keep `unresolved` only when hardware/assets prevent local verification).

- **Status**: `confirmed` (proven by a run or complete line-cited trace on `$PR_HEAD`), `unresolved` (needs hardware, assets, or author intent—state what settles it), or `dismissed` (drop silently).
- **Dedup & severity**: Merge findings sharing one root cause into a single item listing affected locations. Assign severity strictly per [README.md § Findings](../README.md#findings); `critical` requires a concrete failure path (wrong result, crash, deadlock, data loss, broken backend, failed docs build, or uncompletable workflow).
- **Suggested-fix discipline**: Never push authors into stacked symptom patches, brittle string-parsing heuristics, artificial sandbox/registration boilerplate, or over-defensive runtime fallbacks. When a bug stems from a flawed abstraction or non-canonical/invalid usage (e.g., a non-owner handle mutating lifecycle state, or contradictory concurrent policies on the same resource), suggest fixing the abstraction or enforcing the contract at the API boundary and failing fast—not adding string heuristics, runtime staleness probes, background sweep threads, or extra bypass flags/state sets.
- **Categories** (ordered within each severity): `correctness` (bugs, boundaries, lifecycle/concurrency, regressions), `design` (architecture, containment, install layout, scope/dead code, config), `reuse` (duplicated logic + `main:<path>:<line>` helper), `tests` (coverage, mocks, CI/install/Docker checks), `docs` (accuracy, parity, usability, prerequisites, assets), `docs-style` (prose, markup, structure, readability), `style` (lint, headers, commits, PR metadata). Map area-script hits accordingly (`install/{containment,req-layout,dispatch}` → `design`; `install/{helper-reuse,clone}` → `reuse`; other `install/*` & `code/{ci-filter,test-layout}` → `tests`; `code/{pre-commit,init,license}` & `lint_pr` → `style`; `docs/*` accuracy/parity → `docs`, prose/structure/markup → `docs-style`).

## 6. Report and post

Run `python3 "$SKILLS/review-pr/lint_review.py" template` for the exact main-comment skeleton (verdict + 2-bullet reproduction under ~300 chars each + Findings table + `#### F<n>` sections **only** for `Posted = here` findings). Print `inline` findings once under `### Inline comments` (each with `path:line`, `**F<n> · <severity> · <category>: <title>**`, 1–3 sentence problem, `Suggested fix:`, and one-line `Evidence:`), followed by a two-bullet `## Check summary (not posted)` (`Checks:` and `Context:`). Omit dismissed lists, restated PR summaries, and passing-file tables. If nothing survives, write `No findings.` and one line on what was checked.

Stop here unless the user asks to post, update, or reply on GitHub; when asked, follow [posting.md](posting.md) and run `lint_review.py lint` before posting. Approve only when explicitly asked. When editing this skill, validate and score against [golden_bugs.json](golden_bugs.json) with `eval_review.py`.
