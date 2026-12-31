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

## 2. Read the code for design first

Before running `preflight.py` or `route.py check`, read the PR goal, diff stat, closest current `main` siblings (`git log "$BASE" -- <dir>`), and changed files directly before script output narrows what you look at:

- **Code** (product `.py` files): check the change against `AGENTS.md` and [code/patterns.md](../code/patterns.md). Look at overall structure first: single-scope PR, clear ownership and lifecycle, OOP encapsulation (each class owns its constructor/lifecycle/public surface via `metaclass.__call__`, `__new__`, subclassing, or `@` decorators rather than leaking internals into external inspectors or parallel hardcoded lists), extending shared mechanisms instead of adding `if/elif` special cases, dynamic discovery/derivation instead of hardcoded module/method/field mirror lists, explicit types instead of layout/frame/string heuristics, brief phase comments on core hot paths, and no defensive boilerplate for callers that violate the contract.
- **Tests** (`tests/unit_tests/`): audit added or modified tests against `AGENTS.md § Tests` and `preflight.py`'s `test_signals`. Flag `object.__new__`/`Cls.__new__`/`inspect.unwrap`, private `_` patching, `sys.modules` fake-module injection (require real CI dependency installs in `unit-tests.yml` or matching e2e jobs instead), mock-dominated tests (`MagicMock`/`Mock` sprawl, `patch("rlinf...")`, or `assert_called*`-only assertions), new `test_*.py` files without a new component, mocked unit tests duplicating E2E-covered flows, and ad-hoc point-fix tests where a Hypothesis stateful/property model belongs.
- **Simplification & deletion check**: before chasing point bugs inside a complex state machine, ask three questions: (1) does any complex lifecycle branch, fallback/retry mode, or multi-file hook have zero real non-test callers and disappear if the contract or invariant is tightened; (2) do sibling modules maintain parallel mechanisms for the same concern (such as duplicate process-reaping, teardown, or lease tracking) that should collapse into one shared owner; and (3) are `monolith-file`, `long-method`, `deep-nesting`, or `churn_hotspots` signals in `preflight.py` growing from layered workarounds?
- **Install & tooling** (`requirements/`, `docker/`, `toolkits/`, `ray_utils/`, `.github/`, `tests/e2e_tests/`): check against [install/SKILL.md § Conventions](../install/SKILL.md#conventions)—shared helpers, one requirements file per component, minimal CI/Docker glue, and `rlinf-cli` usage (`rlinf install` and `rlinf train/eval/collect`) in CI and e2e workflows.
- **Docs** (`docs/`, `README*.md`): read new pages, architecture/index pages, and 3–5 representative edited pages (leave bulk consistency to `route.py check` and scripts in step 4). Check clarity for a first-time user, plain EN and native ZH writing, copy-pasteable `rlinf-cli` commands, and sidebar fit against [docs/SKILL.md](../docs/SKILL.md).

Write down your design findings before moving on.

## 3. Run automated checks, live tests, and CI audit

In the PR worktree, run the preflight summary, area checks, and PR linter together (on Round 2+ re-reviews, pass `--base "$BASE" --since <last_reviewed_sha>` to `preflight.py` so merged upstream commits stay excluded):

```bash
python3 "$SKILLS/review-pr/preflight.py" --base "$BASE"
python3 "$SKILLS/route.py" list --base "$BASE"
python3 "$SKILLS/route.py" check --base "$BASE"
python3 "$SKILLS/create-pr/lint_pr.py" lint --pr "$N"
```

Review unrouted files directly, follow each routed area's `SKILL.md § Check` items, and report any script that could not run in `Check summary`.

**Always run live checks and inspect CI logs:**
1. **CI failures**: run `gh pr checks "$N" --repo RLinf/RLinf` at the start and again before finalizing. For any failed check, fetch its log (`gh api --allow-escape-sequences repos/RLinf/RLinf/actions/jobs/<job_id>/logs`) and determine whether it is a PR bug or a runner flake.
2. **Tests and reproduction**: check free hardware (`nvidia-smi`, `ray status`) and available venvs/assets. Run relevant unit tests using CI layout (e.g. with `<repo>/.venv` present and from outside the repo root for CLI/path changes). When user-facing workflows, CLI, models, envs, or metrics change and the host has free GPUs/assets, run the shortest end-to-end command from the PR's docs through `rlinf-cli` and record setup, first failure, interventions, and results.

**Subagents and multi-round re-reviews:**
- Default to **0 subagents** and complete steps 2–6 in one context window. Spawn a fresh read-only subagent (**at most 1–2 total, never a fork, capped at ~12 turns with batched reads**) only for an independent correctness pass on large Round-1 PRs (`blind_pass_required=True` and >500 changed product lines; pass only `preflight.py`, `$BASE...$PR_HEAD`, and [reference.md](reference.md)) or a docs-only fresh-user run on a lighter model.
- On **Round 2+ re-reviews**, start with the delta since `<last_reviewed_sha>` and open threads, **with a design circuit-breaker**: whenever a module appears in `preflight.py`'s `churn_hotspots`, accumulates a second round of bugs inside earlier fixes, or keeps growing branches/flags in one state machine, stop suggesting local patches—re-read the whole module lifecycle, check what edge mode or duplicate mechanism can be deleted or unified under one simpler invariant, and roll those symptoms into a single `design` finding.

## 4. Check five areas beyond the diff

Do not review only changed lines. Check these five areas across code, tests, workflows, install, and docs using the checklist in [reference.md](reference.md):

1. **Callers and consumers across the repo**: list every interface the PR adds, renames, or replaces (API, CLI command, env var, config key, workflow trigger, doc title/prerequisite). `git grep` the whole repo (`rlinf/`, `tests/`, `.github/`, `.agents/`, `docs/`) at `$PR_HEAD` for both old and new names to catch broken callers, stale checkers/linters, unused symbols or compat shims, leftover YAML/doc references, and any `rlinf-cli` bypass hits reported by `preflight.py` or `route.py check`.
2. **Parallel paths and default behavior**: compare sibling scripts, workflows, backends, EN/ZH docs, and `main` siblings (`git show "$BASE:<path>"`, marking `main`-derived findings clearly). Trace the unchanged default mode end to end against `main` to confirm new opt-in features do not alter default startup order, retry/timeout behavior, failover latency, or background work.
3. **Real-world environments and failure paths**: check implicit assumptions about the host or container (system Python, CPU-only/`NO_ACCEL`, non-NVIDIA accelerators like Ascend/MUSA/ROCm, different CWD, fresh machine, Ray without dashboard), external payloads (release tags, HTTP/PyPI responses), teardown order, blocking waits, concurrency, and boundary inputs. Focus on realistic failures and real callers, not contrived misuse of private internals.
4. **Repo-wide claims**: when a PR makes a universal claim ("all recipes updated", "all scripts migrated", "behavior unchanged"), run a short script over every matching file or symbol instead of sampling a few.
5. **Automated check coverage**: when a PR changes command, workflow, or doc syntax parsed by a repo checker, verify the checker still matches the changed files or jobs instead of trusting an empty exit-0 pass.

## 5. Verify findings, find root causes, and choose fixes

Treat every candidate finding as unproven until verified. Run quick local probes in the PR worktree (`hydra.compose`, `validate_cfg`, imports, focused tests, `git grep`) and read installed third-party code when needed. Drop any candidate below **80% confidence**, lacking concrete evidence, or relying on a contrived case real callers cannot hit.

- **Group by root cause before writing fixes**: look at all confirmed findings in a module together. If several bugs (especially 3+ in one file) come from the same unclear ownership, duplicated state, or over-complicated edge mode, merge them into one `design` finding instead of posting separate local patches.
- **Simplify or delete before suggesting a patch**: before writing `Suggested fix:`, ask whether the bug disappears by deleting an unnecessary edge mode (especially one with zero real non-test callers), tightening an invariant, reordering operations, collapsing parallel mechanisms into one owner, or rejecting invalid input once at the API boundary. Suggest a localized guard only for a genuinely local mistake (such as a missing condition or wrong type). Never suggest adding extra flags, locks, fallback branches, retry loops, or defensive checks that paper over a design problem.
- **Evidence by category**: `correctness` findings use a concrete reproduction probe or exact line-cited trace; module-wide or cross-file `design` findings may be posted in the main comment (`Posted = here`) with a state/ownership trace, non-test caller audit (e.g. zero callers), or net-simplification sketch as `Evidence:`.
- **Status**: `confirmed` (proven by a run or complete line-cited trace on `$PR_HEAD`), `unresolved` (needs hardware, assets, or author intent—state what settles it), or `dismissed` (drop silently).
- **Severity**: follow [README.md § Findings](../README.md#findings); `critical` requires a concrete failure path (wrong result, crash, deadlock, data loss, broken backend, failed docs build, or uncompletable workflow).
- **Categories** (ordered within each severity): `correctness` (bugs, boundaries, lifecycle/concurrency, regressions), `design` (architecture, ownership, containment, install layout, scope/dead code, config), `reuse` (duplicated logic + `main:<path>:<line>` helper), `tests` (coverage, mocks, CI/install/Docker checks), `docs` (accuracy, parity, usability, prerequisites, assets), `docs-style` (prose, markup, structure, readability), `style` (lint, headers, commits, PR metadata). Map area-script hits accordingly (`install/{containment,req-layout,dispatch}` → `design`; `install/{helper-reuse,clone}` → `reuse`; other `install/*` & `code/{ci-filter,test-*}` → `tests`; `code/{pre-commit,init,license}` & `lint_pr` → `style`; `docs/*` accuracy/parity → `docs`, prose/structure/markup → `docs-style`).

## 6. Report and post

Run `python3 "$SKILLS/review-pr/lint_review.py" template` for the main-comment skeleton (verdict, 2-bullet reproduction under ~300 chars each, Findings table, and `#### F<n>` sections **only** for `Posted = here` findings). Print `inline` findings once under `### Inline comments` (each with `path:line`, `**F<n> · <severity> · <category>: <title>**`, 1–3 sentence problem, `Suggested fix:`, and one-line `Evidence:`), followed by a two-bullet `## Check summary (not posted)` (`Checks:` and `Context:`). Omit dismissed lists, restated PR summaries, and passing-file tables. If nothing survives, write `No findings.` and one line on what was checked.

Stop here unless the user asks to post, update, or reply on GitHub; when asked, follow [posting.md](posting.md) and run `lint_review.py lint` before posting. Approve only when explicitly asked. When editing this skill, validate and score against [golden_bugs.json](golden_bugs.json) with `eval_review.py`.
