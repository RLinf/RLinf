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

## 2. Understand, route, and run automated checks

Read the PR description, linked issue, commits, and diff to note the goal, touched areas, closest current siblings on `main` (`git log "$BASE" -- <dir>`), and every claim ("behavior-preserving", coverage, metrics) as a hypothesis to verify.

In the PR worktree, build the preflight contract graph and AST design-structure report (file partitions, OOP/global/`if-elif` design signals, untouched repo consumers, and recent `main` git history on touched core files) and run automated checks:

```bash
python3 "$SKILLS/review-pr/preflight.py" --base "$BASE"
python3 "$SKILLS/route.py" list --base "$BASE"
python3 "$SKILLS/route.py" check --base "$BASE"
python3 "$SKILLS/create-pr/lint_pr.py" lint --pr "$N"
```

Review unrouted files directly, follow each routed area's `SKILL.md § Check` judgment list, and report any script that could not run in `Check summary`.

## 3. Run structurally isolated passes

Never mix bug-hunting, design/taste judgment, user reproduction, and prior-thread verification in one agent. Keep **harness-assisted checks** (`preflight.py`, `route.py check`) strictly separate from **harness-free design & taste critics** so a bug or blind spot in a script never anchors or blinds taste review. Spawn only the **fresh agents (never a fork)** whose domain the PR touches—using `run_workflow` for code-enforced parallel isolation when available, or fresh subagents otherwise—each working read-only in a worktree at `$PR_HEAD`:

| Pass | Trigger | Context given (strictly isolated) | Focus |
|---|---|---|---|
| **Code Correctness & Blast-Radius** *(harness-assisted)* | `blind_pass_required=True` or Round 2+ | `preflight.py` brief + net diff `$BASE...$PR_HEAD` + repo read access + [reference.md](reference.md) (**no PR narrative, commits, or prior comments**) | Logic/boundaries, untouched consumers, recent `main` regressions, concurrency/lifecycle, test substance |
| **Code Design & Taste** *(harness-free)* | Any product `.py` file changed | Raw changed product files + closest `main` siblings + `AGENTS.md` + [code/patterns.md](../code/patterns.md) (**no `preflight.py`, no `check.py`, no rigid checklist, no bug-hunting**) | First-principles senior-maintainer judgment: OOP encapsulation & single ownership (no globals/procedural soup outside `utils/`), generalization over `if/elif`, abstraction quality, naming, containment, boundary-only validation |
| **Install & Tooling Design** *(harness-free)* | `requirements/`, `docker/`, `toolkits/`, `ray_utils/`, `.github/`, or `tests/e2e_tests/` touched | Raw changed files + closest `main` siblings + `AGENTS.md` + [install/SKILL.md § Conventions](../install/SKILL.md#conventions) + [code/patterns.md](../code/patterns.md) (**no `preflight.py` or `check.py`**) | Component-agnostic `install.sh`/helpers, one-file-per-component req layout, helper reuse, clean CLI/script ergonomics, minimal CI/Docker design without ad-hoc glue |
| **Docs & IA Taste** *(harness-free)* | `docs/` or `README*.md` touched | Raw changed/linked docs + closest `main` siblings + `index.rst` + [docs/SKILL.md](../docs/SKILL.md) + `docs/rules/` (**no `rlinf/` source, no `preflight.py` or `check.py`**) | Information architecture, audience clarity, sidebar/sibling identity, plain EN & native ZH prose, concise copy-pasteable commands, whole-repo scans for doc-wide claims |
| **Fresh-User Reproduction** | User-facing workflow or metrics changed and host has free hardware/assets | PR URL, head SHA, doc pages, free hardware (`nvidia-smi`/`ray status`), host install rules (**no `rlinf/` or `tests/`**) | Run strictly from user docs; report minimal setup, first failure, every intervention, functional vs. metric results separately (shortest config for long runs) |
| **Earlier-Thread Audit** | Round 2+ only | Prior PR comments/reviews + current worktree (isolated from blind passes above) | Verify every prior finding in current code, carry open findings forward, name fixed ones in verdict, skip reasonably answered minor nits |

## 4. Audit through five core invariants

Do not review only changed hunks line by line. Apply these five invariants across code, tests, workflows, install, and docs using the domain lenses in [reference.md](reference.md):

1. **Contract & consumer graph (beyond the diff)**: List every contract the PR creates, renames, or replaces (API, CLI command, env var, config key, workflow trigger/command, doc title/prerequisite). `git grep` the **entire repository** (`rlinf/`, `tests/`, `.github/`, `.agents/`, `docs/`) at `$PR_HEAD` for **both old and new tokens** to catch broken untouched consumers, stale checkers/linters, dangling YAML keys, leftover old prose/sidebar labels, and dead or test-only product symbols/compat shims.
2. **Symmetry across siblings & parallel paths**: Diff every parallel entry point, sibling script/workflow, backend, EN/ZH doc pair, and `main` sibling side by side (`git show "$BASE:<path>"`, labeling `main`-derived findings as main-branch cross-checks). Every divergence or omission must be intentional.
3. **Hostile environment & external-input falsification**: Identify every implicit assumption about host/container state (system Python with pre-installed packages, CPU-only/`NO_ACCEL`, different CWD/checkout, fresh machine with zero tools), external event payloads (GitHub release `tag_name`/`prerelease`, HTTP/PyPI status codes), lifecycle/teardown ordering, concurrency/signals, or boundary inputs—then invert each assumption to construct a concrete breaking case.
4. **Programmatic whole-repo claim audit**: For any universal claim or migration ("every recipe is self-contained", "all scripts migrated", "behavior-preserving"), write a short script checking **every** matching file or symbol—never sample 2–3 examples.
5. **Non-vacuous automated checks**: Never accept an exit-0 / `no findings` area check blindly when a PR alters the command, workflow, or doc syntax that checker parses; verify the checker actually matched the changed files or jobs.

## 5. Skeptical verification, deduplication, and classification

Treat every candidate finding from step 3 as a false positive by default until proven. Run cheap CPU probes in the PR worktree (`hydra.compose`, `validate_cfg`, imports, focused tests, `git grep`) instead of guessing, inspect installed third-party library source, and drop any candidate below **80/100 confidence** (or lacking a concrete path/evidence; keep `unresolved` only when hardware/assets prevent local verification).

- **Status**: `confirmed` (proven by a run or complete line-cited trace on `$PR_HEAD`), `unresolved` (needs hardware, assets, or author intent—state what settles it), or `dismissed` (drop silently).
- **Dedup & severity**: Merge findings sharing one root cause into a single item listing affected locations. Assign severity strictly per [README.md § Findings](../README.md#findings); `critical` requires a concrete failure path (wrong result, crash, deadlock, data loss, broken backend, failed docs build, or uncompletable workflow).
- **Categories** (ordered within each severity): `correctness` (bugs, boundaries, lifecycle/concurrency, regressions), `design` (architecture, containment, install layout, scope/dead code, config), `reuse` (duplicated logic + `main:<path>:<line>` helper), `tests` (coverage, mocks, CI/install/Docker checks), `docs` (accuracy, parity, usability, prerequisites, assets), `docs-style` (prose, markup, structure, readability), `style` (lint, headers, commits, PR metadata). Map area-script hits accordingly (`install/{containment,req-layout,dispatch}` → `design`; `install/{helper-reuse,clone}` → `reuse`; other `install/*` & `code/{ci-filter,test-layout}` → `tests`; `code/{pre-commit,init,license}` & `lint_pr` → `style`; `docs/*` accuracy/parity → `docs`, prose/structure/markup → `docs-style`).

## 6. Report and post

Run `python3 "$SKILLS/review-pr/lint_review.py" template` for the exact main-comment skeleton (verdict + 2-bullet reproduction under ~300 chars each + Findings table + `#### F<n>` sections **only** for `Posted = here` findings). Print `inline` findings once under `### Inline comments` (each with `path:line`, `**F<n> · <severity> · <category>: <title>**`, 1–3 sentence problem, `Suggested fix:`, and one-line `Evidence:`), followed by a two-bullet `## Check summary (not posted)` (`Checks:` and `Context:`). Omit dismissed lists, restated PR summaries, and passing-file tables. If nothing survives, write `No findings.` and one line on what was checked.

Stop here unless the user asks to post, update, or reply on GitHub; when asked, follow [posting.md](posting.md) and run `lint_review.py lint` before posting. Approve only when explicitly asked. When editing this skill, validate and score against [golden_bugs.json](golden_bugs.json) with `eval_review.py`.
