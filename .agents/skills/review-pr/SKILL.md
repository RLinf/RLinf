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

Never rely on one context-saturated agent to reproduce, verify old threads, audit code, and judge doc readability together. Isolate perspectives with **fresh agents (never a fork)**—using `run_workflow` for code-enforced parallel isolation when available, or fresh subagents otherwise—working read-only in a worktree at `$PR_HEAD`:

- **Pass A — Blind contract, history & blast-radius audit**: mandatory fresh agent when `preflight.py` reports `blind_pass_required=True` or on Round 2+. Give it **only** the `preflight.py` brief, net diff `$BASE...$PR_HEAD`, full repo read access at `$PR_HEAD` and `$BASE`, and [reference.md](reference.md) + [code/patterns.md](../code/patterns.md) (**no PR narrative, no commit messages, and no earlier review comments**). Focus strictly on correctness, untouched consumers, recent `main` regressions, and concern-partitioned files.
- **Pass A2 — Dedicated architecture & OOP design audit**: mandatory fresh agent whenever the PR adds/rewrites product Python modules or `preflight.py` flags any `Design structure signals` (`procedural-non-util`, `global-sprawl`, `mutable-globals`, `if-elif-dispatch`, `feature-switch`, `defensive-guards`). Kept separate from Pass A so bug-hunting never crowds out design review. Give it **only** the `preflight.py` design signals, full source of changed product modules, `AGENTS.md`, and [code/patterns.md](../code/patterns.md) to enforce OOP encapsulation (cohesive classes + `@staticmethod` instead of module-level globals and procedural free functions outside `utils/`), generalization over feature `if/elif` chains, layer containment, and boundary-only validation.
- **Pass B — Fresh-user reproduction**: run in the background whenever the PR adds/changes a user-facing workflow or claims metrics and the host has free hardware/assets (verify with `nvidia-smi`/`ray status`, never stop others' jobs; check config paths with `python3 "$SKILLS/install/driver.py" check-paths <config>`). Give a fresh agent **only** the PR URL, head SHA, doc pages to follow, allowed hardware, and host install rules—never `rlinf/` or `tests/`. It fixes nothing and reports minimal setup, first failure, every intervention, and functional vs. metric results separately (run the shortest documented config for long training claims). If blocked, state what hardware, assets, or accounts are missing.
- **Pass C — Fresh-user docs & whole-repo scan**: run whenever docs change. Give a fresh agent **only** changed/linked doc pages, closest `main` siblings (including shared setup partials and parent `index.rst`), and [docs/SKILL.md](../docs/SKILL.md) + `docs/rules/`—never `rlinf/` source. Audit readability, native EN/ZH, command simplicity, sibling/sidebar identity, and run whole-repo scans for doc-wide promises or migrations.
- **Pass D — Earlier-thread verification (Round 2+ only)**: keep strictly separate from Pass A so verifying prior fixes never anchors the blind net-diff audit. Check every prior inline thread and main-comment finding in current code (never trust commit messages), carry open findings forward (reply on open threads; keep earlier IDs on open `here` findings), name fixed findings in the verdict, and do not reopen minor preferences already answered reasonably.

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
