---
name: code
description: "RLinf code, tests, configs, and CI (rlinf/, examples/, tests/, toolkits/, evaluations/, ray_utils/, .github/, any .py file): read before writing or changing them, then check the change. Covers RLinf's design patterns (extension points, containment, ownership, protection code, config), code conventions, unit-test layout and mocks, license headers, and CI path filters. Use before adding or changing a model, env, worker, runner, algorithm, config, or test, and to check such a change."
paths:
  - rlinf/**
  - examples/**
  - tests/**
  - toolkits/**
  - evaluations/**
  - ray_utils/**
  - .github/**
  - "**/*.py"
  - "*.yaml"
  - pyproject.toml
---

# Code

RLinf's design patterns are in [patterns.md](patterns.md), and the rules CI and reviewers enforce are in [AGENTS.md](../../../AGENTS.md). This skill says what to read before you change code and checks the change afterwards. Install, Docker, and e2e wiring for a new model or env belong to the [install](../install/SKILL.md) skill, and docs and README highlights to the [docs](../docs/SKILL.md) skill.

## Write

1. Find the closest current sibling on `main` and start from it: the newest model under `rlinf/models/embodiment/`, env under `rlinf/envs/`, or runner, worker, or algorithm of the same kind. `git log <base> -- <dir>` shows which one is recent, so you copy current conventions rather than legacy boilerplate.
2. Plug into the extension point the component kind already has, from the table in AGENTS.md § Extending RLinf, instead of adding a branch to shared code.
3. Read [patterns.md](patterns.md): its design philosophy first, then the Design, Code, and Tests patterns that apply to the change.
4. Put new tests in the component's existing file in `tests/unit_tests/`, through the public contract, and mock only what lies outside RLinf (patterns.md § Tests).
5. Start a new config YAML from the closest current one in `examples/`, keep values static, and override only what differs from the Hydra `defaults` (patterns.md § Configuration).
6. Add every new `.py`, test, or root YAML file to the path filter in `.github/workflows/ci-tests.yml` whose tests exercise it.
7. Before you finish, go through [mistakes.md](mistakes.md), the mistakes agents most often make in RLinf code, then run the check below and the unit tests of the component you changed (AGENTS.md § Setup and commands).

## Check

```bash
python3 .agents/skills/code/check.py              # files changed against main
python3 .agents/skills/code/check.py FILE ...
```

It prints findings in the shared format of [README.md](../README.md#findings):

| Rule | Severity | Reports |
|---|---|---|
| `code/pre-commit` | major | `pre-commit run --files` fails: Ruff lint and format, and the license header where Ruff applies. Ruff runs with `--fix`, so run the check again after it rewrites a file. |
| `code/init` | major | a directory under `rlinf/` with Python files and no `__init__.py` |
| `code/license` | major or minor | a new Python file without `# Copyright <year> The RLinf Authors.` (major), or with a year other than the current one (minor) |
| `code/ci-filter` | major | a changed file that CI's `filter-coverage-test` would reject |
| `code/defensive-attr-probe` | major or minor | an added `hasattr` or 3-arg `getattr(..., default)` in `rlinf/` product code (`major` when probing `self`, `minor` otherwise — reserve for optional external/runtime-version APIs, never to appease mocks/stubs) |
| `code/frame-hack` | major | call-frame inspection (`sys._getframe`, `inspect.currentframe`, `inspect.stack`) in `rlinf/` product code |
| `code/path-layout-hack` | major | repo-layout or `PYTHONPATH` heuristics (`Path(__file__)...parents[N]`, nested `dirname`, `PYTHONPATH` mutation, `site-packages` string checks) that break wheel installs |
| `code/string-type-sniff` | minor | comparing `type(x).__module__`/`__name__` to strings instead of using `isinstance` or polymorphism |
| `code/signature-sniff` | minor | added `inspect.signature` parameter-name sniffing in `rlinf/` instead of OOP encapsulation (`metaclass.__call__`, `__new__`, subclassing) |
| `code/cross-private-access` | minor | reaching into another class's `_` private member across modules (`OtherClass._attr`) |
| `code/hardcoded-name-set` | minor | large hardcoded identifier/module lists (`>= 8` items) that mirror another class, dataclass, or package instead of deriving dynamically |
| `code/test-layout` | major or minor | a new file in `tests/unit_tests/` (`major` when named after a fix/bug/PR/issue, `minor` otherwise) |
| `code/test-object-new` | major | added `object.__new__(...)`, `Cls.__new__(...)`, or `inspect.unwrap(...)` in tests bypassing `__init__` or decorators |
| `code/test-adhoc-dump-name` | major | added grab-bag test named after a review round, PR, or phase (`test_review_*`, `test_round*`, `test_pr*`) |
| `code/test-private-patch` | major | added `monkeypatch.setattr` / `mock.patch` / `setattr` targeting a private `_` member |
| `code/test-sys-modules-fake` | major | injecting a non-`None` fake module into `sys.modules` in `tests/unit_tests/` instead of installing the real dependency in CI |
| `code/test-mock-only-assertions` | major | a new test function whose only assertions are `assert_called*` mock checks with zero real state/behavior assertions |
| `code/test-mock-heavy` | minor | a new test function constructing `>= 5` `Mock`/`MagicMock`/`AsyncMock` instances |
| `code/test-internal-patch` | minor | added `patch("rlinf.<public>")` targeting an RLinf module symbol in `tests/unit_tests/` |
| `code/test-mega-function` | minor | added test function over 120 lines (excluding Hypothesis `RuleBasedStateMachine` models) |
| `code/test-sleep-sync` | minor | added `time.sleep(...)` in `tests/unit_tests/` instead of `Event`/`Barrier`/explicit timestamps |

Then go through what a script cannot decide, for every changed function, compared with its version on `main`. [mistakes.md](mistakes.md) lists the concrete forms these take:

- [ ] The change extends an existing mechanism; shared code gains no branch that names a model, env, or accelerator (patterns.md § Generalize; don't special-case, § Contain component code).
- [ ] Each resource has one owner, class internals stay encapsulated inside the owning class (`metaclass.__call__`, `__new__`, subclasses, or `@` decorators rather than external signature sniffing, cross-module `_` access, or hardcoded mirror lists), proxies expose only the public methods they actually support, and no layout/frame/string-type heuristics replace standard Python packaging or explicit types (§ Small abstractions with one owner, § Fix at the owning layer).
- [ ] Public APIs are minimal and intuitive for a first-time caller, with no protection code for states the caller cannot produce, no artificial sandbox/registration boilerplate, and boundary-only validation (§ Small abstractions with one owner, § No unnecessary protection code).
- [ ] Behavior is preserved on every affected backend, env, model, and task, or the difference is named, documented, and tested (§ Preserve behavior).
- [ ] No new function, field, or config key without a caller or consumer, and no changed line that does not serve the change.
- [ ] Code conventions hold: logging through `self.log_*` or `get_logger()`, `self.torch_platform` instead of `torch.cuda`, concrete type annotations (`if TYPE_CHECKING:`, `@overload` for mode/async flags, minimal `Any`) and Google-style docstrings on public APIs, brief phase comments on core hot paths and multi-stage routines, concise comments elsewhere, and messages that say what was expected and what was found (§ Code).
- [ ] Tests fail without the change, use real objects, mock only the process edge, and carry `@pytest.mark.placement` when they host parts in scheduler workers (§ Tests).
