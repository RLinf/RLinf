# Mistakes agents make in code

Coding agents repeat a small set of mistakes in RLinf, and reviewers send them back each time. Go through this list before you report a change as done. Each line names the mistake and the fix; the rule behind it is in [patterns.md](patterns.md) or [AGENTS.md](../../../AGENTS.md).

## Design

| Mistake | Fix | Rule |
|---|---|---|
| A branch in shared code that names one model, env, or accelerator (`if model_type == ...`) | Put the behavior in the component, behind the hook or registry its kind already has | patterns.md § Generalize; don't special-case |
| A copy of an existing function or class with a few lines changed | Add a parameter or a hook to the original | § Generalize; don't special-case |
| A new registry, factory, flag, or config key for a single use | Use a direct constructor or the existing extension point | § Small abstractions with one owner |
| Public constructors exposing internal buffer sizes, byte thresholds, or tuning knobs | Keep internal tuning constants private with sensible defaults; expose only caller-facing options | AGENTS.md § Design and review principles, § Small abstractions with one owner |
| Fragmented per-format methods (e.g. `add_frame_route`/`add_json_route`, `post_frame`/`post_json`) | Expose one intuitive method name that handles payload types and sync/async handlers automatically | AGENTS.md § Design and review principles, § Small abstractions with one owner |
| Wrappers, managers, and layers that only forward calls | Call the owner directly | § Keep the common path direct |
| A fix at the call site that surfaced the bug, or repeated symptom patches stacked on a flawed design | Step back and fix the abstraction, ownership, or invariant at its owning layer | AGENTS.md § Design and review principles, § Fix at the owning layer |
| Brittle string parsing, error-message matching, or magic-prefix heuristics | Use an explicit protocol field, enum, structured type, or existing authoritative parser | AGENTS.md § Design and review principles, § Fix at the owning layer |
| Leaking class internals outside the class (`inspect.signature` parameter-name sniffing, cross-module `OtherClass._attr`, `isinstance` proxy branches in an inspector) | Encapsulate lifecycle/injection in `metaclass.__call__`, `__new__`, subclasses, or `@` decorators (`ConnectionMeta`/`EnvMeta`/`@local_only`) | § Small abstractions with one owner |
| Hardcoded mirror lists of sibling modules, method/hook names, client reserved names, or dataclass fields | Derive dynamically via `pkgutil.iter_modules`, `__mro__` inspection (`Worker`/`WorkerGroup`), `dataclasses.fields`, or decorators | § Small abstractions with one owner |
| Proxy classes declaring unsupported methods on the class and patching callers with exclusion lists or `supports_hook` | Bind only actually-supported public methods onto the instance (like `WorkerGroup._attach_cls_func`) and mark host-only helpers `@local_only` | § Small abstractions with one owner |
| `Path(__file__).parents[N]`, `PYTHONPATH` injection, `site-packages` checks, `sys._getframe`, or `type(x).__module__.startswith(...)` | Use `importlib.metadata` (PEP 610), explicit venv contracts, explicit state flags, or `isinstance` via `sys.modules.get(...)` | § Small abstractions with one owner, § Fix at the owning layer |
| Arbitrary small default timeouts on RPC/HTTP/sandbox operations | Default timeouts to `None` (caller-controlled) unless a protocol genuinely requires a bounded wait | § Small abstractions with one owner |
| Code that writes a user-settable config field, or derives config outside `rlinf/config.py` | Treat user fields as read-only; derive values in `rlinf/config.py` | § Configuration |
| A refactor that changes behavior on a backend, env, or task nobody compared | Compare every affected path with `main`; name, document, and test intended differences | § Preserve behavior |

## Defensive and dead code

| Mistake | Fix | Rule |
|---|---|---|
| `hasattr`, `getattr(x, "y", None)`, `isinstance` ladders, and `None` checks for states the caller never produces | Trust the contract inside RLinf; validate once at the boundary | § No unnecessary protection code |
| Replacing direct member access (`obj.attr`) with `getattr`/`hasattr` or adding guards in product code so incomplete test mocks or stubs pass | Access members directly and trust the contract; fix the test to use a real object or complete fixture | § No unnecessary protection code |
| `try: ... except Exception:` that logs and continues, bare `except`, `except: pass` | Let the error surface, or handle the specific exception with a clear message | § No unnecessary protection code |
| Retries, sleeps, fallbacks, and compatibility shims for failures nobody demonstrated | Remove them, or add the test that shows the failure | § No unnecessary protection code |
| Runtime safety nets, background sweep threads, or cascading bypass flags (`ignore_*`/`skip_*`/`allow_*`) built to let non-canonical or invalid callers limp along | Enforce an explicit single-owner contract at the API boundary and fail fast on invalid calls | § Small abstractions with one owner, § No unnecessary protection code |
| Artificial sandbox restrictions or mandatory type-registration boilerplate on internal framework paths | Keep the fast path automatic and fall back cleanly for uncommon inputs | AGENTS.md § Design and review principles, § No unnecessary protection code |
| Unused parameters, fields, helpers, and config keys; commented-out code; leftover debug output | Delete them | patterns.md § Code |
| Reformatting, renames, and drive-by refactors in code the change does not need | Keep the diff to what the task requires | patterns.md § Code |

## Conventions

| Mistake | Fix | Rule |
|---|---|---|
| `print` in product code | `self.log_*` in a worker, `get_logger()` elsewhere | AGENTS.md § Logging and errors |
| `torch.cuda` calls in code that runs on an accelerator | `self.torch_platform` or `Worker.torch_platform` | AGENTS.md § Accelerators |
| Importing a simulator, robot SDK, or model package at module top level | Import it inside the function or branch that uses it | AGENTS.md § Optional dependencies |
| Registering a component in the driver and expecting Ray workers to see it | Register at module import, or through `RLINF_EXT_MODULE` | AGENTS.md § Registration is per process |
| Hardcoded machine paths, GPU indices, hostnames, or credentials | Take them from config or the environment | patterns.md § Code |
| An exception or assert message that only restates the condition | Say what was expected and what was found | AGENTS.md § Logging and errors |
| Comments that narrate the code, repeat the signature, or tell the history of a fix | State the contract, the invariant, or the non-obvious reason, in one sentence | AGENTS.md § Comments and docstrings |
| Core hot paths (send/recv, codec loops, handshakes, IPC/barriers) with no stage comments | Add brief phase comments stating what each block does, routing conditions, and invariants | AGENTS.md § Comments and docstrings |
| Module docstrings focused on what a file does not import or internal mechanics | Describe the module's responsibility directly in 1–3 sentences | AGENTS.md § Comments and docstrings |
| A public function without type hints or a Google-style docstring, or using `Any` where a concrete class, `Literal`, `Protocol`, `TypedDict`, `NamedTuple`, `TypeVar`, or `@overload` applies | Add concrete type annotations (importing heavy/optional/cyclic types and mirroring lazy `__getattr__` exports under `if TYPE_CHECKING:`) and Google-style docstrings so Pylance/Pyright infers callers accurately | AGENTS.md § Ruff scopes, § Type annotations |
| A new file without `# Copyright <year> The RLinf Authors.`, or a new directory under `rlinf/` without `__init__.py` | Add them; the code check reports both | AGENTS.md § Package layout |

## Accuracy

| Mistake | Fix |
|---|---|
| Calling a function, flag, or config key that does not exist, guessed from a similar library or an older version | Read the code or the installed package before you use it |
| Changing a public name without updating its callers, configs, docs, and tests | Search the whole repository, and update everything in the same change |

## Tests

| Mistake | Fix | Rule |
|---|---|---|
| A new test file named after a fix, model, or symptom | Add the cases to the component's file in `tests/unit_tests/` | patterns.md § Tests |
| Bypassing `__init__` or decorators (`object.__new__`, `Cls.__new__`, `inspect.unwrap`) or patching private `_` RLinf internals | Construct real objects (via `testing_workers.py` for workers/runners) and test through the public contract | AGENTS.md § Tests |
| Injecting fake modules into `sys.modules` to avoid installing a package | Install lightweight deps in `.github/workflows/unit-tests.yml`, or run heavy-stack tests in the matching e2e workflow job with `pytest.importorskip` | AGENTS.md § Tests |
| Tests that are mostly mock setup, or that only assert a mock was called (`assert_called*`) | Use real objects; mock only vendor SDKs, hardware, and remote services | patterns.md § Tests |
| Stacking ad-hoc point-fix tests (`test_pr_*`, `test_round_*`, >120-line mega-tests, `time.sleep`) or duplicating E2E-covered flows with mocks | Extend the component's Hypothesis stateful/property model or table-driven contract tests, and skip mocked unit tests for E2E-covered integration flows | AGENTS.md § Tests |
| A test that passes without the change | Make it fail on `main` first, or delete it | patterns.md § Tests |
| Weakening an assertion, adding a skip, or editing the expected value so a failing test passes | Fix the code, or explain to the user why the expectation was wrong | AGENTS.md § Working with a human submitter |
| A GPU requirement in a test that needs none | Keep it runnable on CPU | AGENTS.md § Accelerators |

## Process

| Mistake | Fix |
|---|---|
| Starting before reading the closest current sibling on `main` | Read it first and match its shape |
| Reporting done without running anything, or saying tests passed when they were skipped | Run `python3 .agents/skills/route.py check` and the component's tests, and report what ran, on what hardware, and what failed |
| Leaving `TODO(agent)` or placeholder code | Finish it, or stop and ask the user; record known limits in the PR description |
| Committing unrelated files, generated output, or vendored edits | Stage only the change |
| Pushing, opening a PR, or posting a review without being asked | Do it only when the user asks |
