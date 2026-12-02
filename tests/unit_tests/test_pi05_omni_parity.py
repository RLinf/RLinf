# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import runpy
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "parity_tests/check_pi05_omni.py"
PARITY = runpy.run_path(str(SCRIPT))


def _actions() -> np.ndarray:
    values = np.zeros((2, PARITY["HORIZON"], PARITY["ACTION_DIM"]), dtype=np.float32)
    values[1] = 1
    return values


def test_parity_checks_reorder_and_drift_separately() -> None:
    actions = _actions()
    rlinf = {"singles": actions, "batch": actions, "swapped": actions[::-1]}
    omni = rlinf.copy()
    results = {"rlinf": rlinf, "omni": omni}
    tolerances = Namespace(
        atol=0.01, rlinf_batch_atol=0.002, omni_batch_atol=0.0001, reorder_atol=0
    )
    compare = PARITY["_compare"]
    assert compare(results, tolerances)["passed"]

    omni["swapped"] = actions
    failures = [
        key
        for key, check in compare(results, tolerances)["checks"].items()
        if not check["passed"]
    ]
    assert failures == ["omni_reorder"]

    rlinf["singles"] = actions + 0.001
    omni["singles"] = actions + 0.001
    omni["swapped"] = actions[::-1]
    failures = [
        key
        for key, check in compare(results, tolerances)["checks"].items()
        if not check["passed"]
    ]
    assert failures == ["omni_single_vs_batch"]


@pytest.mark.parametrize("invalid", ["shape", "nonfinite"])
def test_invalid_actions_are_rejected(tmp_path: Path, invalid: str) -> None:
    actions = _actions()
    if invalid == "shape":
        bad = actions[:1]
    else:
        bad = actions.copy()
        bad[0, 0, 0] = np.nan
    path = tmp_path / "actions.npz"
    np.savez(path, singles=actions, batch=bad, swapped=actions[::-1], runtime="{}")
    with pytest.raises(ValueError, match=invalid):
        PARITY["_read_sample"](path, "rlinf")


def test_failed_cli_run_replaces_prior_pass(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    report.write_text('{"status":"passed","passed":true}')
    result = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "reference",
            "--rlinf-batch-atol",
            "0.00001",
            "--reorder-atol",
            "0",
            "--libero-root",
            tmp_path,
            "--checkpoint-dir",
            tmp_path,
            "--tokenizer",
            tmp_path / "tokenizer.model",
            "--output",
            report,
            "--reference-output",
            tmp_path / "reference.npz",
        ],
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    failure = json.loads(report.read_text())
    assert failure["status"] == "error"
    assert failure["passed"] is False
    assert "model.safetensors" in failure["error"]


def test_input_digest_follows_tensor_content() -> None:
    actions = _actions()
    digest = PARITY["_tensor_digest"]
    assert digest({"z": actions, "a": actions}) == digest({"a": actions, "z": actions})
    assert digest({"actions": actions}) != digest({"actions": actions[::-1]})


@pytest.mark.parametrize(
    ("flag", "expected_status", "expected_passed"),
    [
        ("--output", "passed", True),
        ("--reference-output", "error", False),
    ],
)
@pytest.mark.parametrize("input_kind", ["checkpoint", "model_config", "script"])
def test_cli_does_not_overwrite_inputs(
    tmp_path: Path,
    flag: str,
    expected_status: str,
    expected_passed: bool,
    input_kind: str,
) -> None:
    script = tmp_path / "tests/parity_tests/check_pi05_omni.py"
    script.parent.mkdir(parents=True)
    script.write_bytes(SCRIPT.read_bytes())
    model_config = tmp_path / "examples/embodiment/config/model/pi0_5.yaml"
    model_config.parent.mkdir(parents=True)
    model_config.write_text("pi05: true\n")
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"checkpoint")
    protected = {
        "checkpoint": checkpoint,
        "model_config": model_config,
        "script": script,
    }[input_kind]
    previous_contents = protected.read_bytes()
    report = tmp_path / "report.json"
    report.write_text('{"status":"passed","passed":true}')
    paths = {
        "--output": report,
        "--reference-output": tmp_path / "reference.npz",
    }
    paths[flag] = protected
    result = subprocess.run(
        [
            sys.executable,
            script,
            "reference",
            "--rlinf-batch-atol",
            "0.00001",
            "--reorder-atol",
            "0",
            "--libero-root",
            tmp_path,
            "--checkpoint-dir",
            tmp_path,
            "--tokenizer",
            tmp_path / "tokenizer.model",
            "--output",
            paths["--output"],
            "--reference-output",
            paths["--reference-output"],
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode != 0
    assert "must not overwrite an input file" in result.stderr
    assert protected.read_bytes() == previous_contents
    result_report = json.loads(report.read_text())
    assert result_report["status"] == expected_status
    assert result_report["passed"] is expected_passed


def test_reference_without_omni_checks_rlinf_order() -> None:
    actions = _actions()
    outputs = {"singles": actions, "batch": actions, "swapped": actions}
    tolerances = Namespace(rlinf_batch_atol=0.0, reorder_atol=0.0)
    report = PARITY["_compare"]({"rlinf": outputs}, tolerances)
    assert not report["passed"]
    assert report["checks"]["rlinf_single_vs_batch"]["passed"]
    assert not report["checks"]["rlinf_reorder"]["passed"]


def test_unexpected_failure_has_error_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_sample(*_args: object) -> None:
        raise KeyError("batch")

    run = PARITY["_run"]
    monkeypatch.setitem(run.__globals__, "_run_backends", missing_sample)
    output = tmp_path / "report.json"
    args = Namespace(
        command="reference",
        output=output,
        reference_output=None,
        checkpoint_dir=tmp_path,
        tokenizer=tmp_path / "tokenizer.model",
        libero_root=tmp_path,
    )
    with pytest.raises(KeyError, match="batch"):
        run(args)
    result = json.loads(output.read_text())
    assert result["status"] == "error"
    assert not result["passed"]
    assert result["error"] == "'batch'"


@pytest.mark.parametrize(
    ("command", "native"),
    [("run", True), ("run", False), ("reference", True), ("reference", False)],
)
def test_numerics_mode_reaches_rlinf_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, native: bool
) -> None:
    main = PARITY["_main"]
    actions = _actions()
    workers = {}

    def gpu_sample(
        backend, source, checkpoint, inputs, output, *, rlinf_pytorch_numerics
    ):
        workers[backend] = rlinf_pytorch_numerics
        runtime = (
            {"pytorch_numerics": rlinf_pytorch_numerics} if backend == "rlinf" else {}
        )
        np.savez(
            output,
            singles=actions,
            batch=actions,
            swapped=actions[::-1],
            runtime=json.dumps(runtime),
        )

    def run_worker(argv, **kwargs):
        with monkeypatch.context() as worker:
            worker.setattr(sys, "argv", list(map(str, argv[1:])))
            assert main() == 0

    # Exercise both CLI parsers in process and substitute the GPU sampler.
    monkeypatch.setitem(main.__globals__, "_sample", gpu_sample)
    monkeypatch.setitem(
        main.__globals__, "_libero_inputs", lambda *_: {"noise": actions}
    )
    monkeypatch.setitem(main.__globals__, "_checkout", lambda *_: {})
    monkeypatch.setattr(subprocess, "run", run_worker)
    for filename in ("model.safetensors", "tokenizer.model"):
        (tmp_path / filename).touch()
    argv = [
        str(SCRIPT),
        command,
        "--libero-root",
        str(tmp_path),
        "--checkpoint-dir",
        str(tmp_path),
        "--tokenizer",
        str(tmp_path / "tokenizer.model"),
        "--output",
        str(tmp_path / "report.json"),
        "--reference-output",
        str(tmp_path / "ref.npz"),
        "--rlinf-batch-atol",
        "0",
        "--reorder-atol",
        "0",
    ]
    if command == "run":
        argv.extend(
            [
                "--omni-src",
                str(tmp_path),
                "--omni-python",
                sys.executable,
                "--omni-batch-atol",
                "0",
                "--atol",
                "0",
            ]
        )
    if native:
        argv.append("--rlinf-pytorch-numerics")
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    assert workers == (
        {"rlinf": native, "omni": False} if command == "run" else {"rlinf": native}
    )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["runtime"]["rlinf"]["pytorch_numerics"] is native
    with np.load(tmp_path / "ref.npz", allow_pickle=False) as bundle:
        assert (
            json.loads(str(bundle["metadata"]))["rlinf"]["pytorch_numerics"] is native
        )
