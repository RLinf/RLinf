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

"""Reward dataset review tool in toolkits/dexhand; no camera or GUI."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from rlinf.data.datasets.reward_model import RewardDatasetPayload
from toolkits.dexhand import review_classifier_data as review

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["wrist_1", "global"]


def make_payload(path, episode=0, split=False):
    image = torch.arange(8 * 10 * 3, dtype=torch.uint8).reshape(8, 10, 3)
    images = [torch.stack([image, image.flip(0)]) for _ in range(4)]
    metadata = {
        "camera_keys": KEYS,
        "preprocessing": {"color_space": "RGB"},
        "step_ids": [10, 20, 30, 40],
    }
    metadata["episode_ids" if split else "episode_id"] = (
        [episode] * 4 if split else episode
    )
    payload = RewardDatasetPayload(images, [0, 1, 0, 1], metadata)
    payload.save(str(path))
    return payload


@pytest.mark.parametrize("split", [False, True])
def test_review_filters_identifiers_and_exports_unique_images(tmp_path, split):
    paths = [tmp_path / f"episode_{i:06d}.pt" for i in range(2)]
    original = [make_payload(path, i, split) for i, path in enumerate(paths)]
    session = review.ReviewSession(paths)
    assert session.visible(1) == [1, 3, 5, 7]
    assert session.visible(0) == [0, 2, 4, 6]
    session.mark(1, False)
    session.mark(2, True)
    destination = session.save(tmp_path / "clean")
    cleaned = RewardDatasetPayload.load(str(destination / paths[0].name))
    assert cleaned.labels == [0, 0, 1]
    assert cleaned.metadata["step_ids"] == [10, 30, 40]
    if split:
        assert cleaned.metadata["episode_ids"] == [0, 0, 0]
    assert cleaned.metadata["camera_keys"] == KEYS
    assert len(list((destination / "images").rglob("*.png"))) == 14
    image_path = destination / "images/failure/view_0/0000_00000000.png"
    np.testing.assert_array_equal(
        cv2.imread(str(image_path)), original[0].images[0][0].numpy()[..., ::-1]
    )
    assert RewardDatasetPayload.load(str(paths[0])).labels == original[0].labels
    assert not session.dirty
    assert (
        json.loads((destination / "review.json").read_text())["samples"][1]["keep"]
        is False
    )


def test_replace_inputs_creates_exact_backup(tmp_path):
    path = tmp_path / "episode_000000.pt"
    make_payload(path)
    before = path.read_bytes()
    session = review.ReviewSession([path])
    session.mark(0, False)
    backup = session.save(None, replace_inputs=True, export_images=False)
    assert (backup / path.name).read_bytes() == before
    assert RewardDatasetPayload.load(str(path)).labels == [1, 0, 1]


def test_review_render_and_controls(tmp_path, monkeypatch):
    path = tmp_path / "episode_000000.pt"
    make_payload(path)
    session = review.ReviewSession([path])
    assert review.render(session, [], 0, 40).shape == (230, 1000, 3)
    monkeypatch.setenv("DISPLAY", ":test")
    for method in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, method, lambda *args: None)
    keys = iter([ord("1"), ord("b"), ord("0"), ord("g"), ord("s"), ord("q")])
    monkeypatch.setattr(cv2, "waitKeyEx", lambda _: next(keys))
    monkeypatch.setattr(review, "confirm", lambda _: True)
    args = argparse.Namespace(
        output_dir=tmp_path / "out",
        replace_inputs=False,
        no_export_images=True,
        display_height=40,
    )
    review.run_ui(session, args)
    assert session.decisions == [True, False, None, None]
    assert len(list(args.output_dir.glob("review_*/*.pt"))) == 1


def test_find_inputs_and_invalid_payloads(tmp_path):
    path = tmp_path / "data.pt"
    make_payload(path)
    assert review.find_inputs([str(tmp_path), str(path)]) == [path]
    with pytest.raises(FileNotFoundError):
        review.find_inputs([str(tmp_path / "missing*")])
    torch.save({"curr_obs": {}}, path)
    with pytest.raises(ValueError, match="images/labels"):
        review.ReviewSession([path])


def test_cli_help_does_not_import_hardware():
    result = subprocess.run(
        [sys.executable, "-m", "toolkits.dexhand.review_classifier_data", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--dry-run" in result.stdout


@pytest.mark.parametrize("chw", [False, True])
def test_legacy_single_view_review(tmp_path, chw):
    image = torch.arange(240, dtype=torch.uint8).reshape(8, 10, 3)
    if chw:
        image = image.permute(2, 0, 1)
    path = tmp_path / "legacy.pt"
    torch.save(RewardDatasetPayload([image], [1], {}).to_dict(), path)
    assert review.ReviewSession([path]).camera_keys == [["image"]]


def test_review_cli_dry_run(tmp_path):
    path = tmp_path / "episode_000000.pt"
    make_payload(path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolkits.dexhand.review_classifier_data",
            "--input",
            str(path),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "success=2, failure=2" in result.stdout + result.stderr
    assert list(tmp_path.iterdir()) == [path]
