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

"""Unit and integration tests for the thin ``rlinf`` CLI."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import venv
from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from rlinf.cli import main
from rlinf.cli.catalog import (
    RUNNER_SPECS,
    RecipeCatalog,
    RecipeMode,
)
from rlinf.cli.doctor import CheckStatus, EnvironmentDoctor
from rlinf.cli.installer import EnvironmentInstaller, InstallPlan
from rlinf.cli.launcher import (
    LaunchPlan,
    LaunchPlanner,
    VenvResolver,
)
from rlinf.cli.shell import ShellHookManager

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = RecipeCatalog(REPO_ROOT)
PLANNER = LaunchPlanner(REPO_ROOT)
INSTALLER = EnvironmentInstaller(REPO_ROOT)


def test_find_repo_root_and_featured_recipes_exist():
    root = RecipeCatalog.find_repo_root(REPO_ROOT)
    assert root == REPO_ROOT

    recipes = RecipeCatalog(root).discover()
    assert len(recipes) >= 200

    # Every discovered recipe must reference a real config file and entry script,
    # and helper configs must be excluded.
    for spec in recipes:
        assert spec.config_file.is_file(), f"Missing config file: {spec.config_file}"
        assert spec.entry_script.is_file(), f"Missing entry script: {spec.entry_script}"
        assert not spec.name.startswith("base_")
        assert spec.name != "tp_comm_overlap_cfg"

    index = {(r.runner, r.mode, r.name) for r in recipes}
    for key in RecipeCatalog.FEATURED_RECIPES:
        assert key in index, f"Featured recipe missing from catalog: {key}"


def test_list_default_featured_and_filters():
    out = io.StringIO()
    err = io.StringIO()
    rc = main(["list"], repo_root=REPO_ROOT, stream=out, err_stream=err)
    assert rc == 0
    assert err.getvalue() == ""
    text = out.getvalue()
    assert "featured recipes" in text
    assert "maniskill_ppo_mlp" in text

    out_all = io.StringIO()
    rc = main(
        ["list", "--runner", "sft", "--model", "openpi"],
        repo_root=REPO_ROOT,
        stream=out_all,
    )
    assert rc == 0
    assert "libero_sft_openpi" in out_all.getvalue()
    assert "featured recipes" not in out_all.getvalue()

    recipes = CATALOG.discover()
    libero_evals = RecipeCatalog.filter_recipes(
        recipes, mode=RecipeMode.EVAL, env="libero"
    )
    assert libero_evals
    assert all(r.mode == RecipeMode.EVAL for r in libero_evals)


@pytest.mark.parametrize(
    ("mode", "target", "expected_runner", "expected_script_name"),
    [
        (
            RecipeMode.TRAIN,
            "maniskill_ppo_mlp",
            "embodied",
            "train_embodied_agent.py",
        ),
        (
            RecipeMode.TRAIN,
            "maniskill_sac_mlp_async",
            "embodied/async",
            "train_async.py",
        ),
        (
            RecipeMode.TRAIN,
            "libero_sft_openpi",
            "sft/vla",
            "train_vla_sft.py",
        ),
        (
            RecipeMode.TRAIN,
            "qwen3_vl_sft_vlm",
            "sft/vlm",
            "train_vlm_sft.py",
        ),
        (
            RecipeMode.TRAIN,
            "d4rl_iql_mujoco",
            "offline_rl/embodied",
            "train_offline_rl.py",
        ),
        (
            RecipeMode.TRAIN,
            "cfg_rl_openpi",
            "offline_rl/cfg_rl",
            "train_cfg.py",
        ),
        (
            RecipeMode.TRAIN,
            "recap_value_model_sft",
            "offline_rl/recap",
            "train_value.py",
        ),
        (
            RecipeMode.TRAIN,
            "steam_value_model_sft",
            "offline_rl/steam",
            "train_steam.py",
        ),
        (
            RecipeMode.TRAIN,
            "sd3_nft_ocr",
            "diffusion",
            "train_embodied_agent.py",
        ),
        (
            RecipeMode.TRAIN,
            "qwen2.5-1.5b-grpo-megatron",
            "reasoning",
            "main_grpo.py",
        ),
        (
            RecipeMode.TRAIN,
            "searchr1/train_qwen2.5",
            "agent/searchr1",
            "train.py",
        ),
        (
            RecipeMode.EVAL,
            "libero_spatial_openpi_pi05_eval",
            "embodied",
            "eval_embodied_agent.py",
        ),
        (
            RecipeMode.EVAL,
            "searchr1/eval_qwen2.5",
            "agent/searchr1",
            "eval.py",
        ),
        (
            RecipeMode.EVAL,
            "realworld_teleop",
            "reward",
            "eval_realworld_teleop.py",
        ),
        (
            RecipeMode.COLLECT,
            "realworld_collect_data",
            "embodied",
            "collect_real_data.py",
        ),
        (
            RecipeMode.COLLECT,
            "realworld_collect_dataset",
            "reward",
            "realworld_collect_process_dataset.py",
        ),
    ],
)
def test_resolve_recipe_across_runners(
    mode, target, expected_runner, expected_script_name
):
    spec = CATALOG.resolve(target, mode)
    assert spec.runner == expected_runner
    assert spec.mode == mode
    assert spec.entry_script.name == expected_script_name


@pytest.mark.parametrize(
    ("mode", "rel_yaml", "expected_runner", "expected_script_name"),
    [
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/embodied/maniskill_sac_mlp.yaml",
            "embodied",
            "train_embodied_agent.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/embodied/maniskill_sac_mlp_async.yaml",
            "embodied/async",
            "train_async.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/embodied/d4rl_iql_mujoco.yaml",
            "offline_rl/embodied",
            "train_offline_rl.py",
        ),
        (
            RecipeMode.COLLECT,
            "tests/e2e_tests/embodied/realworld_collect_dataset_mock.yaml",
            "reward",
            "realworld_collect_process_dataset.py",
        ),
        (
            RecipeMode.EVAL,
            "tests/e2e_tests/evaluations/maniskill_sac_mlp_async_decoupled_eval.yaml",
            "embodied",
            "eval_embodied_agent.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/sft/maniskill_sft_openpi.yaml",
            "sft/vla",
            "train_vla_sft.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/sft/robo2vlm_sft_train.yaml",
            "sft/vlm",
            "train_vlm_sft.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/sft/resnet_reward_training.yaml",
            "reward",
            "train_reward_model.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/offline_rl/recap_cfg_openpi_libero.yaml",
            "offline_rl/cfg_rl",
            "train_cfg.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/offline_rl/recap_value_model_sft_libero.yaml",
            "offline_rl/recap",
            "train_value.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/offline_rl/steam_value_model_sft_libero.yaml",
            "offline_rl/steam",
            "train_steam.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/reasoning/qwen2.5-1.5b-grpo-collocated-mg-sgl.yaml",
            "reasoning",
            "main_grpo.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/agent/searchr1/qwen2.5-1.5b-megatron.yaml",
            "agent/searchr1",
            "train.py",
        ),
        (
            RecipeMode.EVAL,
            "tests/e2e_tests/agent/searchr1/qwen2.5-1.5b-eval.yaml",
            "agent/searchr1",
            "eval.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/agent/wideseek/qwen3-train.yaml",
            "agent/wideseek_r1",
            "train.py",
        ),
        (
            RecipeMode.EVAL,
            "tests/e2e_tests/agent/wideseek/qwen3-eval.yaml",
            "agent/wideseek_r1",
            "eval.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/agent/rstar2/qwen2.5-1.5b-megatron.yaml",
            "agent/rstar2",
            "main_rstar2.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/agent/coding_online_rl/qwen2.5-1.5b-ppo.yaml",
            "agent/coding_online_rl",
            "main_coding_online_rl.py",
        ),
        (
            RecipeMode.TRAIN,
            "tests/e2e_tests/agentlightning/qwen2.5-1.5b-multiturn.yaml",
            "agent/calc_x",
            "main.py",
        ),
    ],
)
def test_resolve_e2e_yaml_targets_preserve_log_path(
    mode, rel_yaml, expected_runner, expected_script_name
):
    yaml_path = REPO_ROOT / rel_yaml
    assert yaml_path.is_file()
    spec = CATALOG.resolve(str(yaml_path), mode)
    assert spec.runner == expected_runner
    assert spec.entry_script.name == expected_script_name
    assert spec.inject_log_path is False

    plan = PLANNER.build_plan(spec, base_env={})
    # E2E configs own their runner.logger.log_path unless --log-dir is passed.
    assert not any(a.startswith("runner.logger.log_path=") for a in plan.command)


def test_resolve_async_override_and_eval_embodied_fallback():
    async_spec = CATALOG.resolve(
        "maniskill_ppo_mlp",
        RecipeMode.TRAIN,
        use_async=True,
    )
    assert async_spec.entry_script.name == "train_async.py"

    eval_spec = CATALOG.resolve("maniskill_ppo_mlp", RecipeMode.EVAL)
    assert eval_spec.mode == RecipeMode.EVAL
    assert eval_spec.entry_script.name == "eval_embodied_agent.py"
    assert eval_spec.config_dir == REPO_ROOT / "examples/embodiment/config"


def test_resolve_external_yaml_adds_hydra_config_dir(tmp_path):
    custom_yaml = tmp_path / "my_custom_exp.yaml"
    custom_yaml.write_text(
        "defaults:\n  - env/maniskill_pick_cube@env.train\n"
        "runner:\n  type: embodied\n  max_epochs: 5\n",
        encoding="utf-8",
    )

    spec = CATALOG.resolve(str(custom_yaml), RecipeMode.TRAIN)
    assert spec.config_file == custom_yaml.resolve()
    assert spec.config_dir == tmp_path.resolve()
    assert spec.name == "my_custom_exp"
    assert (
        spec.entry_script == REPO_ROOT / "examples/embodiment/train_embodied_agent.py"
    )
    assert (REPO_ROOT / "examples/embodiment/config") in spec.searchpath

    plan = PLANNER.build_plan(
        spec,
        overrides=["runner.max_epochs=2", "+extra.flag=true"],
        log_dir=tmp_path / "logs",
        base_env={"MUJOCO_GL": "osmesa"},
    )
    cfg_dir_idx = plan.command.index("--config-dir")
    assert plan.command[cfg_dir_idx + 1] == str(
        REPO_ROOT / "examples/embodiment/config"
    )
    assert f"runner.logger.log_path={(tmp_path / 'logs').resolve()}" in plan.command
    assert plan.command[-2:] == ["runner.max_epochs=2", "+extra.flag=true"]
    assert plan.env["MUJOCO_GL"] == "osmesa"
    assert plan.env["REPO_PATH"] == str(REPO_ROOT)


def test_resource_and_multinode_env_vars_are_preserved():
    spec = CATALOG.resolve("libero_spatial_openpi_pi05_eval", RecipeMode.EVAL)
    caller_env = {
        "RLINF_NODE_RANK": "1",
        "RLINF_COMM_NET_DEVICES": "eth0",
        "CUDA_VISIBLE_DEVICES": "2,3",
        "MUJOCO_GL": "osmesa",
        "LIBERO_TYPE": "pro",
        "OMNIGIBSON_DATA_PATH": "/data/og",
        "ISAAC_PATH": "/opt/isaac",
        "RLINF_ROBOT_MOCKS": "1",
        "PYTHONPATH": "/custom/mocks:/other/path",
    }
    plan = PLANNER.build_plan(spec, base_env=caller_env)
    assert plan.env["RLINF_NODE_RANK"] == "1"
    assert plan.env["RLINF_COMM_NET_DEVICES"] == "eth0"
    assert plan.env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert plan.env["MUJOCO_GL"] == "osmesa"
    assert plan.env["LIBERO_TYPE"] == "pro"
    assert plan.env["LIBERO_PERTURBATION"] == "all"
    assert plan.env["OMNIGIBSON_DATASET_PATH"] == "/data/og/behavior-1k-assets/"
    assert plan.env["EXP_PATH"] == "/opt/isaac/apps"
    assert plan.env["RLINF_ROBOT_MOCKS"] == "1"
    # Existing PYTHONPATH entries are preserved in order after repo root.
    py_parts = plan.env["PYTHONPATH"].split(os.pathsep)
    assert py_parts[0] == str(REPO_ROOT)
    assert py_parts.index("/custom/mocks") < py_parts.index("/other/path")


@pytest.mark.parametrize(
    ("mode", "target"),
    [
        (RecipeMode.TRAIN, "maniskill_ppo_mlp"),
        (RecipeMode.EVAL, "libero_spatial_openpi_pi05_eval"),
        (RecipeMode.TRAIN, "libero_sft_openpi"),
        (RecipeMode.TRAIN, "sd3_nft_ocr"),
        (RecipeMode.TRAIN, "reward_training"),
        (RecipeMode.EVAL, "realworld_teleop"),
        (RecipeMode.COLLECT, "realworld_collect_dataset"),
        (RecipeMode.TRAIN, "d4rl_iql_mujoco"),
        (RecipeMode.TRAIN, "qwen2.5-1.5b-grpo-megatron"),
    ],
)
def test_hydra_compose_resolves_repo_env_interpolations(mode, target, monkeypatch):
    spec = CATALOG.resolve(target, mode)
    plan = PLANNER.build_plan(spec, base_env={})

    for key in (
        "REPO_PATH",
        "EMBODIED_PATH",
        "EVALUATIONS_PATH",
        "DIFFUSION_PATH",
        "REWARD_PATH",
        "VLM_PATH",
    ):
        if key in plan.env:
            monkeypatch.setenv(key, plan.env[key])
        else:
            monkeypatch.delenv(key, raising=False)

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.1", config_dir=str(spec.config_dir)):
        cfg = compose(config_name=spec.name)
    assert OmegaConf.to_container(cfg, resolve=False) is not None
    GlobalHydra.instance().clear()


def test_build_launch_plan_preserves_explicit_log_path_override():
    spec = CATALOG.resolve("maniskill_ppo_mlp", RecipeMode.TRAIN)
    plan = PLANNER.build_plan(
        spec,
        overrides=["runner.logger.log_path=/tmp/custom_logs"],
        base_env={},
    )
    log_path_args = [
        arg for arg in plan.command if arg.startswith("runner.logger.log_path=")
    ]
    assert log_path_args == ["runner.logger.log_path=/tmp/custom_logs"]
    assert plan.env["MUJOCO_GL"] == "egl"
    assert plan.env["PYOPENGL_PLATFORM"] == "egl"


def test_cli_dry_run_forwards_hydra_overrides():
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        [
            "train",
            "maniskill_ppo_mlp",
            "--dry-run",
            "runner.max_epochs=10",
            "+custom.key=1",
            "~unused",
        ],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0
    assert err.getvalue() == ""
    output = out.getvalue()
    assert "train_embodied_agent.py" in output
    assert "--config-name maniskill_ppo_mlp" in output
    assert "runner.max_epochs=10" in output
    assert "+custom.key=1" in output
    assert "~unused" in output


def test_cli_unknown_recipe_reports_suggestions():
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["train", "maniskill_ppo_mlpp"],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 2
    assert "Did you mean:" in err.getvalue()
    assert "maniskill_ppo_mlp" in err.getvalue()


def test_execute_launch_plan_streams_and_propagates_exit_code(tmp_path):
    spec = CATALOG.resolve("maniskill_ppo_mlp", RecipeMode.TRAIN)
    log_dir = tmp_path / "run_log"
    plan = PLANNER.build_plan(spec, log_dir=log_dir, base_env={})

    ok_plan = LaunchPlan(
        recipe=plan.recipe,
        command=[sys.executable, "-c", "import sys; sys.stdout.write('hello-cli\\n')"],
        env=plan.env,
        log_dir=plan.log_dir,
        log_file=plan.log_file,
    )
    out = io.StringIO()
    assert LaunchPlanner.execute(ok_plan, dry_run=False, stream=out) == 0
    assert "hello-cli" in out.getvalue()
    assert plan.log_file is not None and plan.log_file.is_file()
    assert "hello-cli" in plan.log_file.read_text(encoding="utf-8")

    # Non-zero exit codes must never be masked by log streaming.
    fail_plan = LaunchPlan(
        recipe=plan.recipe,
        command=[sys.executable, "-c", "import sys; sys.exit(7)"],
        env=plan.env,
        log_dir=plan.log_dir,
        log_file=plan.log_file,
    )
    assert LaunchPlanner.execute(fail_plan, dry_run=False, stream=io.StringIO()) == 7


def test_execute_launch_plan_forwards_sigterm_to_child(tmp_path):
    marker = tmp_path / "child_sigterm_handled"
    ready = tmp_path / "child_ready"
    child_code = (
        "import signal, sys, time\n"
        f"marker, ready = {str(marker)!r}, {str(ready)!r}\n"
        "def _h(signum, _):\n"
        "    open(marker, 'w').write(str(signum))\n"
        "    sys.exit(42)\n"
        "signal.signal(signal.SIGTERM, _h)\n"
        "open(ready, 'w').write('ok')\n"
        "time.sleep(30)\n"
    )
    runner_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from rlinf.cli.catalog import RecipeCatalog, RecipeMode\n"
        "from rlinf.cli.launcher import LaunchPlan, LaunchPlanner\n"
        f"repo = Path({str(REPO_ROOT)!r})\n"
        "spec = RecipeCatalog(repo).resolve('maniskill_ppo_mlp', RecipeMode.TRAIN)\n"
        "base = LaunchPlanner(repo).build_plan(spec, base_env={})\n"
        f"plan = LaunchPlan(base.recipe, [sys.executable, '-c', {child_code!r}], base.env, None, None)\n"
        "sys.exit(LaunchPlanner.execute(plan))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.Popen([sys.executable, "-c", runner_code], env=env)
    deadline = time.monotonic() + 10.0
    while not ready.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ready.is_file(), "Child process did not become ready in time"

    proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=10)
    assert rc == 42
    assert marker.read_text(encoding="utf-8") == str(int(signal.SIGTERM))


def test_e2e_configs_launch_directly_via_rlinf_cli(tmp_path):
    # Verify representative e2e YAML configs across all families launch directly
    # through the rlinf-cli entry point with no shell wrapper or manual venv activation.
    cli_launcher = [
        sys.executable,
        "-c",
        "import sys; sys.path.insert(0, 'cli'); from rlinf_cli import main; raise SystemExit(main())",
    ]

    cases = [
        (
            [
                "train",
                "tests/e2e_tests/embodied/maniskill_sac_mlp.yaml",
                "--dry-run",
                "runner.max_epochs=1",
            ],
            {},
            "train_embodied_agent.py",
            "maniskill_sac_mlp",
        ),
        (
            [
                "train",
                "tests/e2e_tests/embodied/maniskill_async_ppo_openpi_pi05_musa.yaml",
                "--dry-run",
            ],
            {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"},
            "MUJOCO_GL=osmesa",
            "maniskill_async_ppo_openpi_pi05_musa",
        ),
        (
            [
                "train",
                "tests/e2e_tests/embodied/realworld_dual_franka_mock_sac_cnn.yaml",
                "--dry-run",
            ],
            {"RLINF_ROBOT_MOCKS": "1"},
            "tests/robot_mocks",
            "realworld_dual_franka_mock_sac_cnn",
        ),
        (
            [
                "collect",
                "tests/e2e_tests/embodied/realworld_collect_dataset_mock.yaml",
                "--dry-run",
            ],
            {"RLINF_ROBOT_MOCKS": "1"},
            "realworld_collect_process_dataset.py",
            "realworld_collect_dataset_mock",
        ),
        (
            [
                "eval",
                "tests/e2e_tests/embodied/maniskill_sac_mlp.yaml",
                "--dry-run",
            ],
            {},
            "eval_embodied_agent.py",
            "maniskill_sac_mlp",
        ),
        (
            [
                "train",
                "tests/e2e_tests/offline_rl/recap_value_model_sft_libero.yaml",
                "--dry-run",
            ],
            {},
            "train_value.py",
            "recap_value_model_sft_libero",
        ),
        (
            [
                "train",
                "tests/e2e_tests/offline_rl/steam_value_model_sft_libero.yaml",
                "--dry-run",
            ],
            {},
            "train_steam.py",
            "steam_value_model_sft_libero",
        ),
        (
            [
                "train",
                "tests/e2e_tests/dynamic_scheduler/qwen2.5-1.5b-grpo-dynamic-mg-sgl.yaml",
                "--dry-run",
            ],
            {},
            "main_grpo.py",
            "qwen2.5-1.5b-grpo-dynamic-mg-sgl",
        ),
        (
            [
                "train",
                "tests/e2e_tests/agent/coding_online_rl/qwen2.5-1.5b-ppo.yaml",
                "--dry-run",
            ],
            {},
            "main_coding_online_rl.py",
            "qwen2.5-1.5b-ppo",
        ),
        (
            [
                "train",
                "tests/e2e_tests/agent/rstar2/qwen2.5-1.5b-megatron.yaml",
                "--dry-run",
            ],
            {},
            "main_rstar2.py",
            "qwen2.5-1.5b-megatron",
        ),
        (
            [
                "train",
                "tests/e2e_tests/agent/wideseek/qwen3-train.yaml",
                "--dry-run",
            ],
            {},
            "examples/agent/wideseek_r1/train.py",
            "qwen3-train",
        ),
        (
            [
                "eval",
                "tests/e2e_tests/agent/wideseek/qwen3-eval.yaml",
                "--dry-run",
            ],
            {},
            "examples/agent/wideseek_r1/eval.py",
            "qwen3-eval",
        ),
        (
            [
                "train",
                "tests/e2e_tests/agentlightning/qwen2.5-1.5b-multiturn.yaml",
                "--dry-run",
            ],
            {},
            "examples/agent/agentlightning/calc_x/main.py",
            "qwen2.5-1.5b-multiturn",
        ),
        (
            [
                "train",
                "tests/e2e_tests/embodied/maniskill_sac_mlp_async.yaml",
                "--dry-run",
            ],
            {},
            "train_async.py",
            "maniskill_sac_mlp_async",
        ),
        (
            [
                "train",
                "tests/e2e_tests/embodied/d4rl_iql_mujoco.yaml",
                "--dry-run",
            ],
            {},
            "train_offline_rl.py",
            "d4rl_iql_mujoco",
        ),
        (
            [
                "eval",
                "tests/e2e_tests/evaluations/maniskill_sac_mlp_async_decoupled_eval.yaml",
                "--dry-run",
            ],
            {},
            "eval_embodied_agent.py",
            "maniskill_sac_mlp_async_decoupled_eval",
        ),
        (
            [
                "train",
                "tests/e2e_tests/sft/maniskill_sft_openpi.yaml",
                "--dry-run",
            ],
            {},
            "train_vla_sft.py",
            "maniskill_sft_openpi",
        ),
        (
            [
                "train",
                "tests/e2e_tests/sft/robo2vlm_sft_train.yaml",
                "--dry-run",
            ],
            {},
            "train_vlm_sft.py",
            "robo2vlm_sft_train",
        ),
        (
            [
                "train",
                "tests/e2e_tests/sft/resnet_reward_training.yaml",
                "--dry-run",
            ],
            {},
            "train_reward_model.py",
            "resnet_reward_training",
        ),
        (
            [
                "train",
                "tests/e2e_tests/offline_rl/recap_cfg_openpi_libero.yaml",
                "--dry-run",
            ],
            {},
            "train_cfg.py",
            "recap_cfg_openpi_libero",
        ),
        (
            [
                "train",
                "tests/e2e_tests/reasoning/qwen2.5-1.5b-ppo-collocated-mg-sgl.yaml",
                "--dry-run",
            ],
            {},
            "main_grpo.py",
            "qwen2.5-1.5b-ppo-collocated-mg-sgl",
        ),
        (
            [
                "train",
                "tests/e2e_tests/agent/searchr1/qwen2.5-1.5b-megatron.yaml",
                "--dry-run",
            ],
            {},
            "examples/agent/searchr1/train.py",
            "qwen2.5-1.5b-megatron",
        ),
        (
            [
                "eval",
                "tests/e2e_tests/agent/searchr1/qwen2.5-1.5b-eval.yaml",
                "--dry-run",
            ],
            {},
            "examples/agent/searchr1/eval.py",
            "qwen2.5-1.5b-eval",
        ),
    ]

    for cli_args, extra_env, expected_token, expected_cfg in cases:
        env = dict(os.environ)
        env.pop("RLINF_ROBOT_MOCKS", None)
        env.update(extra_env)
        proc = subprocess.run(
            [*cli_launcher, *cli_args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{cli_args} failed:\n{proc.stderr}"
        assert expected_token in proc.stdout, (
            f"Expected {expected_token!r} in output of {cli_args}:\n{proc.stdout}"
        )
        assert f"--config-name {expected_cfg}" in proc.stdout


def test_load_activate_env_preserves_caller_pythonpath_precedence(tmp_path):
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "activate").write_text(
        'export PYTHONPATH="/venv/megatron:$PYTHONPATH"\n'
        'export CUSTOM_VENV_FLAG="from_activate"\n',
        encoding="utf-8",
    )
    loaded = VenvResolver.load_activate_env(
        venv,
        {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": "/caller/megatron:/caller/extra",
        },
    )
    parts = loaded["PYTHONPATH"].split(os.pathsep)
    assert parts[:3] == ["/caller/megatron", "/caller/extra", "/venv/megatron"]
    assert loaded["CUSTOM_VENV_FLAG"] == "from_activate"


def test_build_env_adds_robot_mocks_pythonpath_only_when_enabled():
    spec = CATALOG.resolve(
        "tests/e2e_tests/embodied/realworld_dual_franka_mock_sac_cnn.yaml",
        RecipeMode.TRAIN,
    )
    without_mocks = PLANNER.build_plan(spec, base_env={})
    without_parts = without_mocks.env["PYTHONPATH"].split(os.pathsep)
    assert str(REPO_ROOT / "tests/robot_mocks") not in without_parts

    with_mocks = PLANNER.build_plan(spec, base_env={"RLINF_ROBOT_MOCKS": "1"})
    with_parts = with_mocks.env["PYTHONPATH"].split(os.pathsep)
    assert with_parts[0] == str(REPO_ROOT)
    assert str(REPO_ROOT / "tests") in with_parts
    assert str(REPO_ROOT / "tests/robot_mocks") in with_parts


def test_doctor_runs_cleanly_and_surfaces_resource_env(monkeypatch):
    monkeypatch.setenv("RLINF_NODE_RANK", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    results = EnvironmentDoctor(repo_root=REPO_ROOT).run(check_network=False)
    names = [r.name for r in results]
    assert names == [
        "Python",
        "Repository",
        "Accelerators",
        "Rendering",
        "Ray",
        "Hugging Face",
    ]
    by_name = {r.name: r for r in results}
    assert by_name["Python"].status == CheckStatus.OK
    assert by_name["Repository"].status == CheckStatus.OK
    assert "CUDA_VISIBLE_DEVICES=0,1" in by_name["Accelerators"].detail
    assert "RLINF_NODE_RANK=2" in by_name["Ray"].detail

    expected_rc = 1 if any(r.status == CheckStatus.FAIL for r in results) else 0
    out = io.StringIO()
    rc = main(["doctor"], repo_root=REPO_ROOT, stream=out)
    assert rc == expected_rc
    assert "[OK  ] Python" in out.getvalue()
    assert "[OK  ] Repository" in out.getvalue()

    out_json = io.StringIO()
    rc_json = main(["doctor", "--json"], repo_root=REPO_ROOT, stream=out_json)
    assert rc_json == expected_rc
    parsed = json.loads(out_json.getvalue())
    assert [entry["name"] for entry in parsed] == names


def test_doctor_warns_on_ray_cluster_version_mismatch(monkeypatch):
    from rlinf.cli import doctor as doctor_mod

    monkeypatch.setattr(doctor_mod.shutil, "which", lambda cmd: "/fake/ray")
    monkeypatch.setattr(
        doctor_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=["/fake/ray", "status"],
            returncode=1,
            stdout="",
            stderr="RuntimeError: Ray version mismatch: cluster has Ray version 2.56.1",
        ),
    )
    res = EnvironmentDoctor._check_ray()
    assert res.status == CheckStatus.WARN
    assert "version mismatch" in res.detail


def test_cli_no_args_and_version(capsys):
    out = io.StringIO()
    assert main([], repo_root=REPO_ROOT, stream=out) == 0
    assert "usage: rlinf" in out.getvalue()

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"], repo_root=REPO_ROOT)
    assert exc_info.value.code == 0
    assert "rlinf " in capsys.readouterr().out


def test_list_verbose_json_and_multi_token_search():
    out_v = io.StringIO()
    assert (
        main(
            ["list", "--search", "libero openpi", "--verbose"],
            repo_root=REPO_ROOT,
            stream=out_v,
        )
        == 0
    )
    text_v = out_v.getvalue()
    assert "SCRIPT" in text_v and "CONFIG" in text_v
    assert "libero_spatial_ppo_openpi_pi05" in text_v

    out_j = io.StringIO()
    assert (
        main(
            ["list", "--runner", "sft", "--model", "openpi", "--json"],
            repo_root=REPO_ROOT,
            stream=out_j,
        )
        == 0
    )
    items = json.loads(out_j.getvalue())
    assert items and any(item["name"] == "libero_sft_openpi" for item in items)


def test_show_summary_raw_json_and_env_var_status(monkeypatch):
    monkeypatch.delenv("POLARIS_DATA_PATH", raising=False)
    out = io.StringIO()
    assert (
        main(
            ["show", "polaris_tapeintocontainer_ppo_openpi"],
            repo_root=REPO_ROOT,
            stream=out,
        )
        == 0
    )
    summary = out.getvalue()
    assert (
        "Recipe:    polaris_tapeintocontainer_ppo_openpi (embodied · train)" in summary
    )
    assert "POLARIS_DATA_PATH [UNSET]" in summary
    assert "Run:       rlinf train polaris_tapeintocontainer_ppo_openpi" in summary

    monkeypatch.setenv("POLARIS_DATA_PATH", "/data/polaris")
    out_set = io.StringIO()
    assert (
        main(
            ["show", "polaris_tapeintocontainer_ppo_openpi", "--json"],
            repo_root=REPO_ROOT,
            stream=out_set,
        )
        == 0
    )
    info = json.loads(out_set.getvalue())
    assert info["runner"] == "embodied"
    assert "POLARIS_DATA_PATH" in info["required_env_vars"]

    out_raw = io.StringIO()
    assert (
        main(
            ["show", "maniskill_ppo_mlp", "--raw"], repo_root=REPO_ROOT, stream=out_raw
        )
        == 0
    )
    assert "maniskill_pick_cube" in out_raw.getvalue()


def test_wrong_mode_and_typo_flag_and_double_dash_passthrough():
    err_mode = io.StringIO()
    rc = main(
        ["train", "libero_spatial_openpi_pi05_eval"],
        repo_root=REPO_ROOT,
        stream=io.StringIO(),
        err_stream=err_mode,
    )
    assert rc == 2
    assert "rlinf eval libero/libero_spatial_openpi_pi05_eval" in err_mode.getvalue()

    err_flag = io.StringIO()
    rc_flag = main(
        ["train", "maniskill_ppo_mlp", "--dr-run"],
        repo_root=REPO_ROOT,
        stream=io.StringIO(),
        err_stream=err_flag,
    )
    assert rc_flag == 2
    assert "Did you mean '--dry-run'?" in err_flag.getvalue()

    out_pass = io.StringIO()
    rc_pass = main(
        ["train", "maniskill_ppo_mlp", "--dry-run", "--", "--custom-raw-flag"],
        repo_root=REPO_ROOT,
        stream=out_pass,
        err_stream=io.StringIO(),
    )
    assert rc_pass == 0
    assert "--custom-raw-flag" in out_pass.getvalue()


def test_check_flag_validates_hydra_overrides_and_rejects_typos():
    out_ok = io.StringIO()
    err_ok = io.StringIO()
    rc_ok = main(
        ["train", "maniskill_ppo_mlp", "--check", "runner.max_epochs=2"],
        repo_root=REPO_ROOT,
        stream=out_ok,
        err_stream=err_ok,
    )
    assert rc_ok == 0, err_ok.getvalue()
    assert "Config OK: embodied (train) (maniskill_ppo_mlp)" in out_ok.getvalue()

    out_bad = io.StringIO()
    err_bad = io.StringIO()
    rc_bad = main(
        ["train", "maniskill_ppo_mlp", "--check", "runer.max_epochs=2"],
        repo_root=REPO_ROOT,
        stream=out_bad,
        err_stream=err_bad,
    )
    assert rc_bad != 0
    assert "runer" in err_bad.getvalue()


def test_preflight_blocks_missing_searchpath_env_and_warns_on_body_env(tmp_path):
    bad_sp = tmp_path / "missing_sp.yaml"
    bad_sp.write_text(
        "hydra:\n  searchpath:\n    - file://${oc.env:RLINF_TEST_MISSING_SP}/config\n"
        "runner:\n  type: embodied\n  task_type: embodied\n",
        encoding="utf-8",
    )
    err = io.StringIO()
    rc = main(
        ["train", str(bad_sp), "--check"],
        repo_root=REPO_ROOT,
        stream=io.StringIO(),
        err_stream=err,
    )
    assert rc == 2
    assert "RLINF_TEST_MISSING_SP" in err.getvalue()

    body_env = tmp_path / "missing_body.yaml"
    body_env.write_text(
        "runner:\n  type: embodied\n  task_type: embodied\n"
        "model_path: ${oc.env:RLINF_TEST_MISSING_BODY}\n",
        encoding="utf-8",
    )
    out_dry = io.StringIO()
    assert (
        main(
            ["train", str(body_env), "--dry-run"],
            repo_root=REPO_ROOT,
            stream=out_dry,
            err_stream=io.StringIO(),
        )
        == 0
    )
    assert "RLINF_TEST_MISSING_BODY" in out_dry.getvalue()


def test_cli_runs_from_outside_repo_and_does_not_import_torch_or_ray(tmp_path):
    env = dict(os.environ)
    env["RLINF_REPO_PATH"] = str(REPO_ROOT)
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "import io, sys\n"
        "from rlinf.cli import main\n"
        "out = io.StringIO()\n"
        "rc = main(['list'], stream=out)\n"
        "assert rc == 0 and 'maniskill_ppo_mlp' in out.getvalue()\n"
        "assert 'torch' not in sys.modules, 'torch imported eagerly by rlinf list'\n"
        "assert 'ray' not in sys.modules, 'ray imported eagerly by rlinf list'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_install_list_parses_real_install_sh():
    options = INSTALLER.load_options()
    assert set(options.targets) == {"embodied", "agentic", "docs"}
    assert "openvla" in options.models and "openpi" in options.models
    assert "maniskill_libero" in options.envs and "libero" in options.envs
    assert {"sglang", "vllm", "phyai"}.issubset(set(options.engines))
    assert {"nvidia", "amd", "ascend", "musa"}.issubset(set(options.platforms))

    out = io.StringIO()
    assert main(["install", "--list"], repo_root=REPO_ROOT, stream=out) == 0
    assert "maniskill_libero" in out.getvalue()
    assert "rlinf install embodied" in out.getvalue()

    out_json = io.StringIO()
    assert (
        main(["install", "--list", "--json"], repo_root=REPO_ROOT, stream=out_json) == 0
    )
    data = json.loads(out_json.getvalue())
    assert "openvla" in data["models"]
    assert "maniskill_libero" in data["envs"]


def test_install_dry_run_and_validation_hints():
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        [
            "install",
            "embodied",
            "--model",
            "openvla",
            "--env",
            "maniskill_libero",
            "--venv",
            ".venv-vla",
            "--use-mirror",
            "--no-flash-attn",
            "--dry-run",
        ],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    text = out.getvalue()
    assert (
        "requirements/install.sh embodied --model openvla --env maniskill_libero"
        in text
    )
    assert "--venv .venv-vla" in text
    assert "--use-mirror --no-flash-attn" in text

    out_agent = io.StringIO()
    assert (
        main(
            ["install", "agentic", "--engine", "sglang", "--dry-run"],
            repo_root=REPO_ROOT,
            stream=out_agent,
        )
        == 0
    )
    assert "requirements/install.sh agentic --engine sglang" in out_agent.getvalue()

    err_model = io.StringIO()
    assert (
        main(
            ["install", "embodied", "--model", "opnevla", "--dry-run"],
            repo_root=REPO_ROOT,
            stream=io.StringIO(),
            err_stream=err_model,
        )
        == 2
    )
    assert "Did you mean: openvla" in err_model.getvalue()

    err_env = io.StringIO()
    assert (
        main(
            ["install", "embodied", "--env", "maniskill", "--dry-run"],
            repo_root=REPO_ROOT,
            stream=io.StringIO(),
            err_stream=err_env,
        )
        == 2
    )
    assert "maniskill_libero" in err_env.getvalue()

    err_combo = io.StringIO()
    assert (
        main(
            ["install", "agentic", "--model", "openvla", "--dry-run"],
            repo_root=REPO_ROOT,
            stream=io.StringIO(),
            err_stream=err_combo,
        )
        == 2
    )
    assert "apply only to target 'embodied'" in err_combo.getvalue()


def test_install_works_without_omegaconf_or_torch(tmp_path):
    # Simulates a fresh machine running system python3 before any venv exists.
    system_py = Path("/usr/bin/python3")
    interpreter = str(system_py) if system_py.is_file() else sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            interpreter,
            "-m",
            "rlinf.cli",
            "install",
            "embodied",
            "--model",
            "openvla",
            "--env",
            "maniskill_libero",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        "requirements/install.sh embodied --model openvla --env maniskill_libero"
        in proc.stdout
    )


def test_execute_install_plan_prints_activation_and_propagates_exit_code(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.delenv(ShellHookManager.ACTIVATE_FILE_ENV, raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    ok_plan = InstallPlan(
        target="embodied",
        venv_dir=".venv-test",
        script_path=REPO_ROOT / "requirements/install.sh",
        repo_root=REPO_ROOT,
        command=[sys.executable, "-c", "pass"],
    )

    # Non-interactive shell must NOT mutate ~/.bashrc.
    monkeypatch.setattr(ShellHookManager, "is_interactive_tty", lambda: False)
    out_non_tty = io.StringIO()
    assert EnvironmentInstaller.execute(ok_plan, stream=out_non_tty) == 0
    assert "source .venv-test/bin/activate" in out_non_tty.getvalue()
    assert "rlinf doctor" in out_non_tty.getvalue()
    assert not (tmp_path / ".bashrc").exists()

    # Interactive shell installs hook ONLY after install.sh exits 0.
    monkeypatch.setattr(ShellHookManager, "is_interactive_tty", lambda: True)
    fail_home = tmp_path / "fail-home"
    fail_home.mkdir()
    monkeypatch.setenv("HOME", str(fail_home))
    fail_plan = InstallPlan(
        target="embodied",
        venv_dir=".venv-test",
        script_path=REPO_ROOT / "requirements/install.sh",
        repo_root=REPO_ROOT,
        command=[sys.executable, "-c", "import sys; sys.exit(3)"],
    )
    out_fail = io.StringIO()
    assert EnvironmentInstaller.execute(fail_plan, stream=out_fail) == 3
    assert "Install failed (exit 3)" in out_fail.getvalue()
    assert not (fail_home / ".bashrc").exists()

    monkeypatch.setenv("HOME", str(tmp_path))
    out = io.StringIO()
    assert EnvironmentInstaller.execute(ok_plan, stream=out) == 0
    assert ShellHookManager.HOOK_START in (tmp_path / ".bashrc").read_text(
        encoding="utf-8"
    )

    # When invoked through an active shell hook, writes target venv to RLINF_ACTIVATE_FILE.
    act_file = tmp_path / "activate.target"
    monkeypatch.setenv(ShellHookManager.ACTIVATE_FILE_ENV, str(act_file))
    out_hook = io.StringIO()
    assert EnvironmentInstaller.execute(ok_plan, stream=out_hook) == 0
    assert "Activating '.venv-test' in the current shell" in out_hook.getvalue()
    assert act_file.read_text(encoding="utf-8").strip() == str(
        (REPO_ROOT / ".venv-test").resolve()
    )


def test_all_ci_workflow_install_commands_resolve_cleanly():
    workflows_dir = REPO_ROOT / ".github/workflows"
    install_re = re.compile(r"(?:^|\n)\s*rlinf\s+install([^\n]*)")
    bypass_re = re.compile(
        r"\b(?:python3?\s+-m\s+rlinf\.cli|requirements/install\.sh)\b"
    )
    checked = 0
    for wf_path in sorted(workflows_dir.glob("*-tests.yml")):
        if wf_path.name == "ci-tests.yml":
            continue
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        for job_name, job_spec in (data.get("jobs") or {}).items():
            for step in job_spec.get("steps") or []:
                run_block = (step.get("run") or "").replace("\\\n", " ")
                assert not bypass_re.search(run_block), (
                    f"{wf_path.name}:{job_name} bypasses rlinf-cli: {run_block}"
                )
                for match in install_re.finditer(run_block):
                    argv = ["install", *shlex.split(match.group(1)), "--dry-run"]
                    out = io.StringIO()
                    err = io.StringIO()
                    rc = main(argv, repo_root=REPO_ROOT, stream=out, err_stream=err)
                    assert rc == 0, (
                        f"{wf_path.name}:{job_name} failed for {argv}: {err.getvalue()}"
                    )
                    assert "requirements/install.sh" in out.getvalue()
                    checked += 1

    assert checked >= 89


ROCM_TORCH = "2.12.0+rocm7.15.0a20260720"


def _add_dist(site: Path, name: str, version: str, package: str | None = None):
    dist_info = site / f"{name}-{version}.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8"
    )
    if package:
        (site / package).mkdir()
        (site / package / "__init__.py").write_text("", encoding="utf-8")


def _amd_megatron_image(
    root: Path, torch=ROCM_TORCH, engine=None, later_torch=None, split_te=False
):
    """A venv laid out like rocm/primus' /opt/venv, with metadata-only packages.

    ``later_torch`` installs a second torch in a directory
    that a .pth file appends after the venv's own site-packages.
    """
    venv.create(root, with_pip=False, symlinks=True)
    site = Path(
        subprocess.run(
            [
                str(root / "bin" / "python"),
                "-c",
                "import sysconfig; print(sysconfig.get_paths()['purelib'])",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    _add_dist(site, "torch", torch, package="torch")
    if later_torch:
        later = root / "later-site"
        _add_dist(later, "torch", later_torch, package="torch")
        (site / "later.pth").write_text(f"{later}\n", encoding="utf-8")
    te_site = root / "later-site" if split_te else site
    _add_dist(
        te_site, "transformer_engine_rocm_torch", "2.15.0.dev0", "transformer_engine"
    )
    if engine:
        _add_dist(site, *engine, package=engine[0])
    return site


def _amd_agentic_env(image: Path) -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")
    }
    env["PATH"] = f"{image / 'bin'}{os.pathsep}{env['PATH']}"
    return env


@pytest.mark.parametrize(
    "image_kwargs, args",
    [
        ({}, []),
        ({}, ["--sglang", "0.5.22"]),
        ({}, ["--engine", "vllm", "--vllm", "0.23.0"]),
        (
            {"engine": ("sglang", "0.5.22")},
            ["--sglang", "0.5.22", "--torch", "2.12.0", "--rocm", "7.15"],
        ),
        ({"torch": ROCM_TORCH, "later_torch": "2.12.0+cpu"}, []),
    ],
)
def test_install_amd_agentic_reuses_image_on_mcore018(tmp_path, image_kwargs, args):
    image = tmp_path / "image"
    site = _amd_megatron_image(image, **image_kwargs)
    target = tmp_path / "venv"
    venv.create(target, with_pip=False, symlinks=True)
    script = (
        'source "$1"; shift; parse_args "$@"; validate_engine; '
        "apply_agentic_torch_default; configure_platform; "
        'engine_uses_mcore018_stack && echo "MCORE018=1"; '
        'echo "SITE=$PLATFORM_IMAGE_SITE TORCH=$TORCH_VERSION"; '
        'source "$VENV_DIR/bin/activate"; "$PLATFORM_VENV_HOOK"'
    )
    proc = subprocess.run(
        ["bash", "-c", script, "_", str(REPO_ROOT / "requirements/install.sh")]
        + ["agentic", "--platform", "amd", "--venv", str(tmp_path / "venv"), *args],
        cwd=tmp_path,
        env=_amd_agentic_env(image),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "MCORE018=1" in proc.stdout
    assert f"SITE={os.path.realpath(site)} TORCH=2.12.0" in proc.stdout
    imports = ["torch", "transformer_engine"]
    if image_kwargs.get("engine"):
        imports.append(image_kwargs["engine"][0])
    subprocess.run(
        [str(target / "bin/python"), "-I", "-c", "import " + ", ".join(imports)],
        check=True,
    )
    assert list(target.glob("lib/python*/site-packages/torch-*.dist-info/METADATA"))


@pytest.mark.parametrize(
    "image_kwargs, args, error",
    [
        ({}, ["--sglang", "0.5.4"], "not a supported agentic engine version"),
        ({}, ["--sglang", "99.99.99"], "not a supported agentic engine version"),
        (
            {},
            ["--engine", "vllm", "--vllm", "0.8.5"],
            "not a supported agentic engine version",
        ),
        (
            {"engine": ("sglang", "0.5.12.post1")},
            ["--sglang", "0.5.22"],
            "the image has sglang 0.5.12.post1, not the requested 0.5.22",
        ),
        ({}, ["--torch", "2.8.0"], "--torch 2.8.0 conflicts"),
        ({}, ["--rocm", "6.3"], "--rocm 6.3 does not match"),
        ({}, ["--rocm", "bad"], "--rocm bad does not match"),
        ({"torch": "2.12.0+cpu", "later_torch": ROCM_TORCH}, [], "lacks them"),
        ({"later_torch": ROCM_TORCH, "split_te": True}, [], "lacks them"),
        ({"engine": ("sglang", "0.5.23")}, [], "not a supported"),
        (
            {"engine": ("sglang", "0.5.22+rocm7")},
            ["--sglang", "0.5.22"],
            "not the requested",
        ),
        ({"engine": ("vllm", "0.10.0")}, ["--engine", "vllm"], "not a supported"),
        ({}, ["--venv", "IMAGE"], "contains the image interpreter"),
    ],
)
def test_install_amd_agentic_refuses_before_creating_venv(
    tmp_path, image_kwargs, args, error
):
    image = tmp_path / "image"
    _amd_megatron_image(image, **image_kwargs)
    venv_dir = tmp_path / "venv"
    args = [str(image) if a == "IMAGE" else a for a in args]
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "requirements/install.sh")]
        + ["agentic", "--platform", "amd", "--venv", str(venv_dir), *args],
        cwd=tmp_path,
        env=_amd_agentic_env(image),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert error in proc.stderr
    assert not venv_dir.exists()
    assert (image / "bin" / "python").exists()


def test_resolve_new_main_recipes_and_eval_aliases():
    for mode, target, expected_runner, expected_script in (
        (
            RecipeMode.TRAIN,
            "supermimic_lafan1_gencoord",
            "embodied",
            "train_embodied_agent.py",
        ),
        (
            RecipeMode.EVAL,
            "supermimic/supermimic_lafan1_eval",
            "embodied",
            "eval_embodied_agent.py",
        ),
        (
            RecipeMode.TRAIN,
            "dexjoco_ppo_cnn",
            "embodied",
            "train_embodied_agent.py",
        ),
        (
            RecipeMode.TRAIN,
            "searchr1/train_qwen2.5_async_session_server",
            "agent/searchr1",
            "train.py",
        ),
        (
            RecipeMode.EVAL,
            "mani-ood/maniskill_ood_openvlaoft_eval",
            "embodied",
            "eval_embodied_agent.py",
        ),
    ):
        spec = CATALOG.resolve(target, mode)
        assert spec.runner == expected_runner
        assert spec.entry_script.name == expected_script


def test_venv_flag_and_auto_venv_resolution(tmp_path):
    custom_venv = tmp_path / "custom-venv"
    fake_py = custom_venv / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)

    py_path, resolved = VenvResolver.resolve_python(REPO_ROOT, venv=custom_venv)
    assert Path(py_path).resolve() == fake_py.resolve()
    assert resolved == custom_venv.resolve()

    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["train", "maniskill_ppo_mlp", "--venv", str(custom_venv), "--dry-run"],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    assert str(fake_py) in out.getvalue()

    err_missing = io.StringIO()
    rc_missing = main(
        [
            "train",
            "maniskill_ppo_mlp",
            "--venv",
            str(tmp_path / "missing"),
            "--dry-run",
        ],
        repo_root=REPO_ROOT,
        stream=io.StringIO(),
        err_stream=err_missing,
    )
    assert rc_missing == 2
    assert "Virtual environment not found" in err_missing.getvalue()

    # Custom exports appended to <venv>/bin/activate (e.g. NCCL / Megatron / IsaacLab)
    # are loaded automatically when launching without manual `source`.
    activate_file = custom_venv / "bin" / "activate"
    activate_file.write_text(
        'export RLINF_TEST_ACTIVATE_EXPORT="from_activate_script"\n'
        'export PYTHONPATH="/opt/fake-megatron:${PYTHONPATH:-}"\n',
        encoding="utf-8",
    )
    spec = CATALOG.resolve("maniskill_ppo_mlp", RecipeMode.TRAIN)
    plan_with_act = PLANNER.build_plan(
        spec, venv=custom_venv, base_env={"PATH": os.environ.get("PATH", "")}
    )
    assert plan_with_act.env["RLINF_TEST_ACTIVATE_EXPORT"] == "from_activate_script"
    assert "/opt/fake-megatron" in plan_with_act.env["PYTHONPATH"]
    assert plan_with_act.env["VIRTUAL_ENV"] == str(custom_venv.resolve())

    # Active external VIRTUAL_ENV overrides sys.executable when the repo has no .venv.
    fake_repo_no_venv = tmp_path / "repo_no_venv"
    fake_repo_no_venv.mkdir()
    py_active, active_dir = VenvResolver.resolve_python(
        fake_repo_no_venv, base_env={"VIRTUAL_ENV": str(custom_venv)}
    )
    assert Path(py_active).resolve() == fake_py.resolve()
    assert active_dir == custom_venv.resolve()

    # Auto-detect <repo_root>/.venv when current interpreter is a bare venv lacking runtime deps.
    fake_repo = tmp_path / "repo"
    default_py = fake_repo / ".venv" / "bin" / "python"
    default_py.parent.mkdir(parents=True)
    default_py.write_text("#!/bin/sh\n", encoding="utf-8")
    default_py.chmod(0o755)
    bare_venv = tmp_path / "bare-venv"
    venv.create(bare_venv, with_pip=False, symlinks=True, system_site_packages=False)
    bare_py = bare_venv / "bin" / "python"
    code = (
        "from pathlib import Path\n"
        "from rlinf.cli.launcher import VenvResolver\n"
        f"py, venv_dir = VenvResolver.resolve_python(Path({str(fake_repo)!r}), base_env={{}})\n"
        f"assert Path(py).resolve() == Path({str(default_py)!r}).resolve(), py\n"
        f"assert venv_dir == Path({str(fake_repo / '.venv')!r}).resolve()\n"
    )
    proc = subprocess.run(
        [str(bare_py), "-c", code],
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_doctor_delegates_to_explicit_venv(tmp_path):
    alt_venv = tmp_path / "alt-venv"
    alt_py = alt_venv / "bin" / "python"
    alt_py.parent.mkdir(parents=True)
    alt_py.symlink_to(Path(sys.executable))

    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["doctor", "--venv", str(alt_venv), "--json"],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc in (0, 1), err.getvalue()
    assert err.getvalue() == ""
    checks = json.loads(out.getvalue())
    py_detail = next(c["detail"] for c in checks if c["name"] == "Python")
    assert str(alt_venv) in py_detail


def test_lightweight_global_cli_package_end_to_end(tmp_path):
    cli_pkg_dir = REPO_ROOT / "cli"
    assert (cli_pkg_dir / "pyproject.toml").is_file()

    # Build/install cli/ into an isolated zero-dependency venv and test the `rlinf` binary.
    tool_venv = tmp_path / "tool-venv"
    venv.create(tool_venv, with_pip=False, symlinks=True)
    tool_py = tool_venv / "bin" / "python"
    uv_bin = shutil.which("uv")
    if uv_bin is not None:
        install_cmd = [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(tool_py),
            "--no-deps",
            "--no-build-isolation",
            str(cli_pkg_dir),
        ]
        # Give setuptools visibility for --no-build-isolation without touching network.
        env_install = dict(os.environ)
        site_paths = [p for p in sys.path if "site-packages" in p]
        if site_paths:
            env_install["PYTHONPATH"] = os.pathsep.join(site_paths)
        proc_install = subprocess.run(
            install_cmd,
            env=env_install,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_install.returncode == 0, (
            f"uv pip install ./cli failed:\n{proc_install.stderr}"
        )
    else:
        pytest.skip("uv not available to build cli/ package")

    rlinf_bin = tool_venv / "bin" / "rlinf"
    assert rlinf_bin.is_file()

    clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)}
    ver = subprocess.run(
        [str(rlinf_bin), "--version"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver.returncode == 0, ver.stderr
    assert ver.stdout.strip().startswith("rlinf ")

    # Outside a checkout, --help exits 0 with standalone guidance.
    help_outside = subprocess.run(
        [str(rlinf_bin), "--help"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_outside.returncode == 0, help_outside.stderr
    assert "shell-init" in help_outside.stdout and "use" in help_outside.stdout

    # Outside a checkout, global rlinf reports a clear actionable error for repo commands.
    outside = subprocess.run(
        [str(rlinf_bin), "list"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert outside.returncode == 2
    assert "RLinf repository checkout" in outside.stderr

    # Isolated PyYAML-less rlinf-cli delegates show and --placement into the resolved venv Python.
    py_venv_root = Path(os.path.abspath(sys.executable)).parent.parent
    if (py_venv_root / "bin" / "python").is_file():
        show_proc = subprocess.run(
            [str(rlinf_bin), "show", "maniskill_ppo_mlp", "--venv", str(py_venv_root)],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert show_proc.returncode == 0, show_proc.stderr
        assert "Placement:" in show_proc.stdout
        assert "Task type:" in show_proc.stdout

        place_proc = subprocess.run(
            [
                str(rlinf_bin),
                "train",
                "maniskill_ppo_mlp",
                "--venv",
                str(py_venv_root),
                "--placement",
                "env=0@franka",
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert place_proc.returncode == 0, place_proc.stderr
        assert "rollout\\,actor" in place_proc.stdout
        assert "franka" in place_proc.stdout

    # Inside the checkout, global rlinf delegates to rlinf/cli with zero third-party deps.
    dry = subprocess.run(
        [
            str(rlinf_bin),
            "install",
            "embodied",
            "--model",
            "openvla",
            "--env",
            "maniskill_libero",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert (
        "requirements/install.sh embodied --model openvla --env maniskill_libero"
        in dry.stdout
    )

    lst = subprocess.run(
        [str(rlinf_bin), "list", "--runner", "embodied"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert lst.returncode == 0, lst.stderr
    assert "maniskill_ppo_mlp" in lst.stdout

    # shell-init works even outside any RLinf checkout (installs by default, --print emits snippet).
    hook_out = subprocess.run(
        [str(rlinf_bin), "shell-init", "--print", "bash"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert hook_out.returncode == 0, hook_out.stderr
    assert ShellHookManager.HOOK_START in hook_out.stdout

    # Real bash end-to-end test: eval shell hook + `rlinf use` switches VIRTUAL_ENV!
    target_venv = tmp_path / "target-venv"
    venv.create(target_venv, with_pip=False, symlinks=True)
    bash_script = (
        f'export PATH="{tool_venv / "bin"}:$PATH"\n'
        'eval "$(rlinf shell-init --print bash)"\n'
        f'rlinf use "{target_venv}"\n'
        'printf "VIRTUAL_ENV=%s\\n" "${VIRTUAL_ENV:-}"\n'
    )
    bash_proc = subprocess.run(
        ["bash", "-c", bash_script],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bash_proc.returncode == 0, bash_proc.stderr
    assert f"VIRTUAL_ENV={target_venv.resolve()}" in bash_proc.stdout


def test_shell_module_stays_synced_between_cli_and_rlinf():
    rlinf_shell = (REPO_ROOT / "rlinf/cli/shell.py").read_text(encoding="utf-8")
    cli_shell = (REPO_ROOT / "cli/rlinf_cli/shell.py").read_text(encoding="utf-8")
    assert rlinf_shell == cli_shell


def test_shell_init_install_update_and_uninstall_all_shells(tmp_path):
    for sh in ShellHookManager.SUPPORTED_SHELLS:
        snippet = ShellHookManager.render_hook(sh)
        assert (
            ShellHookManager.HOOK_START in snippet
            and ShellHookManager.HOOK_END in snippet
        )

        res1 = ShellHookManager.install_hook(sh, home=tmp_path, env={})
        assert res1.status == "installed"
        assert res1.rc_path is not None and res1.rc_path.is_file()
        content = res1.rc_path.read_text(encoding="utf-8")
        assert (
            ShellHookManager.HOOK_START in content
            and ShellHookManager.HOOK_END in content
        )

        # Second install is idempotent.
        res2 = ShellHookManager.install_hook(sh, home=tmp_path, env={})
        assert res2.status == "already_installed"

        # Uninstall cleans up the block.
        res3 = ShellHookManager.uninstall_hook(sh, home=tmp_path, env={})
        assert res3.status == "removed"
        assert ShellHookManager.HOOK_START not in res1.rc_path.read_text(
            encoding="utf-8"
        )

    # handle_shell_init installs by default and prints reload guidance when hook is not active yet.
    out = io.StringIO()
    err = io.StringIO()
    rc = ShellHookManager.handle_shell_init(
        shell="zsh",
        stream=out,
        err_stream=err,
        home=tmp_path,
        env={"SHELL": "/bin/zsh"},
    )
    assert rc == 0, err.getvalue()
    assert "Installed zsh shell hook" in out.getvalue()
    assert "source " in out.getvalue()


def test_use_without_hook_prints_manual_source_and_lists_venvs(tmp_path):
    fake_repo = tmp_path / "repo"
    venv_a = fake_repo / ".venv"
    venv_b = fake_repo / ".venv-openpi"
    for v in (venv_a, venv_b):
        py = v / "bin" / "python"
        py.parent.mkdir(parents=True)
        py.write_text("#!/bin/sh\n", encoding="utf-8")
        py.chmod(0o755)

    out_list = io.StringIO()
    rc_list = ShellHookManager.handle_use(
        list_venvs=True,
        repo_root=fake_repo,
        stream=out_list,
        err_stream=io.StringIO(),
        env={"VIRTUAL_ENV": str(venv_b)},
    )
    assert rc_list == 0
    assert f"* {venv_b.resolve()}" in out_list.getvalue()
    assert f"  {venv_a.resolve()}" in out_list.getvalue()

    # Without shell hook, auto-installs hook into shell rc (outside CI) and still
    # prints manual source + reload guidance for the current shell.
    out_manual = io.StringIO()
    rc_manual = ShellHookManager.handle_use(
        ".venv-openpi",
        repo_root=fake_repo,
        stream=out_manual,
        err_stream=io.StringIO(),
        home=tmp_path,
        env={"SHELL": "/usr/bin/fish"},
    )
    assert rc_manual == 0
    assert "Installed fish shell hook" in out_manual.getvalue()
    assert "Shell hook is not active" in out_manual.getvalue()
    assert f"source {venv_b.resolve()}/bin/activate.fish" in out_manual.getvalue()
    assert ShellHookManager.HOOK_START in (
        tmp_path / ".config/fish/config.fish"
    ).read_text(encoding="utf-8")

    # In CI, skips rc file writes and shows explicit shell-init guidance.
    out_ci = io.StringIO()
    rc_ci = ShellHookManager.handle_use(
        ".venv-openpi",
        repo_root=fake_repo,
        stream=out_ci,
        err_stream=io.StringIO(),
        home=tmp_path / "ci-home",
        env={"SHELL": "/bin/bash", "CI": "true"},
    )
    assert rc_ci == 0
    assert "rlinf shell-init" in out_ci.getvalue()
    assert not (tmp_path / "ci-home" / ".bashrc").exists()

    # With active shell hook, writes target venv to RLINF_ACTIVATE_FILE.
    act_file = tmp_path / "act.txt"
    out_active = io.StringIO()
    rc_active = ShellHookManager.handle_use(
        ".venv-openpi",
        repo_root=fake_repo,
        stream=out_active,
        err_stream=io.StringIO(),
        env={ShellHookManager.ACTIVATE_FILE_ENV: str(act_file)},
    )
    assert rc_active == 0
    assert act_file.read_text(encoding="utf-8").strip() == str(venv_b.resolve())

    # Missing venv returns exit 2.
    err_missing = io.StringIO()
    rc_missing = ShellHookManager.handle_use(
        ".venv-does-not-exist",
        repo_root=fake_repo,
        stream=io.StringIO(),
        err_stream=err_missing,
        env={},
    )
    assert rc_missing == 2
    assert "not found" in err_missing.getvalue()


def test_placement_flag_collocated_per_component_and_partial_compose(monkeypatch):
    import hydra
    from omegaconf import OmegaConf

    # 1. Collocated shorthand on direct YAML and inherited-defaults YAML.
    for target, placement_arg, expected in (
        ("maniskill_ppo_mlp", "2", {"env,rollout,actor": "2"}),
        (
            "libero_spatial_ppo_openpi_pi05",
            "0-3",
            {"actor,env,rollout": "0-3"},
        ),
        (
            "libero_spatial_ppo_openpi_pi05",
            "0,2",
            {"actor,env,rollout": "0,2"},
        ),
    ):
        spec = CATALOG.resolve(target, RecipeMode.TRAIN)
        plan = PLANNER.build_plan(
            spec,
            placements=[placement_arg],
            base_env={},
            python_executable="/usr/bin/python3",
        )
        hydra_overrides = [
            tok for tok in plan.command if "cluster.component_placement" in tok
        ]
        monkeypatch.setenv("REPO_PATH", str(REPO_ROOT))
        monkeypatch.setenv("EMBODIED_PATH", str(REPO_ROOT / "examples/embodiment"))
        with hydra.initialize_config_dir(
            config_dir=str(spec.config_dir), version_base="1.1"
        ):
            cfg = hydra.compose(config_name=spec.name, overrides=hydra_overrides)
        assert (
            OmegaConf.to_container(cfg.cluster.component_placement, resolve=True)
            == expected
        )

    # 2. Disaggregated / per-component override via repeatable --placement.
    spec = CATALOG.resolve("libero_spatial_ppo_openpi_pi05", RecipeMode.TRAIN)
    assert CATALOG.extract_component_placement(spec) == {"actor,env,rollout": "all"}
    plan = PLANNER.build_plan(
        spec,
        placements=["actor=0-1", "env,rollout=2-3:0-7"],
        base_env={},
        python_executable="/usr/bin/python3",
    )
    hydra_overrides = [
        tok for tok in plan.command if "cluster.component_placement" in tok
    ]
    with hydra.initialize_config_dir(
        config_dir=str(spec.config_dir), version_base="1.1"
    ):
        cfg = hydra.compose(config_name=spec.name, overrides=hydra_overrides)
    assert OmegaConf.to_container(cfg.cluster.component_placement, resolve=True) == {
        "actor": "0-1",
        "env,rollout": "2-3:0-7",
    }

    # 3. Partial override preserves untouched components (including robot node_group dicts).
    real_spec = CATALOG.resolve("realworld_dummy_franka_sac_cnn", RecipeMode.TRAIN)
    real_plan = PLANNER.build_plan(
        real_spec,
        placements=["actor=1"],
        base_env={},
        python_executable="/usr/bin/python3",
    )
    real_overrides = [
        tok for tok in real_plan.command if "cluster.component_placement" in tok
    ]
    with hydra.initialize_config_dir(
        config_dir=str(real_spec.config_dir), version_base="1.1"
    ):
        real_cfg = hydra.compose(config_name=real_spec.name, overrides=real_overrides)
    got_real = OmegaConf.to_container(
        real_cfg.cluster.component_placement, resolve=True
    )
    assert got_real["actor"] == "1"
    assert got_real["env"] == {"node_group": "franka", "placement": "0"}
    assert got_real["rollout"] == "0-0"

    # 4. Heterogeneous and real-world @<node_group> syntax (collocated, multi-group, @node).
    het_plan = PLANNER.build_plan(
        spec,
        placements=[
            "actor=0-15@a800,4090",
            "rollout=0@4090",
            "env=0@franka",
        ],
        base_env={},
        python_executable="/usr/bin/python3",
    )
    het_overrides = [
        tok for tok in het_plan.command if "cluster.component_placement" in tok
    ]
    with hydra.initialize_config_dir(
        config_dir=str(spec.config_dir), version_base="1.1"
    ):
        het_cfg = hydra.compose(config_name=spec.name, overrides=het_overrides)
    assert OmegaConf.to_container(
        het_cfg.cluster.component_placement, resolve=True
    ) == {
        "actor": {"node_group": "a800,4090", "placement": "0-15"},
        "rollout": {"node_group": "4090", "placement": "0"},
        "env": {"node_group": "franka", "placement": "0"},
    }

    col_ng_plan = PLANNER.build_plan(
        spec,
        placements=["0-3@a800"],
        base_env={},
        python_executable="/usr/bin/python3",
    )
    col_ng_overrides = [
        tok for tok in col_ng_plan.command if "cluster.component_placement" in tok
    ]
    with hydra.initialize_config_dir(
        config_dir=str(spec.config_dir), version_base="1.1"
    ):
        col_ng_cfg = hydra.compose(config_name=spec.name, overrides=col_ng_overrides)
    assert OmegaConf.to_container(
        col_ng_cfg.cluster.component_placement, resolve=True
    ) == {"actor,env,rollout": {"node_group": "a800", "placement": "0-3"}}

    # 5. rlinf show surfaces inherited component_placement.
    out_show = io.StringIO()
    assert (
        main(
            ["show", "libero_spatial_ppo_openpi_pi05"],
            repo_root=REPO_ROOT,
            stream=out_show,
        )
        == 0
    )
    assert "Placement:" in out_show.getvalue()
    assert "actor,env,rollout" in out_show.getvalue()


def test_placement_flag_validation_errors():
    for bad_argv, expected_msg in (
        (
            [
                "train",
                "maniskill_ppo_mlp",
                "--placement",
                "0",
                "--placement",
                "1",
                "--dry-run",
            ],
            "single collocated",
        ),
        (
            [
                "train",
                "maniskill_ppo_mlp",
                "--placement",
                "0",
                "--placement",
                "actor=1",
                "--dry-run",
            ],
            "Cannot mix",
        ),
        (
            [
                "train",
                "maniskill_ppo_mlp",
                "--placement",
                "actor=0",
                "--placement",
                "actor,env=1",
                "--dry-run",
            ],
            "Duplicate component",
        ),
        (
            ["train", "maniskill_ppo_mlp", "--placement", "actor=", "--dry-run"],
            "Invalid '--placement'",
        ),
        (
            [
                "train",
                "maniskill_ppo_mlp",
                "--placement",
                "0@",
                "--dry-run",
            ],
            "Invalid '--placement'",
        ),
        (
            [
                "train",
                "maniskill_ppo_mlp",
                "--placement",
                "actor=@4090",
                "--dry-run",
            ],
            "Invalid '--placement'",
        ),
        (
            [
                "train",
                "maniskill_ppo_mlp",
                "--placement",
                "actor=0@a@b",
                "--dry-run",
            ],
            "multiple '@'",
        ),
        (
            [
                "train",
                "maniskill_ppo_mlp",
                "--placement",
                "0",
                "cluster.component_placement.actor=0",
                "--dry-run",
            ],
            "Cannot combine '--placement'",
        ),
    ):
        err = io.StringIO()
        rc = main(bad_argv, repo_root=REPO_ROOT, stream=io.StringIO(), err_stream=err)
        assert rc == 2, f"Expected exit 2 for {bad_argv}, got {rc}"
        assert expected_msg in err.getvalue(), f"Unexpected stderr: {err.getvalue()}"


def test_realworld_collect_eval_and_external_async_routing():
    # real-world collect/eval configs without 'realworld' in stem route accurately.
    arx5_collect = CATALOG.resolve("collect_data_dual_arx5", RecipeMode.COLLECT)
    assert (
        arx5_collect.entry_script
        == REPO_ROOT / "examples/embodiment/collect_real_data.py"
    )
    assert arx5_collect.env_profile == "embodied_real"

    dosw1_collect = CATALOG.resolve("dosw1_collect_data", RecipeMode.COLLECT)
    assert (
        dosw1_collect.entry_script
        == REPO_ROOT / "examples/embodiment/collect_real_data.py"
    )
    assert dosw1_collect.env_profile == "embodied_real"

    dosw1_train = CATALOG.resolve("dosw1_pick_sac_flow", RecipeMode.TRAIN)
    assert dosw1_train.env_profile == "embodied_real"

    so101_eval = CATALOG.resolve("realworld_so101_eval_openpi", RecipeMode.EVAL)
    assert so101_eval.mode == RecipeMode.EVAL
    assert so101_eval.entry_script == REPO_ROOT / "evaluations/eval_embodied_agent.py"
    assert so101_eval.env_profile == "embodied_real"

    # external embodied YAML with 'async' in filename stays on train_embodied_agent.py
    # unless --async is passed explicitly.
    musa_yaml = (
        REPO_ROOT / "tests/e2e_tests/embodied/maniskill_async_ppo_openpi_pi05_musa.yaml"
    )
    sync_spec = CATALOG.resolve(str(musa_yaml), RecipeMode.TRAIN)
    assert (
        sync_spec.entry_script
        == REPO_ROOT / "examples/embodiment/train_embodied_agent.py"
    )

    async_spec = CATALOG.resolve(str(musa_yaml), RecipeMode.TRAIN, use_async=True)
    assert async_spec.entry_script == REPO_ROOT / "examples/embodiment/train_async.py"


def test_placement_fails_loudly_without_pyyaml_and_omits_delete_when_absent(
    tmp_path, monkeypatch
):
    # _build_placement_overrides fails loudly when PyYAML is unavailable.
    spec = CATALOG.resolve("maniskill_ppo_mlp", RecipeMode.TRAIN)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: (
            None if name == "yaml" else orig_find_spec(name, *a, **kw)
        ),
    )
    with pytest.raises(ValueError, match="PyYAML is required"):
        PLANNER.build_plan(
            spec,
            placements=["0"],
            base_env={},
            python_executable=sys.executable,
        )
    monkeypatch.setattr(importlib.util, "find_spec", orig_find_spec)

    # YAML without cluster.component_placement does not emit ~cluster.component_placement.
    no_place_yaml = tmp_path / "minimal_no_placement.yaml"
    no_place_yaml.write_text(
        "cluster:\n  num_nodes: 1\nrunner:\n  type: embodied\n  task_type: embodied\n",
        encoding="utf-8",
    )
    ext_spec = CATALOG.resolve(str(no_place_yaml), RecipeMode.TRAIN)
    plan = PLANNER.build_plan(
        ext_spec,
        placements=["actor,env,rollout=0"],
        base_env={},
        python_executable=sys.executable,
    )
    assert "~cluster.component_placement" not in plan.command
    assert any(tok.startswith("+cluster.component_placement=") for tok in plan.command)


def test_agent_reason_env_appends_opt_megatron_after_caller_pythonpath(monkeypatch):
    # Caller PYTHONPATH and custom Megatron-LM path are never shadowed by /opt/Megatron-LM.
    orig_is_dir = Path.is_dir
    monkeypatch.setattr(
        Path,
        "is_dir",
        lambda self: True if self == Path("/opt/Megatron-LM") else orig_is_dir(self),
    )
    spec = CATALOG.resolve("searchr1/train_qwen2.5", RecipeMode.TRAIN)

    plan_custom = PLANNER.build_plan(
        spec,
        base_env={"PYTHONPATH": "/workspace/dataset/Megatron-LM-011"},
        python_executable=sys.executable,
    )
    pp_custom = plan_custom.env["PYTHONPATH"].split(os.pathsep)
    assert "/workspace/dataset/Megatron-LM-011" in pp_custom
    assert "/opt/Megatron-LM" not in pp_custom

    plan_default = PLANNER.build_plan(
        spec,
        base_env={"PYTHONPATH": "/custom/site"},
        python_executable=sys.executable,
    )
    pp_default = plan_default.env["PYTHONPATH"].split(os.pathsep)
    assert pp_default.index("/custom/site") < pp_default.index("/opt/Megatron-LM")


def test_execute_launch_plan_sigint_drains_large_pipe_and_handles_non_utf8(tmp_path):
    # child printing >128 KB after SIGINT must not deadlock, and non-UTF-8 output must not crash.
    ready_file = tmp_path / "ready"
    child_script = tmp_path / "noisy_sigint.py"
    child_script.write_text(
        "import pathlib, signal, sys, time\n"
        f"ready = pathlib.Path({str(ready_file)!r})\n"
        "def on_int(signum, frame):\n"
        "    sys.stdout.buffer.write(b'shutdown-log-' * 16000 + b'\\xff\\xfe\\n')\n"
        "    sys.stdout.buffer.flush()\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, on_int)\n"
        "ready.write_text('ok')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    runner_script = tmp_path / "driver.py"
    runner_script.write_text(
        "import io, pathlib, sys\n"
        "from rlinf.cli.catalog import RecipeMode, RecipeSpec\n"
        "from rlinf.cli.launcher import LaunchPlan, LaunchPlanner\n"
        f"spec = RecipeSpec('t', 'embodied', RecipeMode.TRAIN, pathlib.Path({str(child_script)!r}), pathlib.Path({str(tmp_path)!r}), pathlib.Path({str(child_script)!r}))\n"
        f"plan = LaunchPlan(spec, [sys.executable, {str(child_script)!r}], dict(), pathlib.Path({str(tmp_path / 'logs')!r}), pathlib.Path({str(tmp_path / 'logs/run.log')!r}))\n"
        "rc = LaunchPlanner.execute(plan, stream=io.StringIO(), err_stream=io.StringIO())\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.Popen(
        [sys.executable, str(runner_script)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10
    while not ready_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ready_file.exists(), "child did not reach ready state"
    proc.send_signal(signal.SIGINT)
    rc = proc.wait(timeout=10)
    assert rc == 0, proc.stderr.read() if proc.stderr else ""
    log_text = (tmp_path / "logs/run.log").read_text(encoding="utf-8")
    assert "shutdown-log-" in log_text


def test_shell_hooks_bash_fish_pwsh_safety_and_cleanup(tmp_path):
    # POSIX hook gates activation to use/install, clears $@, and cleans up under set -e.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_rlinf = fake_bin / "rlinf"
    fake_rlinf.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "check-env" ]; then\n'
        '  printf "ACT=%s\\n" "${RLINF_ACTIVATE_FILE:-UNSET}"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "use" ] && [ "$2" = "fail" ]; then\n'
        "  exit 2\n"
        "fi\n"
        'if [ "$1" = "use" ] && [ -n "${RLINF_ACTIVATE_FILE:-}" ]; then\n'
        '  printf "%s\\n" "$2" > "$RLINF_ACTIVATE_FILE"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_rlinf.chmod(0o755)

    fake_venv = tmp_path / "myvenv"
    (fake_venv / "bin").mkdir(parents=True)
    (fake_venv / "bin" / "activate").write_text(
        'ACTIVATE_ARGC="$#"\nexport ACTIVATE_ARGC\nexport VIRTUAL_ENV="'
        + str(fake_venv)
        + '"\n',
        encoding="utf-8",
    )

    tmp_dir = tmp_path / "hook_tmp"
    tmp_dir.mkdir()
    posix_hook = ShellHookManager.render_hook("bash")
    script = (
        "set -euo pipefail\n"
        f'export PATH="{fake_bin}:$PATH"\n'
        f'export TMPDIR="{tmp_dir}"\n'
        f"{posix_hook}\n"
        "rlinf check-env\n"
        "rlinf use fail || rc=$?\n"
        'printf "FAIL_RC=%s\\n" "${rc:-0}"\n'
        f'rlinf use "{fake_venv}"\n'
        'printf "ARGC=%s VENV=%s\\n" "${ACTIVATE_ARGC:-missing}" "${VIRTUAL_ENV:-}"\n'
    )
    proc = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ACT=UNSET" in proc.stdout
    assert "FAIL_RC=2" in proc.stdout
    assert f"ARGC=0 VENV={fake_venv}" in proc.stdout
    assert list(tmp_dir.iterdir()) == []

    # Fish hook never passes `command` to /usr/bin/env and handles empty TMPDIR.
    fish_hook = ShellHookManager.render_hook("fish")
    assert "env RLINF_ACTIVATE_FILE" not in fish_hook
    assert "set -lx RLINF_ACTIVATE_FILE" in fish_hook
    assert 'test -n "$TMPDIR"' in fish_hook
    if shutil.which("fish"):
        fish_check = subprocess.run(
            ["fish", "-n"],
            input=fish_hook,
            capture_output=True,
            text=True,
            check=False,
        )
        assert fish_check.returncode == 0, fish_check.stderr

    # PowerShell hook guards empty Get-Content -Raw and checks lowercase activate.ps1.
    pwsh_hook = ShellHookManager.render_hook("pwsh")
    assert "if ($raw)" in pwsh_hook
    assert "bin/activate.ps1" in pwsh_hook
    assert '$args[0] -ne "use"' in pwsh_hook


def test_shell_hook_handles_unset_home_and_non_utf8_rc(tmp_path, monkeypatch):
    # install_shell_hook / uninstall_shell_hook return status='error' instead of crashing.
    bad_home = tmp_path / "bad_home"
    bad_home.mkdir()
    (bad_home / ".bashrc").write_bytes(b"\xff\xfeinvalid-utf8\n")
    res_bad = ShellHookManager.install_hook("bash", home=bad_home, env={})
    assert res_bad.status == "error"
    res_un = ShellHookManager.uninstall_hook("bash", home=bad_home, env={})
    assert res_un.status == "error"

    monkeypatch.setattr(
        Path,
        "home",
        classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError("HOME not set"))),
    )
    res_no_home = ShellHookManager.install_hook("bash", env={})
    assert res_no_home.status == "error"


def test_sdist_build_ignores_unrelated_parent_pyproject(tmp_path):
    # unpacking cli sdist inside another Python project must read PKG-INFO, not ../pyproject.toml.
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        pytest.skip("uv not available")

    import tarfile

    dist_dir = tmp_path / "dist"
    build_sdist = subprocess.run(
        [
            uv_bin,
            "build",
            "--sdist",
            "--no-build-isolation",
            str(REPO_ROOT / "cli"),
            "--out-dir",
            str(dist_dir),
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if "site-packages" in p),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_sdist.returncode == 0, build_sdist.stderr
    sdists = list(dist_dir.glob("rlinf_cli-*.tar.gz"))
    assert len(sdists) == 1

    fake_parent = tmp_path / "other_project"
    fake_parent.mkdir()
    (fake_parent / "pyproject.toml").write_text(
        '[project]\nname = "other"\nversion = "9.9.9"\n',
        encoding="utf-8",
    )
    with tarfile.open(sdists[0], "r:gz") as tf:
        tf.extractall(fake_parent)
    unpacked = next(fake_parent.glob("rlinf_cli-*"))

    whl_out = tmp_path / "whl_out"
    build_whl = subprocess.run(
        [
            uv_bin,
            "build",
            "--wheel",
            "--no-build-isolation",
            str(unpacked),
            "--out-dir",
            str(whl_out),
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if "site-packages" in p),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_whl.returncode == 0, build_whl.stderr
    wheels = list(whl_out.glob("rlinf_cli-*.whl"))
    assert len(wheels) == 1
    assert "9.9.9" not in wheels[0].name


def test_cli_find_checkout_root_traverses_parents():
    # find_checkout_root(start=subdir) walks parents of start.
    sys.path.insert(0, str(REPO_ROOT / "cli"))
    try:
        import rlinf_cli

        assert (
            rlinf_cli.CheckoutLauncher.find_checkout_root(REPO_ROOT / "rlinf" / "cli")
            == REPO_ROOT
        )
    finally:
        sys.path.remove(str(REPO_ROOT / "cli"))


def test_doctor_env_visibility_malformed_hf_and_outside_repo_venv(
    tmp_path, monkeypatch
):
    # empty CUDA_VISIBLE_DEVICES, ROCR/MACA/SUPA vars, malformed HF_ENDPOINT,
    # and explicit --venv delegation outside a repo checkout.

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("MACA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("SUPA_VISIBLE_DEVICES", "3")
    summary = EnvironmentDoctor._visible_device_env_summary()
    assert "CUDA_VISIBLE_DEVICES=''" in summary
    assert "ROCR_VISIBLE_DEVICES=0,1" in summary
    assert "MUSA_VISIBLE_DEVICES=1" in summary
    assert "MACA_VISIBLE_DEVICES=2" in summary
    assert "SUPA_VISIBLE_DEVICES=3" in summary

    monkeypatch.setenv("HF_ENDPOINT", "hf-mirror.com")
    hf_res = EnvironmentDoctor._check_huggingface(check_network=True)
    assert hf_res.status == CheckStatus.WARN

    # Outside a repo checkout, `rlinf doctor --venv <alt_venv>` delegates to alt_venv's Python.
    alt_venv = tmp_path / "alt-venv"
    venv.create(alt_venv, with_pip=False, symlinks=True)
    out = io.StringIO()
    err = io.StringIO()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RLINF_REPO_PATH", raising=False)
    rc = main(
        ["doctor", "--venv", str(alt_venv), "--json"],
        repo_root=tmp_path,
        stream=out,
        err_stream=err,
    )
    assert rc in (0, 1)
    checks = json.loads(out.getvalue())
    py_detail = next(c["detail"] for c in checks if c["name"] == "Python")
    assert str(alt_venv) in py_detail


def test_rlinf_log_dir_fallback_search_tokens_typo_guard_and_subgroups(tmp_path):
    # RLINF_LOG_DIR fallback sets runner.logger.log_path when --log-dir is omitted.
    collect_spec = CATALOG.resolve("realworld_collect_data", RecipeMode.COLLECT)
    target_log = tmp_path / "franka-demo"
    plan = PLANNER.build_plan(
        collect_spec,
        base_env={"RLINF_LOG_DIR": str(target_log)},
        python_executable=sys.executable,
    )
    assert plan.log_dir == target_log.resolve()
    assert f"runner.logger.log_path={target_log.resolve()}" in plan.command

    # multi-token unquoted --search matches quoted --search.
    out_unquoted = io.StringIO()
    out_quoted = io.StringIO()
    assert (
        main(
            ["list", "--search", "openpi", "pi05", "--json"],
            repo_root=REPO_ROOT,
            stream=out_unquoted,
        )
        == 0
    )
    assert (
        main(
            ["list", "--search", "openpi pi05", "--json"],
            repo_root=REPO_ROOT,
            stream=out_quoted,
        )
        == 0
    )
    assert json.loads(out_unquoted.getvalue()) == json.loads(out_quoted.getvalue())
    assert len(json.loads(out_unquoted.getvalue())) > 0

    # typo guard catches --flag=value typos.
    for bad_flag in ("--placment=0", "--ven=.venv"):
        err = io.StringIO()
        rc = main(
            ["train", "maniskill_ppo_mlp", bad_flag, "--dry-run"],
            repo_root=REPO_ROOT,
            stream=io.StringIO(),
            err_stream=err,
        )
        assert rc == 2
        assert "Unknown option" in err.getvalue()

    # explicit --runner selects concrete runners for external YAMLs without runner.type.
    dummy_yaml = tmp_path / "generic_config.yaml"
    dummy_yaml.write_text("runner:\n  task_type: sft\n", encoding="utf-8")
    vlm_spec = CATALOG.resolve(
        str(dummy_yaml),
        RecipeMode.TRAIN,
        runner="sft/vlm",
    )
    assert vlm_spec.entry_script == REPO_ROOT / "examples/sft/train_vlm_sft.py"
    recap_spec = CATALOG.resolve(
        str(dummy_yaml),
        RecipeMode.TRAIN,
        runner="offline_rl/recap",
    )
    assert (
        recap_spec.entry_script
        == REPO_ROOT / "examples/offline_rl/advantage_labeling/recap/train_value.py"
    )
    steam_spec = CATALOG.resolve(
        str(dummy_yaml),
        RecipeMode.TRAIN,
        runner="offline_rl/steam",
    )
    assert (
        steam_spec.entry_script
        == REPO_ROOT / "examples/offline_rl/advantage_labeling/steam/train_steam.py"
    )
    cfg_spec = CATALOG.resolve(
        str(dummy_yaml),
        RecipeMode.TRAIN,
        runner="offline_rl/cfg_rl",
    )
    assert (
        cfg_spec.entry_script
        == REPO_ROOT / "examples/offline_rl/policy_optimization/cfg_rl/train_cfg.py"
    )
    # Multi-directory searchpath uses hydra.searchpath=[...] instead of repeated --config-dir.
    cfg_plan = PLANNER.build_plan(
        cfg_spec,
        base_env={"_RLINF_CLI_DELEGATED": "1"},
        python_executable=sys.executable,
    )
    assert cfg_plan.command.count("--config-dir") == 0
    assert any(
        tok.startswith("hydra.searchpath=[file://")
        and "examples/offline_rl/config" in tok
        and "examples/embodiment/config" in tok
        for tok in cfg_plan.command
    )
    assert "_RLINF_CLI_DELEGATED" not in cfg_plan.env

    # External reward YAMLs route eval and collect to reward scripts, not embodied defaults.
    reward_eval_spec = CATALOG.resolve(
        str(dummy_yaml),
        RecipeMode.EVAL,
        runner="reward",
    )
    assert (
        reward_eval_spec.entry_script
        == REPO_ROOT / "examples/reward/eval_realworld_teleop.py"
    )
    assert reward_eval_spec.env_profile == "reward"

    reward_collect_spec = CATALOG.resolve(
        str(dummy_yaml),
        RecipeMode.COLLECT,
        runner="reward",
    )
    assert (
        reward_collect_spec.entry_script
        == REPO_ROOT / "examples/reward/realworld_collect_process_dataset.py"
    )
    assert reward_collect_spec.env_profile == "reward"


def test_resolve_venv_prefers_repo_venv_over_system_python_with_hydra(
    tmp_path, monkeypatch
):
    fake_repo = tmp_path / "repo"
    default_py = fake_repo / ".venv" / "bin" / "python"
    default_py.parent.mkdir(parents=True)
    default_py.write_text("#!/bin/sh\n", encoding="utf-8")
    default_py.chmod(0o755)

    # Simulate bare system Python (sys.prefix == sys.base_prefix) that happens to
    # have hydra installed in system site-packages (e.g., vendor container image).
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: object() if name == "hydra" else None,
    )

    py_sys, venv_dir = VenvResolver.resolve_python(fake_repo, base_env={})
    assert Path(py_sys).resolve() == default_py.resolve()
    assert venv_dir == (fake_repo / ".venv").resolve()

    # Repository .venv beats an external pre-activated VIRTUAL_ENV (e.g. Docker /opt/venv/openvla)
    # and strips the old venv's bin/ from PATH when loading .venv/bin/activate.
    ext_venv = tmp_path / "opt_venv_openvla"
    ext_py = ext_venv / "bin" / "python"
    ext_py.parent.mkdir(parents=True)
    ext_py.write_text("#!/bin/sh\n", encoding="utf-8")
    ext_py.chmod(0o755)
    (fake_repo / ".venv" / "bin" / "activate").write_text(
        f'export VIRTUAL_ENV="{fake_repo / ".venv"}"\n'
        f'export PATH="{fake_repo / ".venv" / "bin"}:$PATH"\n'
        'export RLINF_REPO_VENV_MARKER="from_repo_venv"\n',
        encoding="utf-8",
    )
    py_over_ext, venv_over_ext = VenvResolver.resolve_python(
        fake_repo, base_env={"VIRTUAL_ENV": str(ext_venv)}
    )
    assert Path(py_over_ext).resolve() == default_py.resolve()
    assert venv_over_ext == (fake_repo / ".venv").resolve()
    loaded_env = VenvResolver.load_activate_env(
        venv_over_ext,
        {
            "VIRTUAL_ENV": str(ext_venv),
            "PATH": f"{ext_venv / 'bin'}:/usr/bin:/bin",
        },
    )
    assert loaded_env["VIRTUAL_ENV"] == str((fake_repo / ".venv").resolve())
    assert loaded_env["RLINF_REPO_VENV_MARKER"] == "from_repo_venv"
    assert str(ext_venv / "bin") not in loaded_env["PATH"].split(os.pathsep)

    # An active VIRTUAL_ENV inside the repository (e.g. .venv-openpi via `rlinf use`)
    # still takes precedence over <repo_root>/.venv.
    alt_repo_venv = fake_repo / ".venv-openpi"
    alt_repo_py = alt_repo_venv / "bin" / "python"
    alt_repo_py.parent.mkdir(parents=True)
    alt_repo_py.write_text("#!/bin/sh\n", encoding="utf-8")
    alt_repo_py.chmod(0o755)
    py_repo_alt, venv_repo_alt = VenvResolver.resolve_python(
        fake_repo, base_env={"VIRTUAL_ENV": str(alt_repo_venv)}
    )
    assert Path(py_repo_alt).resolve() == alt_repo_py.resolve()
    assert venv_repo_alt == alt_repo_venv.resolve()

    # Without <repo_root>/.venv, external VIRTUAL_ENV (e.g. Docker switch_env) and
    # active Conda environments with hydra are preserved.
    fake_repo_no_venv = tmp_path / "repo_no_venv"
    fake_repo_no_venv.mkdir()
    py_ext_fallback, venv_ext_fallback = VenvResolver.resolve_python(
        fake_repo_no_venv, base_env={"VIRTUAL_ENV": str(ext_venv)}
    )
    assert Path(py_ext_fallback).resolve() == ext_py.resolve()
    assert venv_ext_fallback == ext_venv.resolve()

    py_conda, conda_venv = VenvResolver.resolve_python(
        fake_repo_no_venv, base_env={"CONDA_PREFIX": "/opt/conda/envs/rlinf"}
    )
    assert py_conda == sys.executable
    assert conda_venv is None


def test_find_repo_root_honors_repo_path_env(tmp_path, monkeypatch):
    checkout_a = tmp_path / "checkout_a"
    checkout_b = tmp_path / "checkout_b"
    for co in (checkout_a, checkout_b):
        (co / "examples").mkdir(parents=True)
        (co / "rlinf").mkdir(parents=True)

    monkeypatch.chdir(checkout_a)
    monkeypatch.delenv("RLINF_REPO_PATH", raising=False)
    monkeypatch.setenv("REPO_PATH", str(checkout_b))
    assert RecipeCatalog.find_repo_root() == checkout_b.resolve()

    # RLINF_REPO_PATH still takes precedence over REPO_PATH when both are set.
    monkeypatch.setenv("RLINF_REPO_PATH", str(checkout_a))
    assert RecipeCatalog.find_repo_root() == checkout_a.resolve()


def test_all_ci_workflow_e2e_commands_resolve_via_runner_type():
    workflows_dir = REPO_ROOT / ".github/workflows"
    launch_re = re.compile(r"\brlinf\s+(train|eval|collect)\s+(.+)$")
    checked = 0
    for wf_path in sorted(workflows_dir.glob("*-tests.yml")):
        if wf_path.name == "ci-tests.yml":
            continue
        text = wf_path.read_text(encoding="utf-8")
        assert "--family" not in text and "--subgroup" not in text, wf_path.name
        assert "python3 -m rlinf.cli" not in text, wf_path.name
        joined = re.sub(r"\\\n\s*", " ", text)
        for line in joined.splitlines():
            match = launch_re.search(line)
            if not match:
                continue
            mode = RecipeMode(match.group(1))
            tokens = shlex.split(match.group(2).split("#", 1)[0].strip())
            assert "--async" not in tokens, (wf_path.name, tokens)
            target = None
            i = 0
            while i < len(tokens):
                tok = tokens[i]
                if tok in (
                    "--venv",
                    "--log-dir",
                    "--benchmark",
                    "--placement",
                    "--runner",
                ):
                    i += 2
                elif tok.startswith("-"):
                    i += 1
                elif target is None:
                    target = tok
                    i += 1
                else:
                    i += 1
            assert target is not None and target.startswith("tests/e2e_tests/"), line
            yaml_path = REPO_ROOT / target
            assert yaml_path.is_file(), target
            declared = RecipeCatalog.read_yaml_runner_type(yaml_path)
            assert declared in RUNNER_SPECS, (target, declared)
            spec = CATALOG.resolve(str(yaml_path), mode)
            assert spec.runner == declared
            assert spec.entry_script.is_file()
            checked += 1

    assert checked >= 150


def test_external_yaml_runner_type_and_cli_override_ignore_path_heuristics(tmp_path):
    # Misleading parent directory and filename tokens must never influence routing.
    misleading_dir = tmp_path / "offline_rl" / "agent"
    misleading_dir.mkdir(parents=True)
    tricky_yaml = misleading_dir / "sft_vlm_async_eval_collect_smoke.yaml"
    tricky_yaml.write_text(
        "cluster:\n  num_nodes: 1\nrunner:\n  type: embodied\n",
        encoding="utf-8",
    )

    sync_spec = CATALOG.resolve(str(tricky_yaml), RecipeMode.TRAIN)
    assert sync_spec.runner == "embodied"
    assert (
        sync_spec.entry_script
        == REPO_ROOT / "examples/embodiment/train_embodied_agent.py"
    )

    # Explicit --runner overrides YAML runner.type.
    async_override = CATALOG.resolve(
        str(tricky_yaml), RecipeMode.TRAIN, runner="embodied/async"
    )
    assert async_override.runner == "embodied/async"
    assert (
        async_override.entry_script == REPO_ROOT / "examples/embodiment/train_async.py"
    )

    # --async is rejected for non-embodied runners.
    with pytest.raises(ValueError, match="'--async' is only supported"):
        CATALOG.resolve(
            str(tricky_yaml), RecipeMode.TRAIN, runner="sft/vla", use_async=True
        )

    # Ambiguous runner group requires a concrete variant for external YAMLs.
    with pytest.raises(ValueError, match="requires a specific variant"):
        CATALOG.resolve(str(tricky_yaml), RecipeMode.TRAIN, runner="agent")

    # External YAML without runner.type fails clearly when --runner is omitted.
    bare_yaml = misleading_dir / "no_runner_type.yaml"
    bare_yaml.write_text("cluster:\n  num_nodes: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="runner\\.type"):
        CATALOG.resolve(str(bare_yaml), RecipeMode.TRAIN)

    # rlinf show includes --runner in Run: when YAML lacks a matching runner.type.
    show_spec = CATALOG.resolve_any_mode(str(bare_yaml), runner="reasoning")
    show_info = CATALOG.inspect(show_spec)
    assert "--runner reasoning" in show_info["launch_command"]

    # Stdlib text fallback handles 2-space & 4-space indents and ignores nested logger.type.
    text_4space = (
        "runner:\n    logger:\n        type: wandb\n    type: offline_rl/cfg_rl\n"
    )
    assert RecipeCatalog._read_runner_type_from_text(text_4space) == "offline_rl/cfg_rl"


def test_wrong_mode_file_path_raises_with_subcommand_hint():
    eval_yaml = (
        REPO_ROOT / "examples/embodiment/config/realworld_so101_eval_openpi.yaml"
    )
    with pytest.raises(ValueError, match="rlinf eval"):
        CATALOG.resolve(str(eval_yaml), RecipeMode.TRAIN)

    collect_yaml = REPO_ROOT / "examples/embodiment/config/realworld_collect_data.yaml"
    with pytest.raises(ValueError, match="rlinf collect"):
        CATALOG.resolve(str(collect_yaml), RecipeMode.TRAIN)

    sft_yaml = REPO_ROOT / "examples/sft/config/libero_sft_openpi.yaml"
    with pytest.raises(ValueError, match="rlinf train"):
        CATALOG.resolve(str(sft_yaml), RecipeMode.EVAL)


def test_direct_venv_interpreter_loads_activate_exports_without_virtual_env(tmp_path):
    fake_repo_no_venv = tmp_path / "repo_no_venv"
    fake_repo_no_venv.mkdir()
    fake_repo_with_venv = tmp_path / "repo_with_venv"
    repo_default_py = fake_repo_with_venv / ".venv" / "bin" / "python"
    repo_default_py.parent.mkdir(parents=True)
    repo_default_py.write_text("#!/bin/sh\n", encoding="utf-8")
    repo_default_py.chmod(0o755)

    direct_venv = tmp_path / "direct-venv"
    venv.create(direct_venv, with_pip=False, symlinks=True, system_site_packages=False)
    # Stub hydra inside direct_venv so it models an installed RLinf venv even when
    # REPO_ROOT/.venv exists (as on CI runners).
    site_pkgs = next((direct_venv / "lib").glob("python*/site-packages"))
    (site_pkgs / "hydra.py").write_text("", encoding="utf-8")
    activate_file = direct_venv / "bin" / "activate"
    activate_file.write_text(
        activate_file.read_text(encoding="utf-8")
        + '\nexport RLINF_DIRECT_ACTIVATE_TEST="loaded_from_prefix"\n',
        encoding="utf-8",
    )
    code = (
        "from pathlib import Path\n"
        "from rlinf.cli.catalog import RecipeCatalog, RecipeMode\n"
        "from rlinf.cli.launcher import LaunchPlanner, VenvResolver\n"
        f"repo = Path({str(REPO_ROOT)!r})\n"
        f"py1, vd1 = VenvResolver.resolve_python(Path({str(fake_repo_no_venv)!r}), base_env={{}})\n"
        f"assert vd1 == Path({str(direct_venv)!r}).resolve(), (py1, vd1)\n"
        f"py2, vd2 = VenvResolver.resolve_python(Path({str(fake_repo_with_venv)!r}), base_env={{}})\n"
        f"assert vd2 == Path({str(fake_repo_with_venv / '.venv')!r}).resolve(), (py2, vd2)\n"
        "spec = RecipeCatalog(repo).resolve('maniskill_ppo_mlp', RecipeMode.TRAIN)\n"
        f"plan = LaunchPlanner(Path({str(fake_repo_no_venv)!r})).build_plan(spec, base_env={{'PATH': '/usr/bin:/bin'}})\n"
        "assert plan.env.get('RLINF_DIRECT_ACTIVATE_TEST') == 'loaded_from_prefix', plan.env\n"
    )
    proc = subprocess.run(
        [str(direct_venv / "bin" / "python"), "-c", code],
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_external_show_and_mode_validation_handle_no_eval_and_train_only(tmp_path):
    no_eval_yaml = (
        REPO_ROOT
        / "tests/e2e_tests/offline_rl/recap_value_model_sft_libero_no_eval.yaml"
    )
    assert no_eval_yaml.is_file()
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["show", str(no_eval_yaml), "--json"],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    info = json.loads(out.getvalue())
    assert info["mode"] == "train"
    assert info["entry_script"].endswith("train_value.py")
    assert str(no_eval_yaml.relative_to(REPO_ROOT)) in info["launch_command"]

    ext_diff = tmp_path / "custom_diffusion.yaml"
    ext_diff.write_text("runner:\n  task_type: diffusion\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not support 'eval' mode"):
        CATALOG.resolve(str(ext_diff), RecipeMode.EVAL, runner="diffusion")

    ext_eval_only = tmp_path / "custom_robot_check.yaml"
    ext_eval_only.write_text(
        "defaults:\n"
        "  - env/maniskill_pick_cube@env.eval\n"
        "runner:\n"
        "  type: embodied\n"
        "rollout:\n"
        "  model:\n"
        "    model_type: openpi\n",
        encoding="utf-8",
    )
    eval_spec = CATALOG.resolve_any_mode(str(ext_eval_only))
    assert eval_spec.mode == RecipeMode.EVAL
    assert eval_spec.entry_script == REPO_ROOT / "evaluations/eval_embodied_agent.py"


def test_doctor_flags_pep420_namespace_ray_shadow(monkeypatch):
    import types

    fake_ray = types.ModuleType("ray")
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    res = EnvironmentDoctor._check_ray()
    assert res.status == CheckStatus.FAIL
    assert "namespace package" in res.detail


def test_hydra_quoting_for_special_chars_in_log_dir_and_robocasa365_eval(
    tmp_path, monkeypatch
):
    special_dir = tmp_path / "run=1,tag=a"
    spec = CATALOG.resolve("maniskill_ppo_mlp", RecipeMode.TRAIN)
    plan = PLANNER.build_plan(
        spec,
        log_dir=special_dir,
        base_env={},
        python_executable=sys.executable,
    )
    log_override = next(
        tok for tok in plan.command if tok.startswith("runner.logger.log_path=")
    )
    monkeypatch.setenv("REPO_PATH", str(REPO_ROOT))
    monkeypatch.setenv("EMBODIED_PATH", str(REPO_ROOT / "examples/embodiment"))
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.1", config_dir=str(spec.config_dir)):
        cfg = compose(config_name=spec.name, overrides=[log_override])
    assert cfg.runner.logger.log_path == str(special_dir.resolve())
    GlobalHydra.instance().clear()

    rc_eval = CATALOG.resolve("robocasa365_opendrawer_ppo_openpi", RecipeMode.EVAL)
    rc_plan = PLANNER.build_plan(rc_eval, base_env={}, python_executable=sys.executable)
    assert rc_plan.env.get("NUMBA_DISABLE_JIT") == "1"


def test_cli_env_install_doctor_list_remove_and_install_dir(tmp_path):
    import io
    import json

    from rlinf.cli.main import main as cli_main

    env_dir = tmp_path / "rlinf_root"
    manifest_dir = tmp_path / "my_env_pkg"
    manifest_dir.mkdir()
    (manifest_dir / "manifest.yaml").write_text(
        "name: cli_demo_env\nloader: rlinf.envs.shell:ShellEnv\nsandbox: local\n",
        encoding="utf-8",
    )

    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(
        ["env", "install", str(manifest_dir), "--dir", str(env_dir), "--dry-run"],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    assert "Dry run complete" in out.getvalue()
    assert not (env_dir / "registry.json").exists()

    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(
        ["env", "install", str(manifest_dir), "--dir", str(env_dir)],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    assert "Verify [PASS]" in out.getvalue()
    assert (env_dir / "registry.json").is_file()

    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(
        ["env", "list", "--dir", str(env_dir), "--json"],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    listed = json.loads(out.getvalue())["envs"]
    assert "cli_demo_env" in listed

    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(
        ["env", "doctor", "cli_demo_env", "--dir", str(env_dir)],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    assert "Target 'cli_demo_env': ready via sandbox=local" in out.getvalue()

    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(
        ["env", "remove", "cli_demo_env", "--dir", str(env_dir)],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    assert "Removed cli_demo_env" in out.getvalue()
    assert not (env_dir / "envs" / "cli_demo_env").exists()

    # rlinf install --dir maps to <dir>/venv and rejects combining --dir and --venv.
    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(
        [
            "install",
            "embodied",
            "--env",
            "dummy",
            "--dir",
            str(env_dir),
            "--dry-run",
        ],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 0, err.getvalue()
    assert str(env_dir / "venv") in out.getvalue()

    out, err = io.StringIO(), io.StringIO()
    rc = cli_main(
        [
            "install",
            "embodied",
            "--env",
            "dummy",
            "--dir",
            str(env_dir),
            "--venv",
            str(tmp_path / "other"),
            "--dry-run",
        ],
        repo_root=REPO_ROOT,
        stream=out,
        err_stream=err,
    )
    assert rc == 2
    assert "Cannot pass both '--dir' and '--venv'" in err.getvalue()
