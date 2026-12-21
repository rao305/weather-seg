"""Unit tests for RunPod GraphQL pod_ctl.py dry-run behavior and shell script syntax."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
POD_CTL = REPO_ROOT / "scripts" / "runpod" / "pod_ctl.py"
SHELL_SCRIPTS = [
    REPO_ROOT / "scripts" / "runpod" / "setup_env.sh",
    REPO_ROOT / "scripts" / "runpod" / "download_data.sh",
    REPO_ROOT / "scripts" / "runpod" / "run_day1_baselines.sh",
    REPO_ROOT / "scripts" / "runpod" / "run_day2_train_eval.sh",
    REPO_ROOT / "scripts" / "runpod" / "run_day2_train.sh",
    REPO_ROOT / "scripts" / "runpod" / "run_day2_eval.sh",
    REPO_ROOT / "scripts" / "runpod" / "run_day3_export_bench.sh",
]


def _run_pod_ctl(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(POD_CTL), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_pod_ctl_create_volume_dry_run_uses_graphql_endpoint() -> None:
    res = _run_pod_ctl("create-volume", "--size-gb", "30")
    assert res.returncode == 0
    data = json.loads(res.stdout)
    assert data["mode"] == "dry_run"
    assert data["endpoint"] == "https://api.runpod.io/graphql"
    assert data["payload"]["variables"]["input"]["size"] == 30


def test_pod_ctl_create_pod_defaults_to_rtx3090_and_supports_a40_fallback() -> None:
    res_3090 = _run_pod_ctl("create-pod", "--volume-id", "vol-123")
    assert res_3090.returncode == 0
    d3090 = json.loads(res_3090.stdout)
    pod_in = d3090["payload"]["variables"]["input"]
    assert pod_in["gpuTypeId"] == "NVIDIA GeForce RTX 3090"
    assert pod_in["cloudType"] == "SECURE"
    assert pod_in["networkVolumeId"] == "vol-123"

    res_a40 = _run_pod_ctl("create-pod", "--gpu", "a40")
    assert res_a40.returncode == 0
    da40 = json.loads(res_a40.stdout)
    assert da40["payload"]["variables"]["input"]["gpuTypeId"] == "NVIDIA A40"


def test_pod_ctl_terminate_dry_run_and_missing_key_guard() -> None:
    res = _run_pod_ctl("terminate-pod", "--pod-id", "pod-xyz")
    assert res.returncode == 0
    data = json.loads(res.stdout)
    assert data["payload"]["variables"]["input"]["podId"] == "pod-xyz"

    # Passing --execute without RUNPOD_API_KEY must fail cleanly without hitting the network.
    res_no_key = _run_pod_ctl("--execute", "list-pods", env={"PATH": "/usr/bin:/bin"})
    assert res_no_key.returncode == 1
    assert "RUNPOD_API_KEY" in res_no_key.stderr


@pytest.mark.parametrize("script_path", SHELL_SCRIPTS)
def test_runpod_shell_scripts_pass_bash_syntax_check(script_path: Path) -> None:
    assert script_path.is_file()
    res = subprocess.run(
        ["bash", "-n", str(script_path)], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
