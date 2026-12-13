"""Tests for open-source B1K runtime environment build scripts and config bindings."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pytest
import yaml

from mobilerua.config.b1k import load
from mobilerua.config.b1k.paths import ROOT
from mobilerua.runtime.b1k.runner import environment as runner_environment
from scripts.runtime.curobo import record_inventory

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_runtime_env_scripts_exist_executable_and_valid_bash():
    expected_files = (
        REPO_ROOT / "scripts/runtime/curobo/curobo_v090.patch",
        REPO_ROOT / "scripts/runtime/curobo/record_inventory.py",
        REPO_ROOT / "scripts/runtime/curobo/build.sh",
        REPO_ROOT / "scripts/runtime/curobo/README.md",
        REPO_ROOT / "scripts/runtime/r1pro_ik/build.sh",
        REPO_ROOT / "scripts/runtime/r1pro_ik/README.md",
        REPO_ROOT / "scripts/runtime/setup_envs.sh",
    )
    for path in expected_files:
        assert path.is_file(), f"missing {path}"

    shell_scripts = (
        REPO_ROOT / "scripts/runtime/curobo/build.sh",
        REPO_ROOT / "scripts/runtime/r1pro_ik/build.sh",
        REPO_ROOT / "scripts/runtime/setup_envs.sh",
    )
    for script in shell_scripts:
        assert os.access(script, os.X_OK), f"not executable: {script}"
        checked = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert checked.returncode == 0, f"bash -n failed for {script}: {checked.stderr}"


def test_curobo_patch_covers_five_expected_files():
    patch_text = (REPO_ROOT / "scripts/runtime/curobo/curobo_v090.patch").read_text(encoding="utf-8")
    patched_paths = re.findall(r"^\+\+\+ b/(.+)$", patch_text, flags=re.MULTILINE)
    expected_paths = [
        "curobo/_src/curobolib/kernels/trajectory/bspline/bspline_interpolation.cuh",
        "curobo/_src/curobolib/kernels/trajectory/bspline/bspline_kernel.cuh",
        "curobo/_src/geom/data/data_voxel.py",
        "curobo/_src/motion/motion_planner.py",
        "curobo/_src/robot/types/self_collision_params.py",
    ]
    assert patched_paths == expected_paths
    assert [entry["path"] for entry in record_inventory.LOCAL_PATCHES] == expected_paths
    for entry in record_inventory.LOCAL_PATCHES:
        assert re.fullmatch(r"[0-9a-f]{64}", entry["upstream_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", entry["patched_sha256"])


def test_record_inventory_roundtrip_exclusions_and_tamper_detection(tmp_path: Path, monkeypatch):
    source_dir = tmp_path / "curobo-v090"
    patched_rel = "curobo/_src/motion/motion_planner.py"
    kernel_cache_rel = record_inventory.CUDA_CORE_KERNEL_CACHE_PATH
    solver_rel = record_inventory.SOLVER_TRAJOPT_PATH

    patched_bytes = b"# patched motion planner\n"
    upstream_bytes = b"# upstream motion planner\n"
    kernel_bytes = b"# pinned kernel cache\n"
    solver_bytes = b"# solver trajopt\n"
    asset_bytes = b"solid ignored\n"
    pyc_bytes = b"\x00\x01\x02"

    files = {
        source_dir / patched_rel: patched_bytes,
        source_dir / kernel_cache_rel: kernel_bytes,
        source_dir / solver_rel: solver_bytes,
        source_dir / "curobo/content/assets/ignored.obj": asset_bytes,
        source_dir / "curobo/examples/ignored_demo.py": b"print('example')\n",
        source_dir / "curobo/tests/ignored_test.py": b"def test_noop(): pass\n",
        source_dir / "curobo/__pycache__/ignored.cpython-311.pyc": pyc_bytes,
    }
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    monkeypatch.setattr(
        record_inventory,
        "CUDA_CORE_KERNEL_CACHE_SHA256",
        hashlib.sha256(kernel_bytes).hexdigest(),
    )
    monkeypatch.setattr(
        record_inventory,
        "LOCAL_PATCHES",
        (
            {
                "path": patched_rel,
                "description": "synthetic test patch",
                "upstream_sha256": hashlib.sha256(upstream_bytes).hexdigest(),
                "patched_sha256": hashlib.sha256(patched_bytes).hexdigest(),
            },
        ),
    )

    output = source_dir / "runtime_inventory.json"
    assert record_inventory.main(["--source-dir", str(source_dir), "--output", str(output)]) == 0
    inventory = json.loads(output.read_text(encoding="utf-8"))
    assert inventory["revision"] == record_inventory.UPSTREAM_REVISION
    assert set(inventory["source_sha256"]) == {patched_rel, kernel_cache_rel, solver_rel}
    assert "curobo/content/assets/ignored.obj" not in inventory["source_sha256"]
    assert record_inventory.main(["--source-dir", str(source_dir), "--output", str(output), "--verify-only"]) == 0

    # Tampering with kernel_cache.py or a patched file must fail verification.
    (source_dir / kernel_cache_rel).write_bytes(b"# tampered kernel cache\n")
    assert record_inventory.main(["--source-dir", str(source_dir), "--output", str(output), "--verify-only"]) != 0
    (source_dir / kernel_cache_rel).write_bytes(kernel_bytes)
    (source_dir / patched_rel).write_bytes(upstream_bytes)
    assert record_inventory.main(["--source-dir", str(source_dir), "--output", str(output), "--verify-only"]) != 0


def test_b1k_configs_and_runner_resolve_curobo_dependency_sources():
    defaults = yaml.safe_load((REPO_ROOT / "configs/b1k/evaluation/defaults.yaml").read_text(encoding="utf-8"))
    assert defaults["runtime"]["dependency_sources"] == {"vendor/curobo": "../runtimes/curobo-v090"}

    loaded = load(REPO_ROOT / "configs/b1k/deployment.example.yaml")
    assert loaded["runtime"]["dependency_sources"] == {"vendor/curobo": "/opt/mobilerua/runtimes/curobo-v090"}

    env = runner_environment(
        {
            "deployment": {"workspace": "..", "remote_workspace": "/opt/mobilerua"},
            "runtime": {
                "curobo_python": "../envs/curobo-v090/bin/python",
                "cuda_home": "/usr/local/cuda-12.8",
                "dependency_sources": {"vendor/curobo": "../runtimes/curobo-v090"},
            },
            "simulator": {"path": "../simulators/behavior-1k"},
        }
    )
    deps = json.loads(env["B1K_DEPENDENCY_SOURCES"])
    expected_vendor = str((ROOT / "../runtimes/curobo-v090"))
    assert deps["vendor/curobo"] == expected_vendor


@pytest.mark.parametrize("mode", ("auto", "overlay", "merge", "standalone"))
def test_setup_envs_dry_run_modes(tmp_path: Path, mode: str):
    workspace = tmp_path / "ws"
    setup_script = REPO_ROOT / "scripts/runtime/setup_envs.sh"
    result = subprocess.run(
        [
            "bash",
            str(setup_script),
            "--workspace",
            str(workspace),
            "--ik-mode",
            mode,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "curobo/build.sh" in result.stdout
    assert "r1pro_ik/build.sh" in result.stdout
    assert "orbslam3/build.sh" in result.stdout
    if mode == "overlay":
        assert "--base-python" in result.stdout
    elif mode == "merge":
        assert "--into-python" in result.stdout
    elif mode == "standalone":
        assert "--env-dir" in result.stdout
    assert not workspace.exists()
