"""Tests for open-source ORB-SLAM3 v3 build scripts, manifest recorder, and smoke CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pytest

from mobilerua.evaluation.b1k.probes.orbslam3_smoke import (
    DEFAULT_EXECUTABLE,
    DEFAULT_VOCABULARY,
    _resolve_artifacts,
)
from mobilerua.perception.localization.b1k.orbslam3_deployment import load_deployment
from scripts.runtime.orbslam3 import record_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_SCRIPTS_DIR = REPO_ROOT / "scripts/runtime/orbslam3"


def _create_synthetic_runtime(tmp_path: Path) -> tuple[Path, Path]:
    runtime_dir = tmp_path / "runtime"
    orb_source = runtime_dir / "src/ORB_SLAM3"
    files = {
        runtime_dir / "bin/orbslam3_rgbd": b"#!/usr/bin/env bash\nexit 0\n",
        runtime_dir / "bin/orbslam3_rgbd_native": b"\x7fELFnative",
        orb_source / "Vocabulary/ORBvoc.txt": b"%YAML:1.0\n",
        orb_source / "lib/libORB_SLAM3.so": b"liborbslam3",
        orb_source / "Thirdparty/DBoW2/lib/libDBoW2.so": b"libdbow2",
        orb_source / "Thirdparty/g2o/lib/libg2o.so": b"libg2o",
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return runtime_dir, orb_source


def test_orbslam3_runtime_scripts_present_and_executable():
    expected = (
        "rgbd_pipe.cc",
        "orbslam3.patch",
        "CMakeLists.txt",
        "build.sh",
        "prepare_sysroot_deps.sh",
        "record_manifest.py",
        "manifest.example.json",
        "README.md",
    )
    for name in expected:
        assert (RUNTIME_SCRIPTS_DIR / name).is_file(), f"missing {name}"

    assert os.access(RUNTIME_SCRIPTS_DIR / "build.sh", os.X_OK)
    assert os.access(RUNTIME_SCRIPTS_DIR / "prepare_sysroot_deps.sh", os.X_OK)
    assert "orbslam3_rgbd_pipe_v3" in (RUNTIME_SCRIPTS_DIR / "rgbd_pipe.cc").read_text(encoding="utf-8")
    example = json.loads((RUNTIME_SCRIPTS_DIR / "manifest.example.json").read_text(encoding="utf-8"))
    assert example["protocol"] == "orbslam3_rgbd_pipe_v3"
    assert example["validation"]["passed"] is False


def test_record_manifest_and_load_deployment_roundtrip_and_tamper_detection(tmp_path: Path):
    runtime_dir, _ = _create_synthetic_runtime(tmp_path)
    report_path = tmp_path / "smoke.json"
    report_path.write_text(
        json.dumps(
            {
                "native_protocol": "orbslam3_rgbd_pipe_v3",
                "native_snapshot_origin_checked": True,
                "native_exitcode": 0,
                "tracking_ok": 12,
                "finite_trajectory": True,
                "final_trajectory_rows": 12,
            }
        ),
        encoding="utf-8",
    )
    manifest_path = runtime_dir / "manifest.json"
    rc = record_manifest.main(
        [
            "--runtime-dir",
            str(runtime_dir),
            "--report",
            str(report_path),
            "--output",
            str(manifest_path),
        ]
    )
    assert rc == 0
    loaded = load_deployment(manifest_path)
    assert loaded["protocol"] == "orbslam3_rgbd_pipe_v3"
    assert loaded["validation"]["passed"] is True
    assert Path(loaded["executable"]["path"]) == (runtime_dir / "bin/orbslam3_rgbd").resolve()

    # Tampering with any built binary must fail SHA-256 verification.
    (runtime_dir / "bin/orbslam3_rgbd_native").write_bytes(b"\x7fELFtampered")
    with pytest.raises(ValueError, match="Native ORB deployment artifact changed"):
        load_deployment(manifest_path)


def test_record_manifest_rejects_failed_smoke_report(tmp_path: Path):
    runtime_dir, _ = _create_synthetic_runtime(tmp_path)
    bad_report = tmp_path / "bad_smoke.json"
    bad_report.write_text(
        json.dumps(
            {
                "native_protocol": "orbslam3_rgbd_pipe_v3",
                "native_snapshot_origin_checked": True,
                "native_exitcode": 0,
                "tracking_ok": 1,
                "finite_trajectory": True,
                "final_trajectory_rows": 1,
            }
        ),
        encoding="utf-8",
    )
    manifest_path = runtime_dir / "manifest.json"
    rc = record_manifest.main(
        [
            "--runtime-dir",
            str(runtime_dir),
            "--report",
            str(bad_report),
            "--output",
            str(manifest_path),
        ]
    )
    assert rc == 1
    with pytest.raises(ValueError, match="Actual native ORB RGB-D replay must pass"):
        load_deployment(manifest_path)


def test_orbslam3_smoke_resolve_artifacts(tmp_path: Path):
    exe, voc = _resolve_artifacts(executable=None, vocabulary=None, manifest=None)
    assert exe == DEFAULT_EXECUTABLE
    assert voc == DEFAULT_VOCABULARY

    manifest = tmp_path / "manifest.json"
    custom_exe = tmp_path / "bin/orbslam3_rgbd"
    custom_voc = tmp_path / "ORBvoc.txt"
    manifest.write_text(
        json.dumps(
            {
                "executable": {"path": str(custom_exe)},
                "vocabulary": {"path": str(custom_voc)},
            }
        ),
        encoding="utf-8",
    )
    exe_m, voc_m = _resolve_artifacts(executable=None, vocabulary=None, manifest=manifest)
    assert exe_m == custom_exe
    assert voc_m == custom_voc
