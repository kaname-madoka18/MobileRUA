"""Record actual ORB-SLAM3 v3 runtime provenance after a real RGB-D smoke replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

ORB_UPSTREAM_URL = "https://github.com/UZ-SLAMLab/ORB_SLAM3"
ORB_UPSTREAM_REVISION = "4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4"
PANGOLIN_UPSTREAM_URL = "https://github.com/stevenlovegrove/Pangolin"
PANGOLIN_UPSTREAM_REVISION = "3667bb76edcc3e4111d2bee7935ce204f04026d9"

WRAPPER_SOURCE_PATHS = (
    "mobilerua/perception/localization/orbslam3_native.py",
    "mobilerua/perception/localization/b1k/orbslam3_odometry.py",
    "mobilerua/perception/localization/b1k/orb_tracking_stream.py",
    "mobilerua/perception/localization/b1k/orbslam3_deployment.py",
    "mobilerua/evaluation/b1k/probes/orbslam3_smoke.py",
    "scripts/runtime/orbslam3/rgbd_pipe.cc",
    "scripts/runtime/orbslam3/CMakeLists.txt",
    "scripts/runtime/orbslam3/build.sh",
    "scripts/runtime/orbslam3/orbslam3.patch",
)


def _command_line(arguments: list[str]) -> str:
    try:
        return subprocess.check_output(arguments, text=True).splitlines()[0].strip()
    except Exception:
        return "unknown"


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _format_local(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return str(resolved)


def _format_remote(local_str: str, local_prefix: Path | None, remote_prefix: Path | None) -> str:
    if local_prefix is not None and remote_prefix is not None:
        candidate = Path(local_str)
        if not candidate.is_absolute():
            candidate = (REPO_ROOT / candidate).resolve()
        else:
            candidate = candidate.resolve()
        prefix = local_prefix.resolve()
        if candidate.is_relative_to(prefix):
            return (remote_prefix / candidate.relative_to(prefix)).as_posix()
    return local_str


def _artifact(path: Path, local_prefix: Path | None, remote_prefix: Path | None) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    local_str = _format_local(resolved)
    return {
        "path": local_str,
        "remote_path": _format_remote(local_str, local_prefix, remote_prefix),
        "sha256": _digest(resolved),
        "bytes": resolved.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = os.environ.get("MOBILERUA_WORKSPACE", "/opt/mobilerua")
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path(workspace) / "runtimes/orbslam3",
        help="Built ORB-SLAM3 runtime directory containing bin/ (and default src/ORB_SLAM3)",
    )
    parser.add_argument(
        "--orb-source",
        type=Path,
        default=None,
        help="Patched ORB-SLAM3 source directory (default: <runtime-dir>/src/ORB_SLAM3)",
    )
    parser.add_argument("--report", type=Path, required=True, help="smoke.json produced by orbslam3_smoke")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output manifest path (default: <runtime-dir>/manifest.json)",
    )
    parser.add_argument("--local-prefix", type=Path, default=None, help="Optional local workspace prefix to remap")
    parser.add_argument("--remote-prefix", type=Path, default=None, help="Optional remote workspace prefix for remote_path")
    args = parser.parse_args(argv)

    runtime_dir = args.runtime_dir.expanduser().resolve()
    orb_source = (args.orb_source or (runtime_dir / "src/ORB_SLAM3")).expanduser().resolve()
    report_path = args.report.expanduser().resolve(strict=True)
    output_path = (args.output or (runtime_dir / "manifest.json")).expanduser().resolve()

    if (args.local_prefix is None) != (args.remote_prefix is None):
        parser.error("--local-prefix and --remote-prefix must be specified together")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    passed = bool(
        report.get("native_protocol") == "orbslam3_rgbd_pipe_v3"
        and report.get("native_snapshot_origin_checked") is True
        and report.get("native_exitcode") == 0
        and report.get("tracking_ok", 0) >= 3
        and bool(report.get("finite_trajectory"))
        and report.get("final_trajectory_rows", 0) >= 3
    )

    patch_path = SCRIPT_DIR / "orbslam3.patch"
    report_local = _format_local(report_path)
    manifest = {
        "backend": "official_ORB_SLAM3_RGBD",
        "protocol": "orbslam3_rgbd_pipe_v3",
        "executable": _artifact(runtime_dir / "bin/orbslam3_rgbd", args.local_prefix, args.remote_prefix),
        "native_binary": _artifact(runtime_dir / "bin/orbslam3_rgbd_native", args.local_prefix, args.remote_prefix),
        "vocabulary": _artifact(orb_source / "Vocabulary/ORBvoc.txt", args.local_prefix, args.remote_prefix),
        "libraries": [
            _artifact(orb_source / rel, args.local_prefix, args.remote_prefix)
            for rel in (
                "lib/libORB_SLAM3.so",
                "Thirdparty/DBoW2/lib/libDBoW2.so",
                "Thirdparty/g2o/lib/libg2o.so",
            )
        ],
        "wrapper_sources": [
            _artifact(REPO_ROOT / rel, args.local_prefix, args.remote_prefix)
            for rel in WRAPPER_SOURCE_PATHS
        ],
        "source": {
            "revision": ORB_UPSTREAM_REVISION,
            "url": ORB_UPSTREAM_URL,
            "path": _format_local(orb_source),
            "patch": _artifact(patch_path, args.local_prefix, args.remote_prefix),
            "changes": (
                "C++17 build; bool++ replaced by =true preserving legacy saturation semantics; "
                "BUILD_ORB_EXAMPLES option; read-only map metadata getters; empty-safe active-map "
                "TUM snapshot export with atomic map_id/origin_keyframe_id/placeholders."
            ),
        },
        "pangolin": {
            "revision": PANGOLIN_UPSTREAM_REVISION,
            "url": PANGOLIN_UPSTREAM_URL,
        },
        "build_environment": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "compiler": _command_line(["g++", "--version"]),
            "cmake": _command_line(["cmake", "--version"]),
        },
        "validation": {
            "passed": passed,
            "report": report_local,
            "remote_report": _format_remote(report_local, args.local_prefix, args.remote_prefix),
            "sha256": _digest(report_path),
            "summary": report,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if not passed:
        print(
            json.dumps({"manifest": str(output_path), "validation_passed": False}),
            flush=True,
        )
        return 1

    from mobilerua.perception.localization.b1k.orbslam3_deployment import load_deployment

    load_deployment(output_path)
    print(
        json.dumps(
            {
                "manifest": str(output_path),
                "validation_passed": True,
                "protocol": manifest["protocol"],
                "revision": ORB_UPSTREAM_REVISION,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
