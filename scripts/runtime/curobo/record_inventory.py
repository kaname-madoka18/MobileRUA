"""Generate and verify runtime_inventory.json for patched NVIDIA cuRobo v0.9.0."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

UPSTREAM_REVISION = "42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83"
UPSTREAM_VERSION = "0.9.0"
UPSTREAM_TAG = "v0.9.0"
SOLVER_TRAJOPT_PATH = "curobo/_src/solver/solver_trajopt.py"
CUDA_CORE_KERNEL_CACHE_PATH = "curobo/_src/curobolib/backends/cuda_core_backend/kernel_cache.py"
CUDA_CORE_KERNEL_CACHE_SHA256 = "726a5da9cb1db7ae16b706136a63c075158b08571fdaeab182a08490889e0835"

INVENTORY_SCOPE = (
    "Python runtime source, CUDA kernels and selected configuration; "
    "upstream examples, tests, C++ deployment and optional robot assets excluded"
)

LOCAL_PATCHES: tuple[dict[str, str], ...] = (
    {
        "path": "curobo/_src/curobolib/kernels/trajectory/bspline/bspline_interpolation.cuh",
        "description": (
            "Evaluate legacy dense resampling at physical time with the original "
            "per-trajectory knot interval; official boundary layout and native TimeOpt are unchanged."
        ),
        "upstream_sha256": "08e259978fefab6b3782de3366209631bd3c52a4486bc03f0ae593a0a835056c",
        "patched_sha256": "88a5cd3189b9878a16f9e088c18e7929877798b10fd13f83fb9d66aab0b59651",
    },
    {
        "path": "curobo/_src/curobolib/kernels/trajectory/bspline/bspline_kernel.cuh",
        "description": (
            "Pass the original per-trajectory knot interval to the legacy "
            "physical-time resampler; no optimization or boundary-layout change."
        ),
        "upstream_sha256": "f2005e0b63a05b79508d290c7c7f13409496200939df68b35be195f12553ab42",
        "patched_sha256": "7b72a1f04ef399559c5fad3d7e9996803f75bb249041a31a0fa387e0c92db64f",
    },
    {
        "path": "curobo/_src/geom/data/data_voxel.py",
        "description": (
            "Store exact VoxelGrid integer counts in all three metadata writers instead of "
            "floating dimension/voxel-size division; prevents native integer truncation "
            "from changing grid indexing strides."
        ),
        "upstream_sha256": "9346db1d9a4993d2138304fcb6795903406f7c2c1b4ec7c19d510cb66396d23d",
        "patched_sha256": "530f120f31122aac2a1c5d67ff347d573e12834c91508fb035231e00b81ce912",
    },
    {
        "path": "curobo/_src/motion/motion_planner.py",
        "description": (
            "Optional shared native SceneCollision injection and finite TrajOpt fallback "
            "when PRM returns no seed. Official IK ranking and failed-row replacement remain unchanged."
        ),
        "upstream_sha256": "540da59f8311fcf679e9eba3017561175577fc69967697639f165ad0c3c0bc89",
        "patched_sha256": "d78f71d9f76e10d27d84c6e1a94f826292d5f5af7a3b253678c727f3b59d21fa",
    },
    {
        "path": "curobo/_src/robot/types/self_collision_params.py",
        "description": (
            "Enumerate the exact upper-triangle collision pairs on the input device instead "
            "of copying the matrix to CPU and looping in Python. Preserves pair order, "
            "int16 contiguous storage, row-skip statistics, padding, and existing exceptions."
        ),
        "upstream_sha256": "ba14cefa40f2aad64ab94a233fc7a817bade6d72112b811c70440e478ce85b59",
        "patched_sha256": "db4e67b6f50ba8d13590975c7991de723fef16d8a4ccca11607fba52260d2beb",
    },
)

_SKIP_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache"}
_SKIP_SUFFIXES = (".pyc", ".pyo", ".so")


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _should_skip(rel_parts: tuple[str, ...]) -> bool:
    if any(part in _SKIP_DIR_NAMES or part.endswith(".egg-info") for part in rel_parts):
        return True
    # Optional upstream examples, tests, and URDF meshes are not part of the runtime inventory.
    if len(rel_parts) >= 2 and rel_parts[:2] in (("curobo", "examples"), ("curobo", "tests")):
        return True
    if len(rel_parts) >= 3 and rel_parts[:3] == ("curobo", "content", "assets"):
        return True
    name = rel_parts[-1]
    return name == ".DS_Store" or name.endswith(_SKIP_SUFFIXES)


def collect_source_hashes(source_dir: Path) -> dict[str, str]:
    curobo_pkg = source_dir / "curobo"
    if not curobo_pkg.is_dir():
        raise FileNotFoundError(f"Missing curobo package directory under {source_dir}")
    hashes: dict[str, str] = {}
    for path in sorted(curobo_pkg.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source_dir)
        if _should_skip(rel.parts):
            continue
        hashes[rel.as_posix()] = sha256_file(path)
    return dict(sorted(hashes.items()))


def check_upstream_targets(source_dir: Path) -> list[str]:
    errors: list[str] = []
    for entry in LOCAL_PATCHES:
        rel = entry["path"]
        target = source_dir / rel
        if not target.is_file():
            errors.append(f"Missing target file: {rel}")
            continue
        actual = sha256_file(target)
        if actual != entry["upstream_sha256"]:
            errors.append(
                f"Upstream sha256 mismatch for {rel}: got {actual}, expected {entry['upstream_sha256']}"
            )
    return errors


def verify_patched_tree(source_dir: Path, *, check_inventory_path: Path | None = None) -> list[str]:
    errors: list[str] = []
    if not (source_dir / SOLVER_TRAJOPT_PATH).is_file():
        errors.append(f"Missing required solver file: {SOLVER_TRAJOPT_PATH}")
    kernel_cache = source_dir / CUDA_CORE_KERNEL_CACHE_PATH
    if not kernel_cache.is_file():
        errors.append(f"Missing cuda.core kernel cache module: {CUDA_CORE_KERNEL_CACHE_PATH}")
    else:
        actual_kc = sha256_file(kernel_cache)
        if actual_kc != CUDA_CORE_KERNEL_CACHE_SHA256:
            errors.append(
                f"Unexpected kernel_cache.py sha256: got {actual_kc}, expected {CUDA_CORE_KERNEL_CACHE_SHA256}"
            )
    for entry in LOCAL_PATCHES:
        rel = entry["path"]
        target = source_dir / rel
        if not target.is_file():
            errors.append(f"Missing patched file: {rel}")
            continue
        actual = sha256_file(target)
        if actual != entry["patched_sha256"]:
            errors.append(
                f"Patched sha256 mismatch for {rel}: got {actual}, expected {entry['patched_sha256']}"
            )
    if check_inventory_path is not None:
        if not check_inventory_path.is_file():
            errors.append(f"Missing inventory file: {check_inventory_path}")
        else:
            inventory = json.loads(check_inventory_path.read_text(encoding="utf-8"))
            if inventory.get("revision") != UPSTREAM_REVISION:
                errors.append(f"Unexpected inventory revision: {inventory.get('revision')}")
            current_hashes = collect_source_hashes(source_dir)
            if inventory.get("source_sha256") != current_hashes:
                errors.append("Existing runtime_inventory.json source_sha256 does not match disk files")
    return errors


def build_inventory(source_dir: Path) -> dict[str, Any]:
    errors = verify_patched_tree(source_dir)
    if errors:
        raise ValueError("; ".join(errors))
    return {
        "revision": UPSTREAM_REVISION,
        "version": UPSTREAM_VERSION,
        "tag": UPSTREAM_TAG,
        "scope": INVENTORY_SCOPE,
        "source_sha256": collect_source_hashes(source_dir),
        "local_patches": [dict(entry) for entry in LOCAL_PATCHES],
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Patched NVlabs/curobo checkout directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output runtime_inventory.json path (default: <source-dir>/runtime_inventory.json)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify patched source digests and existing runtime_inventory.json without writing",
    )
    parser.add_argument(
        "--check-upstream-only",
        action="store_true",
        help="Verify unpatched target files match pinned upstream NVlabs/curobo v0.9.0 SHA-256 digests",
    )
    args = parser.parse_args(argv)

    source_dir = args.source_dir.expanduser().resolve()
    output = (args.output or (source_dir / "runtime_inventory.json")).expanduser().resolve()

    if args.check_upstream_only:
        errors = check_upstream_targets(source_dir)
        if errors:
            for line in errors:
                print(f"ERROR: {line}", file=sys.stderr)
            return 1
        print(json.dumps({"upstream_clean": True, "revision": UPSTREAM_REVISION, "files": len(LOCAL_PATCHES)}))
        return 0

    if args.verify_only:
        errors = verify_patched_tree(source_dir, check_inventory_path=output)
        if errors:
            for line in errors:
                print(f"ERROR: {line}", file=sys.stderr)
            return 1
        inventory = json.loads(output.read_text(encoding="utf-8"))
        print(
            json.dumps(
                {
                    "verified": True,
                    "revision": inventory["revision"],
                    "source_files": len(inventory["source_sha256"]),
                    "local_patches": len(inventory.get("local_patches", [])),
                    "inventory": str(output),
                }
            )
        )
        return 0

    inventory = build_inventory(source_dir)
    _write_json_atomic(output, inventory)
    print(
        json.dumps(
            {
                "written": str(output),
                "revision": inventory["revision"],
                "source_files": len(inventory["source_sha256"]),
                "local_patches": len(inventory["local_patches"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
