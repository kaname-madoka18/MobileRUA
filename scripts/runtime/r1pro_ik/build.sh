#!/usr/bin/env bash
# Build the R1 Pro grasp IK & RGB-D runtime (pinned NVlabs/curobo v0.7.8 with CUDA
# extensions + NumPy < 2 geometry dependencies). Supports three modes:
#   1. Overlay onto an existing/read-only behavior-py311 Python (--base-python)
#   2. Merged 2-env install directly into writable behavior-py311 (--into-python)
#   3. Standalone virtualenv (--env-dir only, for IK/RGB-D testing)
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)

CUROBO_URL="https://github.com/NVlabs/curobo.git"
CUROBO_REV="d64c4b005459db10c5dd867d8b30a87d5bda9bdb"

WORKSPACE="${MOBILERUA_WORKSPACE:-/opt/mobilerua}"
ENV_DIR="$WORKSPACE/envs/r1pro-ik"
ENV_DIR_EXPLICIT=0
SOURCE_DIR="$WORKSPACE/runtimes/curobo-v078-src"
BASE_PYTHON=""
INTO_PYTHON=""
PYTHON_BIN=""
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-}"
MAX_JOBS="${MAX_JOBS:-4}"
TORCH_SPEC="torch==2.7.0"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
CACHE_DIR=""
SKIP_TORCH=0
SYSTEM_SITE_PACKAGES=0
FORCE=0

usage() {
    cat <<'EOF'
Usage: build.sh [options]

Build and verify the R1 Pro grasp IK & RGB-D environment (cuRobo v0.7.8 + NumPy < 2).

Target Modes (pick one):
  --base-python <bin>       Overlay mode: create --env-dir with --system-site-packages on top of
                            an existing behavior-py311 Python without mutating the base prefix.
  --into-python <bin>       Merged 2-env mode: install directly into a writable behavior-py311
                            Python (eliminates a separate 3rd env; cannot combine with --env-dir).
  (neither)                 Standalone mode: create --env-dir virtualenv with --python.

Options:
  --env-dir <dir>           Target virtualenv dir (default: $MOBILERUA_WORKSPACE/envs/r1pro-ik)
  --source-dir <dir>        cuRobo v0.7.8 source checkout (default: $MOBILERUA_WORKSPACE/runtimes/curobo-v078-src)
  --python <bin>            Python 3.10/3.11 interpreter for standalone mode (default: auto-detect)
  --curobo-repo <url|path>  Git URL or local mirror for NVlabs/curobo (default: https://github.com/NVlabs/curobo.git)
  --cuda-home <dir>         CUDA Toolkit root providing nvcc (default: $CUDA_HOME or /usr/local/cuda-12.8)
  --cuda-arch-list <archs>  TORCH_CUDA_ARCH_LIST override (e.g. "8.0" or "8.0;8.6;8.9;9.0;12.0")
  --max-jobs <N>            Parallel NVCC extension compile jobs (default: 4)
  --torch-spec <spec>       PyTorch requirement in standalone mode (default: torch==2.7.0)
  --torch-index-url <url>   PyTorch wheel index URL in standalone mode (default: https://download.pytorch.org/whl/cu128)
  --skip-torch              Do not install PyTorch in standalone mode
  --system-site-packages    Create standalone virtualenv with --system-site-packages
  --cache-dir <dir>         Directory for pip cache and build TMPDIR
  --force                   Recreate --env-dir if it already exists (overlay/standalone only)
  -h, --help                Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --env-dir)
            ENV_DIR="$2"
            ENV_DIR_EXPLICIT=1
            shift 2
            ;;
        --source-dir)
            SOURCE_DIR="$2"
            shift 2
            ;;
        --base-python)
            BASE_PYTHON="$2"
            shift 2
            ;;
        --into-python)
            INTO_PYTHON="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --curobo-repo)
            CUROBO_URL="$2"
            shift 2
            ;;
        --cuda-home)
            CUDA_HOME="$2"
            shift 2
            ;;
        --cuda-arch-list)
            CUDA_ARCH_LIST="$2"
            shift 2
            ;;
        --max-jobs)
            MAX_JOBS="$2"
            shift 2
            ;;
        --torch-spec)
            TORCH_SPEC="$2"
            shift 2
            ;;
        --torch-index-url)
            TORCH_INDEX_URL="$2"
            shift 2
            ;;
        --skip-torch)
            SKIP_TORCH=1
            shift
            ;;
        --system-site-packages)
            SYSTEM_SITE_PACKAGES=1
            shift
            ;;
        --cache-dir)
            CACHE_DIR="$2"
            shift 2
            ;;
        --force)
            FORCE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [ -n "$BASE_PYTHON" ] && [ -n "$INTO_PYTHON" ]; then
    echo "--base-python and --into-python are mutually exclusive" >&2
    exit 2
fi
if [ -n "$INTO_PYTHON" ] && [ "$ENV_DIR_EXPLICIT" -eq 1 ]; then
    echo "--into-python cannot be combined with --env-dir" >&2
    exit 2
fi

MODE="standalone"
if [ -n "$BASE_PYTHON" ]; then
    MODE="overlay"
elif [ -n "$INTO_PYTHON" ]; then
    MODE="merge"
fi

resolve_standalone_python() {
    if [ -n "$PYTHON_BIN" ]; then
        if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [ ! -x "$PYTHON_BIN" ]; then
            echo "Specified --python not executable: $PYTHON_BIN" >&2
            exit 1
        fi
        printf '%s\n' "$PYTHON_BIN"
        return 0
    fi
    if command -v python3.11 >/dev/null 2>&1; then
        command -v python3.11
        return 0
    fi
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi
    echo "No Python 3.10+ interpreter found; pass --python /path/to/python3.11" >&2
    exit 1
}

if [ -d "$CUDA_HOME/bin" ]; then
    export CUDA_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
fi
if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc not found in PATH or $CUDA_HOME/bin; cuRobo v0.7.8 CUDA extensions require CUDA Toolkit nvcc. Pass --cuda-home <dir>." >&2
    exit 1
fi

if [ -n "$CACHE_DIR" ]; then
    mkdir -p "$CACHE_DIR/pip" "$CACHE_DIR/tmp" "$CACHE_DIR/xdg"
    CACHE_DIR=$(cd -- "$CACHE_DIR" && pwd)
    export PIP_CACHE_DIR="$CACHE_DIR/pip"
    export TMPDIR="$CACHE_DIR/tmp"
    export TMP="$TMPDIR"
    export TEMP="$TMPDIR"
    export XDG_CACHE_HOME="$CACHE_DIR/xdg"
else
    WORK_TMP=$(mktemp -d "${TMPDIR:-/tmp}/mobilerua-r1pro-ik.XXXXXX")
    export TMPDIR="$WORK_TMP"
    export TMP="$WORK_TMP"
    export TEMP="$WORK_TMP"
    trap 'rm -rf "$WORK_TMP"' EXIT
fi

clone_pinned() {
    local url="$1"
    local rev="$2"
    local dest="$3"
    if [ -d "$dest" ] && [ -z "$(ls -A "$dest" 2>/dev/null)" ]; then
        rmdir "$dest"
    elif [ -e "$dest" ]; then
        return 0
    fi
    mkdir -p "$(dirname -- "$dest")"
    local staging="${dest}.tmp.$$"
    rm -rf "$staging"
    mkdir -p "$staging"
    git -C "$staging" init -q
    git -C "$staging" remote add origin "$url"
    if git -C "$staging" fetch --depth 1 origin "$rev"; then
        git -C "$staging" checkout --detach FETCH_HEAD
    else
        rm -rf "$staging"
        git clone "$url" "$staging"
        git -C "$staging" checkout --detach "$rev"
    fi
    mv "$staging" "$dest"
}

clone_pinned "$CUROBO_URL" "$CUROBO_REV" "$SOURCE_DIR"
SOURCE_DIR=$(cd -- "$SOURCE_DIR" && pwd)

case "$MODE" in
    merge)
        if ! command -v "$INTO_PYTHON" >/dev/null 2>&1 && [ ! -x "$INTO_PYTHON" ]; then
            echo "--into-python not executable: $INTO_PYTHON" >&2
            exit 1
        fi
        TARGET_PYTHON="$INTO_PYTHON"
        ;;
    overlay)
        if ! command -v "$BASE_PYTHON" >/dev/null 2>&1 && [ ! -x "$BASE_PYTHON" ]; then
            echo "--base-python not executable: $BASE_PYTHON" >&2
            exit 1
        fi
        if [ -e "$ENV_DIR" ]; then
            if [ "$FORCE" -eq 1 ]; then
                rm -rf "$ENV_DIR"
            else
                echo "Environment already exists: $ENV_DIR (pass --force to recreate)" >&2
                exit 1
            fi
        fi
        mkdir -p "$(dirname -- "$ENV_DIR")"
        "$BASE_PYTHON" -m venv --system-site-packages "$ENV_DIR"
        ENV_DIR=$(cd -- "$ENV_DIR" && pwd)
        TARGET_PYTHON="$ENV_DIR/bin/python"
        BASE_IS_VENV=$("$BASE_PYTHON" -c 'import sys; print(1 if sys.prefix != sys.base_prefix else 0)')
        if [ "$BASE_IS_VENV" -eq 1 ]; then
            BASE_SITE=$("$BASE_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
            BASE_PLAT=$("$BASE_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
            TARGET_SITE=$("$TARGET_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
            printf '%s\n' "$BASE_SITE" > "$TARGET_SITE/_mobilerua_base_env.pth"
            if [ "$BASE_PLAT" != "$BASE_SITE" ]; then
                printf '%s\n' "$BASE_PLAT" >> "$TARGET_SITE/_mobilerua_base_env.pth"
            fi
        fi
        ;;
    standalone)
        HOST_PYTHON=$(resolve_standalone_python)
        if [ -e "$ENV_DIR" ]; then
            if [ "$FORCE" -eq 1 ]; then
                rm -rf "$ENV_DIR"
            else
                echo "Environment already exists: $ENV_DIR (pass --force to recreate)" >&2
                exit 1
            fi
        fi
        mkdir -p "$(dirname -- "$ENV_DIR")"
        VENV_ARGS=()
        if [ "$SYSTEM_SITE_PACKAGES" -eq 1 ]; then
            VENV_ARGS+=(--system-site-packages)
        fi
        "$HOST_PYTHON" -m venv ${VENV_ARGS[@]+"${VENV_ARGS[@]}"} "$ENV_DIR"
        ENV_DIR=$(cd -- "$ENV_DIR" && pwd)
        TARGET_PYTHON="$ENV_DIR/bin/python"
        "$TARGET_PYTHON" -m pip install --upgrade pip
        if [ "$SKIP_TORCH" -eq 0 ]; then
            if [ -n "$TORCH_INDEX_URL" ]; then
                "$TARGET_PYTHON" -m pip install "numpy<2" "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL" --extra-index-url "${PIP_INDEX_URL:-https://pypi.org/simple}"
            else
                "$TARGET_PYTHON" -m pip install "numpy<2" "$TORCH_SPEC"
            fi
        fi
        ;;
esac

if ! "$TARGET_PYTHON" -c 'import sys; assert sys.version_info >= (3, 10)' >/dev/null 2>&1; then
    echo "Python >= 3.10 is required; got $("$TARGET_PYTHON" --version 2>&1)" >&2
    exit 1
fi

CONSTRAINTS_FILE=$(mktemp "$TMPDIR/constraints.XXXXXX.txt")
"$TARGET_PYTHON" - "$CONSTRAINTS_FILE" <<'PY'
import importlib.metadata as meta
from pathlib import Path
import sys

out = Path(sys.argv[1])
lines = ["numpy<2"]
for pkg in ("torch", "packaging", "pillow", "scipy", "warp-lang"):
    try:
        dist = meta.distribution(pkg)
        if pkg == "numpy":
            continue
        lines.append(f"{pkg}=={dist.version}")
    except meta.PackageNotFoundError:
        pass
try:
    np_ver = meta.version("numpy")
    if int(np_ver.split(".")[0]) < 2:
        lines[0] = f"numpy=={np_ver}"
except Exception:
    pass
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
echo "Using pip constraints for $MODE mode:"
cat "$CONSTRAINTS_FILE" >&2

"$TARGET_PYTHON" -m pip install -c "$CONSTRAINTS_FILE" \
    "setuptools>=45,<81" "setuptools_scm>=6.2" wheel ninja pybind11

"$TARGET_PYTHON" -m pip install -c "$CONSTRAINTS_FILE" \
    "numpy<2" \
    "scipy>=1.7.0,<1.16" \
    trimesh \
    "warp-lang>=0.9.0" \
    "yourdfpy>=0.0.53" \
    numpy-quaternion \
    "scikit-image>=0.22.0,<0.25" \
    imageio \
    Pillow \
    PyYAML \
    networkx \
    tqdm \
    importlib_resources \
    jsonschema
rm -f "$CONSTRAINTS_FILE"

if [ -z "$CUDA_ARCH_LIST" ]; then
    CUDA_ARCH_LIST=$(
        "$TARGET_PYTHON" - <<'PY' 2>/dev/null || true
import torch
if torch.cuda.is_available() and torch.cuda.device_count() > 0:
    major, minor = torch.cuda.get_device_capability(0)
    print(f"{major}.{minor}")
PY
    )
    if [ -n "$CUDA_ARCH_LIST" ]; then
        echo "Detected GPU compute capability: TORCH_CUDA_ARCH_LIST=$CUDA_ARCH_LIST" >&2
    else
        CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0"
        echo "No active CUDA device detected during build; using fallback TORCH_CUDA_ARCH_LIST=$CUDA_ARCH_LIST" >&2
    fi
fi

export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH_LIST"
export MAX_JOBS
export SETUPTOOLS_SCM_PRETEND_VERSION="0.7.8"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO="0.7.8"
if [ -n "$CACHE_DIR" ]; then
    WHEEL_CACHE_KEY=$(
        "$TARGET_PYTHON" - "$CUDA_ARCH_LIST" "$CUROBO_REV" <<'PY'
import hashlib, json, sys, sysconfig, torch
payload = {
    "abi": sysconfig.get_config_var("SOABI") or sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "arch": sys.argv[1],
    "rev": sys.argv[2],
}
print(hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16])
PY
    )
    WHEEL_CACHE_DIR="$CACHE_DIR/curobo-v078-wheels/$WHEEL_CACHE_KEY"
    mkdir -p "$WHEEL_CACHE_DIR"
    CACHED_WHEEL=$(find "$WHEEL_CACHE_DIR" -maxdepth 1 -type f -name 'nvidia_curobo-0.7.8-*.whl' | head -n 1 || true)
    if [ -n "$CACHED_WHEEL" ]; then
        echo "Reusing cached cuRobo v0.7.8 wheel: $CACHED_WHEEL" >&2
    else
        echo "Compiling cuRobo v0.7.8 CUDA extensions (5 modules, MAX_JOBS=$MAX_JOBS, TORCH_CUDA_ARCH_LIST=$CUDA_ARCH_LIST)..." >&2
        "$TARGET_PYTHON" -m pip wheel --no-build-isolation --no-deps -w "$WHEEL_CACHE_DIR" "$SOURCE_DIR"
        CACHED_WHEEL=$(find "$WHEEL_CACHE_DIR" -maxdepth 1 -type f -name 'nvidia_curobo-0.7.8-*.whl' | head -n 1 || true)
        if [ -z "$CACHED_WHEEL" ]; then
            echo "Expected nvidia_curobo-0.7.8 wheel under $WHEEL_CACHE_DIR" >&2
            exit 1
        fi
    fi
    "$TARGET_PYTHON" -m pip install --no-deps --force-reinstall "$CACHED_WHEEL"
else
    echo "Compiling/installing cuRobo v0.7.8 CUDA extensions (5 modules, MAX_JOBS=$MAX_JOBS, TORCH_CUDA_ARCH_LIST=$CUDA_ARCH_LIST)..." >&2
    "$TARGET_PYTHON" -m pip install --no-build-isolation --no-deps --force-reinstall "$SOURCE_DIR"
fi

SMOKE_JSON=$(
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$TARGET_PYTHON" - "$MODE" "$SOURCE_DIR" "$CUDA_ARCH_LIST" <<'PY'
import importlib.metadata as meta
import json
from pathlib import Path
import sys

mode, source_dir, cuda_arch_list = sys.argv[1:4]

import PIL
import curobo
from curobo.cuda_robot_model.util import load_robot_yaml
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
import curobo.curobolib
import numpy as np
import quaternion
import scipy
import skimage
import torch
import trimesh
import warp
import yaml
import yourdfpy

assert int(np.__version__.split(".")[0]) < 2, f"Expected NumPy < 2, got {np.__version__}"
curobo_ver = meta.version("nvidia-curobo")
assert curobo_ver.startswith("0.7.8"), f"Expected nvidia-curobo 0.7.8, got {curobo_ver}"

ext_dir = Path(curobo.curobolib.__file__).resolve().parent
expected_exts = ("geom_cu", "kinematics_fused_cu", "lbfgs_step_cu", "line_search_cu", "tensor_step_cu")
built_exts = {}
for stem in expected_exts:
    matches = sorted(ext_dir.glob(f"{stem}*.so"))
    assert matches, f"Missing compiled CUDA extension matching {stem}*.so in {ext_dir}"
    built_exts[stem] = matches[0].name

import mobilerua.robots.r1_pro.geometry.ik_filter_worker as ik_worker
import mobilerua.robots.r1_pro.geometry.rgbd_grasp_lite as rgbd_lite

assert ik_worker is not None and rgbd_lite is not None
assert Path(curobo.__file__).resolve()  # Loaded from target python, not v0.9.0 vendor tree.

print(json.dumps({
    "mode": mode,
    "ik_python": sys.executable,
    "source_dir": str(Path(source_dir).resolve()),
    "cuda_arch_list": cuda_arch_list,
    "nvidia_curobo": curobo_ver,
    "curobo_file": str(Path(curobo.__file__).resolve()),
    "built_cuda_extensions": built_exts,
    "torch": torch.__version__,
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "skimage": skimage.__version__,
    "trimesh": trimesh.__version__,
    "warp": warp.__version__,
    "yourdfpy": yourdfpy.__version__,
}, indent=2))
PY
)
printf '%s\n' "$SMOKE_JSON"
