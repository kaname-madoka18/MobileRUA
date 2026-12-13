#!/usr/bin/env bash
# Fetch pinned NVIDIA cuRobo v0.9.0 (42498cf), apply MobileRUA patches, record
# runtime_inventory.json, and build the isolated curobo-v090 Python environment.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)

CUROBO_URL="https://github.com/NVlabs/curobo.git"
CUROBO_REV="42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83"

WORKSPACE="${MOBILERUA_WORKSPACE:-/opt/mobilerua}"
ENV_DIR="$WORKSPACE/envs/curobo-v090"
SOURCE_DIR="$WORKSPACE/runtimes/curobo-v090"
PYTHON_BIN=""
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
CUDA_EXTRA="cu12"
TORCH_SPEC="torch==2.7.0"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
CACHE_DIR=""
SKIP_TORCH=0
SYSTEM_SITE_PACKAGES=0
SKIP_ENV=0
FORCE=0

usage() {
    cat <<'EOF'
Usage: build.sh [options]

Fetch pinned NVlabs/curobo v0.9.0 (42498cf4), apply MobileRUA runtime patches,
write runtime_inventory.json, and create the isolated cuRobo Python environment.

Options:
  --env-dir <dir>           Target virtualenv directory (default: $MOBILERUA_WORKSPACE/envs/curobo-v090)
  --source-dir <dir>        Patched cuRobo source directory (default: $MOBILERUA_WORKSPACE/runtimes/curobo-v090)
  --python <bin>            Base Python 3.10+ binary (default: auto-detect python3.11 or python3)
  --curobo-repo <url|path>  Git URL or local mirror for NVlabs/curobo (default: https://github.com/NVlabs/curobo.git)
  --cuda-home <dir>         CUDA Toolkit root exported during install (default: $CUDA_HOME or /usr/local/cuda-12.8)
  --cuda-extra <extra>      cuRobo optional extra: cu12, cu13, or none (default: cu12)
  --torch-spec <spec>       PyTorch requirement specifier (default: torch==2.7.0)
  --torch-index-url <url>   PyTorch wheel index URL (default: https://download.pytorch.org/whl/cu128)
  --skip-torch              Do not install PyTorch (useful with --system-site-packages)
  --system-site-packages    Create virtualenv with --system-site-packages
  --cache-dir <dir>         Directory for pip cache and build TMPDIR
  --skip-env                Only prepare patched source tree and runtime_inventory.json
  --force                   Recreate --env-dir if it already exists
  -h, --help                Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --env-dir)
            ENV_DIR="$2"
            shift 2
            ;;
        --source-dir)
            SOURCE_DIR="$2"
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
        --cuda-extra)
            CUDA_EXTRA="$2"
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
        --skip-env)
            SKIP_ENV=1
            shift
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

case "$CUDA_EXTRA" in
    cu12|cu13|none)
        ;;
    *)
        echo "Invalid --cuda-extra '$CUDA_EXTRA'; expected cu12, cu13, or none" >&2
        exit 2
        ;;
esac

resolve_python() {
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

HOST_PYTHON=$(resolve_python)
if ! "$HOST_PYTHON" -c 'import sys; assert sys.version_info >= (3, 10)' >/dev/null 2>&1; then
    echo "Python >= 3.10 is required for cuRobo v0.9.0; got $("$HOST_PYTHON" --version 2>&1)" >&2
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

PATCH_FILE="$SCRIPT_DIR/curobo_v090.patch"
INVENTORY_TOOL="$SCRIPT_DIR/record_inventory.py"

if "$HOST_PYTHON" "$INVENTORY_TOOL" --source-dir "$SOURCE_DIR" --verify-only >/dev/null 2>&1; then
    echo "Verified existing patched cuRobo v0.9.0 tree and runtime_inventory.json at $SOURCE_DIR"
else
    if "$HOST_PYTHON" "$INVENTORY_TOOL" --source-dir "$SOURCE_DIR" --check-upstream-only >/dev/null 2>&1; then
        if git -C "$SOURCE_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
            git -C "$SOURCE_DIR" apply --check "$PATCH_FILE"
            git -C "$SOURCE_DIR" apply "$PATCH_FILE"
        else
            patch --dry-run -p1 -s -f -d "$SOURCE_DIR" < "$PATCH_FILE"
            patch -p1 -d "$SOURCE_DIR" < "$PATCH_FILE"
        fi
    else
        echo "Target files match neither clean upstream $CUROBO_REV nor expected patches; attempting inventory verification..." >&2
    fi
    "$HOST_PYTHON" "$INVENTORY_TOOL" --source-dir "$SOURCE_DIR"
    "$HOST_PYTHON" "$INVENTORY_TOOL" --source-dir "$SOURCE_DIR" --verify-only >/dev/null
fi

if [ "$SKIP_ENV" -eq 1 ]; then
    "$HOST_PYTHON" - "$SOURCE_DIR" <<'PY'
import json, sys
from pathlib import Path
src = Path(sys.argv[1]).resolve()
print(json.dumps({
    "mode": "source_only",
    "source_dir": str(src),
    "runtime_inventory": str(src / "runtime_inventory.json"),
}, indent=2))
PY
    exit 0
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
VENV_ARGS=()
if [ "$SYSTEM_SITE_PACKAGES" -eq 1 ]; then
    VENV_ARGS+=(--system-site-packages)
fi
"$HOST_PYTHON" -m venv ${VENV_ARGS[@]+"${VENV_ARGS[@]}"} "$ENV_DIR"
ENV_DIR=$(cd -- "$ENV_DIR" && pwd)
ENV_PYTHON="$ENV_DIR/bin/python"

"$ENV_PYTHON" -m pip install --upgrade pip
"$ENV_PYTHON" -m pip install "setuptools>=45,<81" "setuptools_scm>=6.2" wheel

if [ "$SKIP_TORCH" -eq 0 ]; then
    if [ -n "$TORCH_INDEX_URL" ]; then
        "$ENV_PYTHON" -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"
    else
        "$ENV_PYTHON" -m pip install "$TORCH_SPEC"
    fi
fi

SOURCE_TARGET="$SOURCE_DIR"
if [ "$CUDA_EXTRA" != "none" ]; then
    SOURCE_TARGET="${SOURCE_DIR}[${CUDA_EXTRA}]"
fi

if [ -d "$CUDA_HOME" ]; then
    export CUDA_HOME
fi
export SETUPTOOLS_SCM_PRETEND_VERSION="0.9.0"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO="0.9.0"
"$ENV_PYTHON" -m pip install --no-build-isolation "$SOURCE_TARGET" scipy pytest
"$ENV_PYTHON" -m pip check

SMOKE_JSON=$(
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    B1K_DEPENDENCY_SOURCES="{\"vendor/curobo\":\"$SOURCE_DIR\"}" \
    "$ENV_PYTHON" - "$SOURCE_DIR" <<'PY'
import inspect
import json
from pathlib import Path
import sys

source_dir = Path(sys.argv[1]).resolve()
from mobilerua.planning.b1k.common.curobo_process import pin_runtime

pinned = pin_runtime()
assert Path(pinned["package_source"]).resolve().is_relative_to(source_dir), pinned
assert pinned["upstream_revision"] == "42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83", pinned

import curobo._src.geom.data.data_voxel as data_voxel
import curobo._src.robot.types.self_collision_params as self_collision_params
from curobo.motion_planner import MotionPlanner

assert "scene_collision_checker" in inspect.signature(MotionPlanner.__init__).parameters
assert "get_grid_shape" in inspect.getsource(data_voxel)
assert "triu_" in inspect.getsource(self_collision_params)

import numpy, scipy, torch
print(json.dumps({
    "env_python": sys.executable,
    "source_dir": str(source_dir),
    "runtime_inventory": str(source_dir / "runtime_inventory.json"),
    "torch": torch.__version__,
    "numpy": numpy.__version__,
    "scipy": scipy.__version__,
    "pinned": pinned,
    "patches_verified": True,
}, indent=2))
PY
)
printf '%s\n' "$SMOKE_JSON"
