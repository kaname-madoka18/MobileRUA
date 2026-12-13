#!/usr/bin/env bash
# Unified orchestrator to provision MobileRUA's B1K runtime environments under
# $MOBILERUA_WORKSPACE:
#   - Stack 1: behavior-py311 + r1pro-ik (cuRobo v0.7.8 + NumPy < 2 RGB-D deps)
#   - Stack 2: curobo-v090 (patched NVlabs/curobo v0.9.0)
#   - ORB-SLAM3 v3 native bridge runtime
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

WORKSPACE="${MOBILERUA_WORKSPACE:-/opt/mobilerua}"
BEHAVIOR_ENV=""
IK_MODE="auto"
COMPONENTS="curobo,r1pro_ik,orbslam3"
PYTHON_BIN=""
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-}"
CUROBO_REPO="https://github.com/NVlabs/curobo.git"
TORCH_SPEC="torch==2.7.0"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
SKIP_TORCH=0
SYSTEM_SITE_PACKAGES=0
ORB_SOURCE=""
PANGOLIN_SOURCE=""
ORBSLAM3_SYSROOT=""
CACHE_DIR=""
FORCE=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: setup_envs.sh [options]

Provision MobileRUA's B1K runtime environments inside one canonical workspace.

Options:
  --workspace <dir>         Workspace root (default: $MOBILERUA_WORKSPACE or /opt/mobilerua)
  --behavior-env <dir>      OmniGibson/Isaac Sim prefix (default: <workspace>/envs/behavior-py311)
  --ik-mode <mode>          auto | overlay | merge | standalone (default: auto; overlay if behavior-py311 exists)
  --components <list>       Comma-separated subset of: curobo,r1pro_ik,orbslam3 (default: all three)
  --python <bin>            Base Python 3.10/3.11 binary for curobo and standalone r1pro-ik
  --cuda-home <dir>         CUDA Toolkit root (default: $CUDA_HOME or /usr/local/cuda-12.8)
  --cuda-arch-list <archs>  TORCH_CUDA_ARCH_LIST override passed to r1pro_ik/build.sh
  --curobo-repo <url|path>  Git URL or local checkout mirror for NVlabs/curobo
  --torch-spec <spec>       PyTorch requirement specifier (default: torch==2.7.0)
  --torch-index-url <url>   PyTorch wheel index URL (default: https://download.pytorch.org/whl/cu128)
  --skip-torch              Skip installing PyTorch in curobo / standalone r1pro-ik
  --system-site-packages    Create standalone venvs with --system-site-packages
  --orb-source <dir>        Pre-cloned ORB_SLAM3 checkout for orbslam3/build.sh
  --pangolin-source <dir>   Pre-cloned Pangolin checkout for orbslam3/build.sh
  --orbslam3-sysroot <dir>  Rootless .deb sysroot for orbslam3/build.sh
  --cache-dir <dir>         Shared pip/build cache dir (default: <workspace>/outputs/.setup-cache)
  --force                   Recreate existing target virtualenvs when building
  --dry-run                 Print resolved actions without modifying disk
  -h, --help                Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --workspace)
            WORKSPACE="$2"
            shift 2
            ;;
        --behavior-env)
            BEHAVIOR_ENV="$2"
            shift 2
            ;;
        --ik-mode)
            IK_MODE="$2"
            shift 2
            ;;
        --components)
            COMPONENTS="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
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
        --curobo-repo)
            CUROBO_REPO="$2"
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
        --orb-source)
            ORB_SOURCE="$2"
            shift 2
            ;;
        --pangolin-source)
            PANGOLIN_SOURCE="$2"
            shift 2
            ;;
        --orbslam3-sysroot)
            ORBSLAM3_SYSROOT="$2"
            shift 2
            ;;
        --cache-dir)
            CACHE_DIR="$2"
            shift 2
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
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

case "$IK_MODE" in
    auto|overlay|merge|standalone)
        ;;
    *)
        echo "Invalid --ik-mode '$IK_MODE'; expected auto, overlay, merge, or standalone" >&2
        exit 2
        ;;
esac

HELPER_PYTHON="python3"
if ! command -v "$HELPER_PYTHON" >/dev/null 2>&1; then
    HELPER_PYTHON="${PYTHON_BIN:-python}"
fi
abs_path() {
    "$HELPER_PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=False))' "$1"
}

WORKSPACE=$(abs_path "$WORKSPACE")
if [ -z "$BEHAVIOR_ENV" ]; then
    BEHAVIOR_ENV="$WORKSPACE/envs/behavior-py311"
else
    BEHAVIOR_ENV=$(abs_path "$BEHAVIOR_ENV")
fi
if [ -z "$CACHE_DIR" ]; then
    CACHE_DIR="$WORKSPACE/outputs/.setup-cache"
else
    CACHE_DIR=$(abs_path "$CACHE_DIR")
fi

CUROBO_ENV="$WORKSPACE/envs/curobo-v090"
CUROBO_SOURCE_DIR="$WORKSPACE/runtimes/curobo-v090"
IK_ENV="$WORKSPACE/envs/r1pro-ik"
IK_SOURCE_DIR="$WORKSPACE/runtimes/curobo-v078-src"
ORBSLAM3_DIR="$WORKSPACE/runtimes/orbslam3"
BEHAVIOR_PYTHON="$BEHAVIOR_ENV/bin/python"

BEHAVIOR_PRESENT=0
if [ -x "$BEHAVIOR_PYTHON" ]; then
    BEHAVIOR_PRESENT=1
fi

EFFECTIVE_IK_MODE="$IK_MODE"
if [ "$EFFECTIVE_IK_MODE" = "auto" ]; then
    if [ "$BEHAVIOR_PRESENT" -eq 1 ]; then
        EFFECTIVE_IK_MODE="overlay"
    else
        EFFECTIVE_IK_MODE="standalone"
    fi
fi

if [ "$DRY_RUN" -eq 0 ] && { [ "$EFFECTIVE_IK_MODE" = "overlay" ] || [ "$EFFECTIVE_IK_MODE" = "merge" ]; }; then
    if [ "$BEHAVIOR_PRESENT" -eq 0 ]; then
        echo "--ik-mode $EFFECTIVE_IK_MODE requires an existing simulator Python at: $BEHAVIOR_PYTHON" >&2
        exit 1
    fi
fi

WANT_CUROBO=0
WANT_R1PRO_IK=0
WANT_ORBSLAM3=0
IFS=',' read -r -a COMP_ARRAY <<< "$COMPONENTS"
for comp in "${COMP_ARRAY[@]}"; do
    comp_trimmed="${comp#"${comp%%[![:space:]]*}"}"
    comp_trimmed="${comp_trimmed%"${comp_trimmed##*[![:space:]]}"}"
    [ -z "$comp_trimmed" ] && continue
    case "$comp_trimmed" in
        curobo)
            WANT_CUROBO=1
            ;;
        r1pro_ik|r1pro-ik|ik)
            WANT_R1PRO_IK=1
            ;;
        orbslam3)
            WANT_ORBSLAM3=1
            ;;
        *)
            echo "Unknown component '$comp_trimmed'; expected curobo, r1pro_ik, or orbslam3" >&2
            exit 2
            ;;
    esac
done

run_or_print() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [ "$DRY_RUN" -eq 0 ]; then
    mkdir -p "$WORKSPACE"/{simulators,datasets,assets/r1_pro,envs,runtimes,checkpoints,outputs}
fi

if [ "$WANT_CUROBO" -eq 1 ]; then
    CMD=(
        bash "$SCRIPT_DIR/curobo/build.sh"
        --env-dir "$CUROBO_ENV"
        --source-dir "$CUROBO_SOURCE_DIR"
        --curobo-repo "$CUROBO_REPO"
        --cuda-home "$CUDA_HOME"
        --torch-spec "$TORCH_SPEC"
        --torch-index-url "$TORCH_INDEX_URL"
        --cache-dir "$CACHE_DIR"
    )
    if [ -n "$PYTHON_BIN" ]; then
        CMD+=(--python "$PYTHON_BIN")
    fi
    if [ "$SKIP_TORCH" -eq 1 ]; then
        CMD+=(--skip-torch)
    fi
    if [ "$SYSTEM_SITE_PACKAGES" -eq 1 ]; then
        CMD+=(--system-site-packages)
    fi
    if [ "$FORCE" -eq 1 ]; then
        CMD+=(--force)
    fi
    run_or_print "${CMD[@]}"
fi

if [ "$WANT_R1PRO_IK" -eq 1 ]; then
    CMD=(
        bash "$SCRIPT_DIR/r1pro_ik/build.sh"
        --source-dir "$IK_SOURCE_DIR"
        --curobo-repo "$CUROBO_REPO"
        --cuda-home "$CUDA_HOME"
        --cache-dir "$CACHE_DIR"
    )
    case "$EFFECTIVE_IK_MODE" in
        overlay)
            CMD+=(--base-python "$BEHAVIOR_PYTHON" --env-dir "$IK_ENV")
            ;;
        merge)
            CMD+=(--into-python "$BEHAVIOR_PYTHON")
            ;;
        standalone)
            CMD+=(--env-dir "$IK_ENV" --torch-spec "$TORCH_SPEC" --torch-index-url "$TORCH_INDEX_URL")
            if [ -n "$PYTHON_BIN" ]; then
                CMD+=(--python "$PYTHON_BIN")
            fi
            if [ "$SKIP_TORCH" -eq 1 ]; then
                CMD+=(--skip-torch)
            fi
            if [ "$SYSTEM_SITE_PACKAGES" -eq 1 ]; then
                CMD+=(--system-site-packages)
            fi
            ;;
    esac
    if [ -n "$CUDA_ARCH_LIST" ]; then
        CMD+=(--cuda-arch-list "$CUDA_ARCH_LIST")
    fi
    if [ "$FORCE" -eq 1 ] && [ "$EFFECTIVE_IK_MODE" != "merge" ]; then
        CMD+=(--force)
    fi
    run_or_print "${CMD[@]}"
fi

if [ "$WANT_ORBSLAM3" -eq 1 ]; then
    CMD=(bash "$SCRIPT_DIR/orbslam3/build.sh" --runtime-dir "$ORBSLAM3_DIR")
    if [ -n "$ORB_SOURCE" ]; then
        CMD+=(--orb-source "$ORB_SOURCE")
    fi
    if [ -n "$PANGOLIN_SOURCE" ]; then
        CMD+=(--pangolin-source "$PANGOLIN_SOURCE")
    fi
    if [ -n "$ORBSLAM3_SYSROOT" ]; then
        CMD+=(--sysroot "$ORBSLAM3_SYSROOT")
    fi
    run_or_print "${CMD[@]}"
fi

RESOLVED_IK_PYTHON="$IK_ENV/bin/python"
if [ "$EFFECTIVE_IK_MODE" = "merge" ]; then
    RESOLVED_IK_PYTHON="$BEHAVIOR_PYTHON"
fi

if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] resolved summary: workspace=%s ik_mode=%s ik_python=%s curobo_python=%s\n' \
        "$WORKSPACE" "$EFFECTIVE_IK_MODE" "$RESOLVED_IK_PYTHON" "$CUROBO_ENV/bin/python"
    exit 0
fi

SUMMARY_PATH="$WORKSPACE/outputs/runtime_setup_summary.json"
"$HELPER_PYTHON" - "$SUMMARY_PATH" "$WORKSPACE" "$BEHAVIOR_ENV" "$BEHAVIOR_PRESENT" \
    "$CUROBO_ENV/bin/python" "$CUROBO_SOURCE_DIR" "$RESOLVED_IK_PYTHON" "$EFFECTIVE_IK_MODE" \
    "$ORBSLAM3_DIR" "$CUDA_HOME" "$COMPONENTS" <<'PY'
import json
from pathlib import Path
import sys

(
    summary_path,
    workspace,
    behavior_env,
    behavior_present,
    curobo_python,
    curobo_source_dir,
    ik_python,
    ik_mode,
    orbslam3_dir,
    cuda_home,
    components,
) = sys.argv[1:12]

payload = {
    "workspace": workspace,
    "behavior_env": behavior_env,
    "behavior_env_present": behavior_present == "1",
    "behavior_env_python": f"{behavior_env}/bin/python" if behavior_present == "1" else None,
    "curobo_python": curobo_python,
    "curobo_source_dir": curobo_source_dir,
    "ik_python": ik_python,
    "ik_mode": ik_mode,
    "orbslam3_runtime_dir": orbslam3_dir,
    "components": [c.strip() for c in components.split(",") if c.strip()],
    "deployment_runtime_snippet": {
        "prefix": behavior_env,
        "curobo_python": curobo_python,
        "ik_python": ik_python,
        "cuda_home": cuda_home,
        "orbslam3_manifest": f"{orbslam3_dir}/manifest.json",
        "dependency_sources": {
            "vendor/curobo": curobo_source_dir,
        },
    },
}
out = Path(summary_path)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

if [ "$BEHAVIOR_PRESENT" -eq 0 ]; then
    cat <<EOF

NOTE: BEHAVIOR-1K simulator environment not found at $BEHAVIOR_ENV.
To install pinned BEHAVIOR-1K v3.9.1 (26f2c7ef7b9cf96bd0414f81e1e751e493762779) + Isaac Sim + datasets:
  git clone https://github.com/StanfordVL/BEHAVIOR-1K.git "$WORKSPACE/simulators/behavior-1k"
  git -C "$WORKSPACE/simulators/behavior-1k" checkout 26f2c7ef7b9cf96bd0414f81e1e751e493762779
  cd "$WORKSPACE/simulators/behavior-1k"
  conda create -y --prefix "$BEHAVIOR_ENV" python=3.11 pip "setuptools>=71,<81" wheel -c conda-forge
  conda activate "$BEHAVIOR_ENV"
  ./setup.sh --omnigibson --bddl --joylo --primitives --eval --confirm-no-conda --cuda-version 12.8
  # Once simulator installation finishes, re-run setup_envs.sh --ik-mode merge (or overlay)
  # if you want ik_python linked against $BEHAVIOR_ENV.
EOF
fi
